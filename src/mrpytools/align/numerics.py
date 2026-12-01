"""mrAlign's numerical functions, with MATLAB's arithmetic (mrTools/mrAlign/ and the helpers it
calls in mrUtilities/ImageProcessing/ and mrLoadRet/View/):

==============================================  ===================================================
MATLAB                                          here
==============================================  ===================================================
errGaussRob.m                                   :func:`err_gauss_rob`
intensityContrastCorrection.m (+ estFilIntGrad) :func:`intensity_contrast_correction`,
                                                :func:`est_fil_int_grad`
mrReduceVolume.m                                :func:`mr_reduce_volume`
convXYZsep.m / convXYsep.m / conv2sep.m /       :func:`conv_xyz_sep`, :func:`conv_xy_sep`
convZ.m
addBorder.m (method 2)                          :func:`add_border_mirror`
interpVolume.m, shiftOriginXform.m              :func:`interp_volume`, :func:`shift_origin_xform`
imageMosaic.m                                   :func:`image_mosaic`
mrAlign/hist2.m                                 :func:`hist2`
mutualInformation.m                             :func:`mutual_information`
mrAlignGUI.m's subfunction clipRange            :func:`clip_range`
fminsearch (MATLAB's own)                       :func:`mrpytools.mlab.fminsearch`
==============================================  ===================================================

Arrays keep MATLAB's index order (``a[i-1, j-1, k-1]`` is ``a(i,j,k)``; mrAlign's "x" is the first
dimension). Everything is computed in double (MATLAB's volumes are double: cbiReadNifti's default
precision).

Memory: mrAlign's real volumes are large (a 320 x 320 x 224 source is 183 MB as double), and
MATLAB's code makes several whole-volume temporaries (estFilIntGrad alone holds six). Here the
work is done in slabs of slices -- convolutions slice by slice with the z-convolution over blocks of
output slices, interpolation slab by slab, histograms chunk by chunk -- which changes no
arithmetic: every output element is computed from the same operands in the same order as the
whole-volume code (a subset of a convolution's outputs, or one slab of an interpolation, is
bit-identical to that part of the whole result). Only sums over a whole volume (the mean noise,
the histogram's mean and variance) are added in another order than MATLAB's multithreaded sum:
differences of a few ulps of the sum, as between two MATLAB versions.

The summation order of MATLAB's built-in conv2 is not documented: the products are added here in
the kernel's order (``k(1)*a(i+m-1) + k(2)*a(i+m-2) + ...``), as a kernel-outer-loop
implementation does; convZ.m's own loop (taps of the flipped filter in order) is reproduced
exactly. A difference in that order changes a result by an ulp or so (docs/differences.md).
"""

from __future__ import annotations

import math

import numpy as np

from .. import mlab
from ..render.imgproc import interp3

__all__ = ["err_gauss_rob", "intensity_contrast_correction", "est_fil_int_grad", "conv_xyz_sep",
           "conv_xy_sep", "add_border_mirror", "mr_reduce_volume", "reduction_factor",
           "reduction_message", "interp_volume", "shift_origin_xform", "image_mosaic", "hist2",
           "mutual_information", "clip_range", "LPF_INTENSITY", "LPF_REDUCE", "ICC_LIMIT",
           "ICC_FMINSEARCH_OPTIONS"]

#: estFilIntGrad's low-pass filter, ``conv([1 4 6 4 1]/16, [1 4 6 4 1]/16)`` = [1 8 28 56 70 56 28
#: 8 1]/256 (exact in binary)
LPF_INTENSITY = np.convolve(np.array([1.0, 4, 6, 4, 1]) / 16, np.array([1.0, 4, 6, 4, 1]) / 16)
#: mrReduceVolume's low-pass filter
LPF_REDUCE = np.array([.0625, .25, .375, .25, .0625])
#: intensityContrastCorrection's saturation: values are clipped to +-4 standard deviations
ICC_LIMIT = 4
#: intensityContrastCorrection's fminsearch options (optimset('MaxFunEvals',10000,'MaxIter',10000))
ICC_FMINSEARCH_OPTIONS = {"MaxFunEvals": 10000, "MaxIter": 10000}

# elements per slab or chunk of the slab-wise loops (8 MB of doubles)
_CHUNK = 1_000_000


def _default_disp(text: str) -> None:
    """MATLAB's disp / mrMsgBox of an informational text: ``mlr.disp``."""
    from ..core.mlr import mlr
    mlr.disp(text)


# ==============================================================================================
# errGaussRob
# ==============================================================================================
def _seq_sum(a) -> float:
    """MATLAB's ``sum`` of a short vector, added left to right (MATLAB's order for short
    vectors is taken to be sequential; numpy's is pairwise)."""
    a = np.asarray(a).ravel()
    if a.size == 0:
        return 0.0
    return np.cumsum(a)[-1].item()


def _pgauss1d(x, mu, sigma2):
    """errGaussRob.m's subfunction: ``1/sqrt(2*pi*sigma2) * exp(-(1/2)*(x-mu).^2 / sigma2)``."""
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        return 1 / np.sqrt(2 * np.pi * sigma2) * np.exp(-(1 / 2) * (x - mu) ** 2 / sigma2)


def err_gauss_rob(P, x, hx) -> float:
    """``e = errGaussRob(P, x, hx)``: the robust error between the normalised histogram ``hx``
    (sampled at ``x``) and the weighted sum of two Gaussian densities -- P = [mean1 var1 mean2
    var2 weight1 weight2] -- ``sum(-1./(1+(p-hx).^2))`` (summed left to right, see
    :func:`_seq_sum`). A negative variance gives NaN here, where MATLAB's sqrt goes complex
    (docs/differences.md: fminsearch then treats the point as the worst)."""
    P = np.asarray(P, dtype=float).ravel()
    x = np.asarray(x, dtype=float)
    hx = np.asarray(hx, dtype=float)
    p1 = _pgauss1d(x, P[0], P[1])
    p2 = _pgauss1d(x, P[2], P[3])
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        p = (P[4] * p1 + P[5] * p2) / (P[4] + P[5])
        terms = -1. / (1 + ((p - hx)) ** 2)
    return _seq_sum(terms)


# ==============================================================================================
# separable convolutions: conv2sep / convXYsep / convZ / convXYZsep, addBorder
# ==============================================================================================
def _positions(index, n_out):
    """Normalise an output-position selection: None (all of ``n_out``), a ``(start, stop,
    step)`` tuple / range / slice (0-based, ``stop`` exclusive) -> a slice."""
    if index is None:
        return slice(0, n_out, 1)
    if isinstance(index, slice):
        start, stop, step = index.indices(n_out)
        return slice(start, stop, step)
    if isinstance(index, range):
        return slice(index.start, index.stop, index.step)
    start, stop, step = (int(v) for v in index)
    return slice(start, min(stop, n_out), step)


def _shifted(sl: slice, off: int) -> slice:
    return slice(sl.start + off, sl.stop + off, sl.step)


def _conv_valid(a, k, axis, index=None):
    """MATLAB's conv2 (one 1-D kernel) with shape 'valid' along ``axis`` of ``a``:
    ``out(i) = sum_j k(j) * a(i + m - 1 - j)`` (0-based), the products added in the kernel's
    order starting from 0. ``index``: only these output positions (see :func:`_positions`) --
    each computed with the same additions, so bit-identical to that part of the whole
    result."""
    k = np.asarray(k, dtype=float).ravel()
    m = k.size
    n_out = a.shape[axis] - m + 1
    pos = _positions(index, n_out)
    out = 0
    for j in range(m):
        sl = [slice(None)] * a.ndim
        sl[axis] = _shifted(pos, m - 1 - j)
        out = out + k[j] * a[tuple(sl)]
    return out


def _pad_zero(a, axis, B):
    """Zero border of ``B`` elements on both sides of ``axis`` (conv2's 'same' as the central
    part of the full convolution)."""
    if B == 0:
        return a
    widths = [(0, 0)] * a.ndim
    widths[axis] = (B, B)
    return np.pad(a, widths)


def _conv2sep_slice(im, xfilter, yfilter, shape, rows=None, cols=None):
    """``conv2sep(im, xfilter, yfilter, shape)`` of one 2-D image (conv2 along the rows -- x,
    dimension 2 -- then along the columns): 'same' or 'valid'; ``rows`` / ``cols`` select
    output positions."""
    xf = np.asarray(xfilter, dtype=float).ravel()
    yf = np.asarray(yfilter, dtype=float).ravel()
    for f in (xf, yf):
        if f.size % 2 == 0:
            raise ValueError("convXYZsep: filters of an odd length only")
    a = np.asarray(im, dtype=float)
    if shape == "same":
        a = _pad_zero(a, 1, (xf.size - 1) // 2)
    elif shape != "valid":
        raise ValueError(f"conv2sep: shape {shape!r} not supported ('same' or 'valid')")
    t = _conv_valid(a, xf, 1, cols)
    if shape == "same":
        t = _pad_zero(t, 0, (yf.size - 1) // 2)
    return _conv_valid(t, yf, 0, rows)


def conv_xy_sep(vol, xfilter, yfilter=None, shape="same", *, rows=None, cols=None):
    """``convXYsep(input, xfilter, yfilter, shape)``: each slice convolved separably
    (conv2sep: conv2 with xfilter along the rows, then with yfilter along the columns), shape
    'same' (zero borders: conv2's central part) or 'valid'. ``rows`` / ``cols`` (``(start,
    stop, step)``, 0-based) compute only those output positions."""
    vol = np.asarray(vol)
    if vol.ndim == 2:
        vol = vol[:, :, None]
    yfilter = xfilter if yfilter is None else yfilter
    return np.stack([_conv2sep_slice(vol[:, :, s], xfilter, yfilter, shape, rows, cols)
                     for s in range(vol.shape[2])], axis=2)


def _xyz_blocks(get_slice, nz, xfilter, yfilter, zfilter, zb, shape, rows=None, cols=None,
                slices=None, block_slices=None):
    """convXYZsep over blocks of output slices: yields ``(slice_numbers, block)`` with
    ``block[:, :, i]`` the output slice ``slice_numbers[i]`` (0-based) of
    ``convXYZsep(vol, xfilter, yfilter, zfilter, zb, shape)``, the volume given slice by slice
    by ``get_slice(s)``. Each slice is filtered in x and y (conv2sep) once per block that needs
    it; the border in z is made of the first / last filtered slice ('repeat') or zeros, and
    convZ.m's loop runs over the block (the taps of the flipped filter in order, from 0)."""
    zf = np.asarray(zfilter, dtype=float).ravel()
    if zf.size % 2 == 0:
        raise ValueError("convXYZsep: filters of an odd length only")
    if zb not in ("repeat", "zeros"):
        raise NotImplementedError(f"convXYZsep: border {zb!r} not ported ('repeat', 'zeros')")
    bz = (zf.size - 1) // 2
    m = zf.size
    ff = zf[::-1]                                  # convZ.m: filter = filter(length(filter):-1:1)
    pos = _positions(slices, nz)
    out_slices = list(range(pos.start, pos.stop, pos.step))
    if not out_slices:
        return
    cache = {}                                     # input slice -> its conv2sep, while needed

    def filtered(s):
        if s not in cache:
            cache[s] = _conv2sep_slice(get_slice(s), xfilter, yfilter, shape, rows, cols)
        return cache[s]

    shape2 = filtered(min(max(out_slices[0] - bz, 0), nz - 1)).shape
    if block_slices is None:
        per = max(1, int(np.prod(shape2)))
        block_slices = max(1, _CHUNK // per)
    zero_plane = None
    for b0 in range(0, len(out_slices), block_slices):
        zs = out_slices[b0:b0 + block_slices]
        # the bordered volume's slices t = zo .. zo+m-1 for each output slice zo: t is the
        # input's slice t - bz inside, the first / last one ('repeat') or zeros in the border
        t_lo, t_hi = zs[0], zs[-1] + m - 1
        sources = []
        for t in range(t_lo, t_hi + 1):
            s = t - bz
            if s < 0 or s >= nz:
                s = None if zb == "zeros" else (0 if s < 0 else nz - 1)
            sources.append(s)
        keep = {s for s in sources if s is not None}
        for s in [s for s in cache if s not in keep]:
            del cache[s]
        planes = []
        for s in sources:
            if s is None:
                if zero_plane is None:
                    zero_plane = np.zeros(shape2)
                planes.append(zero_plane)
            else:
                planes.append(filtered(s))
        tmp = np.stack(planes, axis=2)
        nzs = len(zs)
        contiguous = nzs == 1 or pos.step == 1
        idx = np.asarray(zs) - t_lo
        result = np.zeros(shape2 + (nzs,))
        for tap in range(m):                       # convZ.m: result += filter(tap)*input(:,:,inZ)
            sel = tmp[:, :, tap:tap + nzs] if contiguous else tmp[:, :, idx + tap]
            result = result + ff[tap] * sel
        del tmp, planes
        yield zs, result


def conv_xyz_sep(vol, xfilter, yfilter=None, zfilter=None, zb="zeros", shape="same", *,
                 rows=None, cols=None, slices=None):
    """``volf = convXYZsep(vol, xfilter, yfilter, zfilter, Zb, shape)``: separable convolution
    of a volume -- each slice by convXYsep (conv2 along x, then y; 'same' with zero borders, or
    'valid'), then convZ along z after a border of (length(zfilter)-1)/2 slices on each side:
    'repeat' (the first and last filtered slice) or 'zeros' (MATLAB's 'interpol' is not ported).
    The output has the input's number of slices. ``yfilter`` / ``zfilter`` default to
    ``xfilter``. ``rows`` / ``cols`` / ``slices``: ``(start, stop, step)`` (0-based) of the
    output to compute -- e.g. mrReduceVolume's ``inpFilt(1:f:end, ...)`` -- each element the
    same arithmetic as in the whole result. Filters of an odd length only."""
    vol = np.asarray(vol)
    if vol.ndim == 2:
        vol = vol[:, :, None]
    yfilter = xfilter if yfilter is None else yfilter
    zfilter = xfilter if zfilter is None else zfilter
    nz = vol.shape[2]

    def get_slice(s):
        return vol[:, :, s].astype(float, copy=False)

    pieces = list(_xyz_blocks(get_slice, nz, xfilter, yfilter, zfilter, zb, shape, rows, cols,
                              slices))
    if not pieces:
        ny = _conv2sep_slice(np.zeros(vol.shape[:2]), xfilter, yfilter, shape, rows, cols).shape
        return np.zeros(ny + (0,))
    return np.concatenate([b for _zs, b in pieces], axis=2)


def add_border_mirror(im, B: int):
    """``addBorder(im, B, B, 2)`` (method 2, 'specular'): a border of ``B`` pixels mirrored
    without the edge pixel (``imb(B:-1:1, ...) = im(2:B+1, ...)``), corners too. MATLAB's
    indexing fails for an image of fewer than B+1 rows or columns: ValueError."""
    im = np.asarray(im, dtype=float)
    if im.shape[0] < B + 1 or im.shape[1] < B + 1:
        raise ValueError("Index exceeds the number of array elements (addBorder needs at least "
                         f"{B + 1} rows and columns, got {im.shape[0]} x {im.shape[1]})")
    return np.pad(im, B, mode="reflect")


# ==============================================================================================
# estFilIntGrad and intensityContrastCorrection
# ==============================================================================================
def est_fil_int_grad(vol, pbyp=False, lpf=None):
    """``[Int, Noise] = estFilIntGrad(vol, PbyPflag, lpf)`` (the subfunction of
    intensityContrastCorrection.m; motionCompPreprocessing.m and intensityGradCorrection.m
    carry the same code): ``Int`` the local mean -- convXYZsep(volB, lpf, lpf, lpfZ, 'repeat',
    'valid') of the volume with a mirrored border of B = (length(lpf)-1)/2 pixels in x and y --
    and ``Noise`` the local variance, the same filtering of ``(volB - IntB).^2``. ``lpf``
    defaults to :data:`LPF_INTENSITY`; ``pbyp`` filters plane by plane (lpfZ = 1). The whole
    arrays (for small volumes and tests; intensity_contrast_correction computes Int slab by
    slab and only the mean of Noise it needs).

    The same algorithm as analysis/registration.py's est_fil_int_grad, which sums convZ's taps
    in the other order (an ulp of difference; that one serves motion compensation)."""
    vol = np.asarray(vol, dtype=float)
    if vol.ndim == 2:
        vol = vol[:, :, None]
    lpf = LPF_INTENSITY if lpf is None else np.asarray(lpf, dtype=float).ravel()
    lpfz = np.array([1.0]) if pbyp else lpf
    B = (lpf.size - 1) // 2
    nz = vol.shape[2]
    intensity = conv_xyz_sep_border(vol, lpf, lpfz, B)
    noise = np.empty_like(intensity)

    def noise_slice(s):
        d = add_border_mirror(vol[:, :, s], B) - add_border_mirror(intensity[:, :, s], B)
        return d ** 2

    for zs, block in _xyz_blocks(noise_slice, nz, lpf, lpf, lpfz, "repeat", "valid"):
        noise[:, :, zs] = block
    return intensity, noise


def conv_xyz_sep_border(vol, lpf, lpfz, B):
    """``convXYZsep(volB, lpf, lpf, lpfZ, 'repeat', 'valid')`` of the volume with
    ``addBorder(slice, B, B, 2)`` round each slice -- estFilIntGrad's Int -- slab by slab."""
    vol = np.asarray(vol)
    nz = vol.shape[2]
    out = np.empty(vol.shape[:2] + (nz,))

    def int_slice(s):
        return add_border_mirror(vol[:, :, s], B)

    for zs, block in _xyz_blocks(int_slice, nz, lpf, lpf, lpfz, "repeat", "valid"):
        out[:, :, zs] = block
    return out


def _crop_slices(crop):
    """1-based inclusive crop rows -> 0-based slices, as MATLAB's colon ``a:b`` indexes: empty
    when a > b (no index, so no error), else a, a+1, ... up to b -- a non-integer end stops at
    floor(b) --; a non-integer start, or one below 1, makes an invalid index (MATLAB's error)."""
    out = []
    for d in range(3):
        a, b = float(crop[0, d]), float(crop[1, d])
        if a > b:
            out.append(slice(0, 0))
            continue
        if a != math.floor(a):
            raise ValueError("Subscript indices must either be real positive integers or "
                             "logicals (crop)")
        if a < 1:
            raise ValueError("Index in position 1 is invalid. Array indices must be positive "
                             "integers (crop)")
        out.append(slice(int(a) - 1, int(math.floor(b))))
    return tuple(out)


def _matlab_disp_matrix(a) -> str:
    """What MATLAB's ``disp`` prints for a small matrix of whole numbers (the crop): columns six
    characters wide ('     3     3     3', as ``disp(magic(4))``; wider numbers get three blanks
    before them -- MATLAB's rule for those not checked)."""
    a = np.atleast_2d(np.asarray(a, dtype=float))
    texts = [[mlab.num2str(v) for v in row] for row in a]
    width = max(6, max(len(t) for row in texts for t in row) + 3)
    return "\n".join("".join(t.rjust(width) for t in row) for row in texts)


class _Hist:
    """mlab.hist's ``[counts, centers] = hist(y, nbins)`` built from the values' minimum and
    maximum (NaN left out; ``anyval`` False when there is no value) and then counted chunk by
    chunk with :meth:`add` -- bit for bit mlab.hist of all the values (the same edges, the same
    rule: a value counts in the bin of the number of edges ``xx + eps(xx)`` at or below it,
    clamped to 1..nbins), without the whole vector. The bin is found from the value's position
    and then checked against the exact edges (searchsorted's result, faster)."""

    def __init__(self, miny, maxy, anyval, nbins):
        nbins = int(nbins)
        self.nbins = nbins
        if not anyval:
            miny = maxy = float("nan")
        if miny == maxy:
            miny = miny - np.floor(nbins / 2) - 0.5
            maxy = maxy + np.ceil(nbins / 2) - 0.5
        with np.errstate(invalid="ignore", over="ignore"):
            binwidth = (maxy - miny) / nbins
            xx = miny + binwidth * np.arange(nbins + 1, dtype=float)
            xx[-1] = maxy
            self.centers = xx[:-1] + binwidth / 2
            self.edges = xx + np.spacing(np.abs(xx))
        self.miny, self.binwidth = miny, binwidth
        self.counts = np.zeros(nbins, dtype=np.int64)
        # mlab.hist counts nothing without a value or with an edge that is not finite
        self.valid = bool(anyval) and bool(np.all(np.isfinite(self.edges)))

    def add(self, v):
        """Count the values of the 1-D float array ``v`` (NaN must have been removed)."""
        if not self.valid or v.size == 0:
            return
        nb = self.nbins
        edges = self.edges
        if not self.binwidth > 0:                    # (a range within the subnormals)
            k = np.searchsorted(edges, v, side="right")
        else:
            with np.errstate(invalid="ignore", over="ignore"):
                g = np.floor((v - self.miny) / self.binwidth) + 1
            k = np.clip(g, 0, nb + 1).astype(np.int64)
            for _ in range(nb + 2):                  # (converges in one or two rounds)
                up = (k <= nb) & (edges[np.minimum(k, nb)] <= v)
                down = (k >= 1) & (edges[np.maximum(k - 1, 0)] > v)
                if not (up.any() or down.any()):
                    break
                k = k + up - down
        k = np.clip(k, 1, nb)
        self.counts += np.bincount(k - 1, minlength=nb).astype(np.int64)


def _hist_of_chunks(chunks, nbins: int):
    """mlab.hist's ``[counts, centers] = hist(y, nbins)`` of the values the zero-argument
    callable ``chunks()`` yields chunk by chunk (each a 1-D float array; NaN not counted) --
    called twice: the minimum and maximum first, then the counts (:class:`_Hist`)."""
    miny, maxy, anyval = math.inf, -math.inf, False
    for c in chunks():
        v = c[~np.isnan(c)]
        if v.size:
            anyval = True
            miny = min(miny, float(v.min()))
            maxy = max(maxy, float(v.max()))
    hist = _Hist(miny, maxy, anyval, nbins)
    if hist.valid:
        for c in chunks():
            hist.add(c[~np.isnan(c)])
    return hist.counts, hist.centers


def _flat_chunks(a, chunk=_CHUNK):
    """A zero-argument callable yielding ``a``'s values in chunks (1-D float views or copies;
    the order does not matter to a histogram)."""
    flat = np.asarray(a).reshape(-1)

    def gen():
        for i in range(0, flat.size, chunk):
            yield np.asarray(flat[i:i + chunk], dtype=float)
    return gen


def _slab_ranges(shape3, chunk=_CHUNK):
    """Slabs of whole slices of a 3-D array of ``shape3`` with about ``chunk`` elements each."""
    per = max(1, int(shape3[0]) * int(shape3[1]))
    step = max(1, chunk // per)
    return [(z0, min(z0 + step, int(shape3[2]))) for z0 in range(0, int(shape3[2]), step)]


def intensity_contrast_correction(vol, crop=None, return_params=False, *, fit=None, disp=None,
                                  overwrite_input=False):
    """``volIC = intensityContrastCorrection(vol, crop)``: intensity and contrast normalisation
    (Nestares & Heeger 2000). The intensity gradient is estimated as the local mean ``Int``
    (estFilIntGrad), the noise variance ``sigma2`` as the mean local variance over the crop, and
    the volume corrected Wiener-like: ``vol.*Int ./ (Int.^2 + sigma2)``. The histogram (256 bins,
    MATLAB's hist) of the corrected values in the crop (NaN left out) is then fitted with a
    mixture of two Gaussians by fminsearch on :func:`err_gauss_rob` -- start ``[mean var 1
    var/10 0.5 0.5]`` (var with N-1), MaxFunEvals and MaxIter 10000 -- and the volume
    normalised by the Gaussian whose mean is closer to 1: ``(v - mu)/sqrt(sigma2)``, clipped to
    +-4 (clip.m). A 4-D volume (x, y, z, t): every estimate is made on the mean over time
    (summed frame after frame) and applied to each frame.

    ``crop``: selectCropRegion's ``[[x0 y0 z0], [x1 y1 z1]]`` (1-based, inclusive), first
    clamped to ``[2 2 2]`` ... ``size - [2 2 2]``; None or empty: the whole volume. When the crop
    holds no value that is not NaN, MATLAB prints the crop (``disp``) and errors 'The cropped
    volume is empty': ValueError with that message.

    Returns ``volIC`` (double, the input's shape); with ``return_params`` ``(volIC, params)``,
    ``params`` a dict: ``p`` (fminsearch's 6 parameters), ``mu`` and ``sigma2`` (the Gaussian
    chosen), ``pinit``, ``h`` and ``x`` (the normalised histogram and its bin centres),
    ``counts`` (the histogram's counts),
    ``noise_sigma2``, ``crop`` (clamped, or None), ``fval``, ``exitflag``, ``output``.
    ``fit``: fminsearch's result to use instead of running it (6 numbers: for comparisons with
    MATLAB's fit). ``disp``: where MATLAB's disp output goes (default ``mlr.disp``).
    ``overwrite_input``: the result may be written into ``vol`` itself (a 3-D float64 array the
    caller does not need any more), saving a volume's memory."""
    disp = _default_disp if disp is None else disp
    arr = np.asarray(vol)
    two_d = arr.ndim == 2
    if two_d:
        arr = arr[:, :, None]
    nframes = arr.shape[3] if arr.ndim >= 4 else 1
    if arr.ndim > 4:
        raise ValueError("intensityContrastCorrection: a volume of at most 4 dimensions")
    if arr.ndim == 4 and nframes == 1:
        arr = arr[:, :, :, 0]
    if nframes > 1:
        mean_vol = np.zeros(arr.shape[:3])
        for f in range(nframes):                    # mean(vol, 4): summed frame after frame
            mean_vol += arr[:, :, :, f]
        mean_vol /= nframes
        v3 = mean_vol
    else:
        v3 = arr
    shape3 = v3.shape

    # crop(1,:) = max(crop(1,:), [2 2 2]); crop(2,:) = min(crop(2,:), size(vol) - [2 2 2])
    if crop is not None and np.size(crop) > 0:
        crop = np.array(crop, dtype=float).reshape(2, 3)
        crop[0] = np.maximum(crop[0], [2, 2, 2])
        crop[1] = np.minimum(crop[1], np.array(shape3, dtype=float) - 2)
        region = _crop_slices(crop)
    else:
        crop = None
        region = (slice(None), slice(None), slice(None))

    # --- intensity correction: Int whole, and only the mean of Noise over the crop ---
    lpf = LPF_INTENSITY
    B = (lpf.size - 1) // 2
    intensity = conv_xyz_sep_border(v3, lpf, lpf, B)
    total, count = 0.0, 0
    zsel = region[2]
    zr = range(shape3[2])[zsel]
    if len(zr):
        def noise_slice(s):
            d = add_border_mirror(v3[:, :, s], B) - add_border_mirror(intensity[:, :, s], B)
            return d ** 2
        for _zs, block in _xyz_blocks(noise_slice, shape3[2], lpf, lpf, lpf, "repeat", "valid",
                                      slices=(zr.start, zr.stop, 1)):
            nb = block[region[0], region[1], :]
            good = nb[~np.isnan(nb)]
            total += float(np.sum(good))
            count += good.size
    sigma2_noise = total / count if count else float("nan")

    # --- volI = vol.*int ./ denominator; volIC(:,:,:,f) = (volIC(:,:,:,f).*int) ./ denominator ---
    if nframes == 1:
        if overwrite_input and v3 is np.asarray(vol) and v3.dtype == np.float64 and \
                v3.flags.writeable:
            out = v3
        else:
            out = np.empty(shape3)
        for z0, z1 in _slab_ranges(shape3):
            it = intensity[:, :, z0:z1]
            with np.errstate(invalid="ignore", divide="ignore"):
                out[:, :, z0:z1] = v3[:, :, z0:z1] * it / (it ** 2 + sigma2_noise)
        vol_i = out                                 # (volI and volIC hold the same values)
    else:
        out = np.empty(arr.shape)
        for f in range(nframes):
            for z0, z1 in _slab_ranges(shape3):
                it = intensity[:, :, z0:z1]
                with np.errstate(invalid="ignore", divide="ignore"):
                    out[:, :, z0:z1, f] = arr[:, :, z0:z1, f] * it / (it ** 2 + sigma2_noise)
        with np.errstate(invalid="ignore", divide="ignore"):
            it = intensity[region]
            vol_i = v3[region] * it / (it ** 2 + sigma2_noise)
    del intensity

    # --- contrast correction: the histogram of the cropped, corrected values ---
    crop_view = vol_i[region] if nframes == 1 else vol_i

    def values():
        for z0, z1 in _slab_ranges(crop_view.shape):
            c = crop_view[:, :, z0:z1].reshape(-1)
            yield c[~np.isnan(c)]

    # pass 1: number, sum, minimum and maximum; pass 2: squared deviations and the counts
    n = 0
    s1 = 0.0
    miny, maxy = math.inf, -math.inf
    for c in values():
        if c.size:
            n += c.size
            s1 += float(np.sum(c))
            miny = min(miny, float(c.min()))
            maxy = max(maxy, float(c.max()))
    if n == 0:
        if crop is not None:
            disp(_matlab_disp_matrix(crop))
        raise ValueError("The cropped volume is empty")
    mean_v = s1 / n
    hist = _Hist(miny, maxy, True, 256)
    s2 = 0.0
    for c in values():
        d = c - mean_v
        s2 += float(np.dot(d, d))
        hist.add(c)
    var_v = s2 / (n - 1) if n > 1 else 0.0
    x = hist.centers
    h = hist.counts.astype(float)
    h = h / (_seq_sum(h) * (_seq_sum(np.diff(x)) / (x.size - 1)))
    pinit = np.array([mean_v, var_v, 1, var_v / 10, 0.5, 0.5])
    if fit is None:
        p, fval, exitflag, output = mlab.fminsearch(err_gauss_rob, pinit,
                                                    ICC_FMINSEARCH_OPTIONS, x, h, disp=disp)
    else:
        p = np.asarray(fit, dtype=float).ravel().copy()
        fval, exitflag, output = None, None, None
    # select the mean closer to 1
    if abs(p[0] - 1) > abs(p[2] - 1):
        mu, sigma2 = p[2], p[3]
    else:
        mu, sigma2 = p[0], p[1]
    del vol_i, crop_view

    # --- normalise, saturating for low and high values: clip(frame, -4, 4) ---
    limit = ICC_LIMIT
    with np.errstate(invalid="ignore"):
        root = np.sqrt(sigma2)
    if nframes == 1:
        for z0, z1 in _slab_ranges(shape3):
            with np.errstate(invalid="ignore", divide="ignore"):
                fr = (out[:, :, z0:z1] - mu) / root
            fr[fr < -limit] = -limit
            fr[fr > limit] = limit
            out[:, :, z0:z1] = fr
    else:
        for f in range(nframes):
            for z0, z1 in _slab_ranges(shape3):
                with np.errstate(invalid="ignore", divide="ignore"):
                    fr = (out[:, :, z0:z1, f] - mu) / root
                fr[fr < -limit] = -limit
                fr[fr > limit] = limit
                out[:, :, z0:z1, f] = fr
    if two_d:
        out = out[:, :, 0]
    if not return_params:
        return out
    params = {"p": np.asarray(p, dtype=float), "mu": float(mu), "sigma2": float(sigma2),
              "pinit": pinit, "h": h, "counts": hist.counts.copy(),
              "x": np.asarray(x, dtype=float),
              "noise_sigma2": sigma2_noise, "crop": crop, "fval": fval, "exitflag": exitflag,
              "output": output}
    return out, params


# ==============================================================================================
# mrReduceVolume
# ==============================================================================================
def _mat2str_column(v) -> str:
    """``mat2str`` of a column vector (15 significant digits): '[0.699999988079071;0.7;...]'."""
    v = np.asarray(v, dtype=float).ravel()
    if v.size == 1:
        return mlab.sprintf_g(v[0], 15)
    return "[" + ";".join(mlab.sprintf_g(x, 15) for x in v) + "]"


def reduction_factor(voxel_size, min_voxel_size):
    """mrReduceVolume's ``reductionFactor = ceil(max(1, minVoxelSize ./ voxelSize))`` (3 floats),
    or None when no voxel dimension is below ``min_voxel_size`` (no reduction)."""
    vs = np.asarray(voxel_size, dtype=float).ravel()
    mins = np.asarray(min_voxel_size, dtype=float)
    if not np.any(vs < mins):
        return None
    return np.ceil(np.maximum(1, mins / vs))


def reduction_message(voxel_size, min_voxel_size, image_name=""):
    """mrReduceVolume's message box text ('Please wait: <imageName> voxel size is [..;..;..].
    Reducing to [..;..;..]...'), or None when the volume is not reduced."""
    rf = reduction_factor(voxel_size, min_voxel_size)
    if rf is None:
        return None
    vs = np.asarray(voxel_size, dtype=float).ravel()
    return ("Please wait: " + str(image_name) + " voxel size is " + _mat2str_column(vs)
            + ". Reducing to " + _mat2str_column(vs * rf) + "...")


def mr_reduce_volume(volume, voxel_size, min_voxel_size, image_name="", *, disp=None):
    """``[reducedVolume, reductionMatrix] = mrReduceVolume(volume, voxelSize, minVoxelSize,
    imageName)``: when a voxel dimension is smaller than ``min_voxel_size`` the volume is
    low-pass filtered -- convXYZsep(volume, lpf, lpf, lpf, 'repeat', 'same') with lpf =
    [.0625 .25 .375 .25 .0625] (zero borders in x and y, repeated slices in z) -- and subsampled
    by ``reductionFactor = ceil(max(1, minVoxelSize ./ voxelSize))`` (``inpFilt(1:f(1):end,
    1:f(2):end, 1:f(3):end)``: only those outputs are computed); ``reductionMatrix =
    diag([reductionFactor; 1])`` takes the reduced volume's coordinates to the original's.
    Otherwise the volume itself (the same object) and ``eye(4)``. MATLAB's message box
    (:func:`reduction_message`, mat2str of the column voxel size) goes to ``disp`` (default
    ``mlr.disp``; a callable that ignores it to say nothing)."""
    disp = _default_disp if disp is None else disp
    rf = reduction_factor(voxel_size, min_voxel_size)
    if rf is None:
        return volume, np.eye(4)
    disp(reduction_message(voxel_size, min_voxel_size, image_name))
    v = np.asarray(volume)
    if v.ndim == 2:
        v = v[:, :, None]
    f = [int(r) for r in rf[:3]]
    reduced = conv_xyz_sep(v, LPF_REDUCE, LPF_REDUCE, LPF_REDUCE, "repeat", "same",
                           rows=(0, v.shape[0], f[0]), cols=(0, v.shape[1], f[1]),
                           slices=(0, v.shape[2], f[2]))
    return reduced, np.diag(np.r_[rf[:3], 1.0])


# ==============================================================================================
# interpVolume
# ==============================================================================================
def shift_origin_xform(origin=None) -> np.ndarray:
    """``shiftOriginXform(origin)``: eye(4) with ``(1:3,4) = origin - 1`` (default origin
    [0 0 0]: a shift by -1, from MATLAB's 1-based indices to NIfTI's 0-based ones)."""
    x = np.eye(4)
    o = np.zeros(3) if origin is None else np.asarray(origin, dtype=float).ravel()[:3]
    x[:3, 3] = o - 1
    return x


def _mm(A, B):
    """A matrix product of small matrices with the products added in k order (deterministic on
    every platform, as a plain dgemm loop; MATLAB's BLAS may fuse multiply-adds: ulps)."""
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    out = A[:, 0:1] * B[0:1, :]
    for k in range(1, A.shape[1]):
        out = out + A[:, k:k + 1] * B[k:k + 1, :]
    return out


def interp_volume(vol, xform, out_size, badval=np.nan):
    """``volInterp = interpVolume(vol, xform, inplaneSize, badval)``: ``vol`` resampled at
    ``xform`` times the coordinates of every voxel of an ``out_size`` grid -- ``xform`` maps
    0-based (NIfTI) source voxel coordinates to 0-based coordinates of ``vol``, so it is first
    conjugated by shiftOriginXform (``shiftXform \\ xform * shiftXform``) -- with interp3
    'linear' (render/imgproc.py: points on the volume's edge are inside, points beyond it get
    ``badval``, NaN by default), mrAlign's x being the first dimension (MATLAB's call
    ``interp3(vol, yi, xi, zi)`` swaps them back). Computed slab by slab (~0.5 M points at a
    time), so a 320 x 320 x 224 output needs a few tens of MB of temporaries besides itself."""
    S = shift_origin_xform()
    X = _mm(np.linalg.solve(S, np.asarray(xform, dtype=float)), S)
    n1, n2, n3 = (int(s) for s in np.ravel(out_size)[:3])
    out = np.empty((n1, n2, n3))
    xs = np.arange(1, n1 + 1, dtype=float)[:, None, None]
    ys = np.arange(1, n2 + 1, dtype=float)[None, :, None]
    per = max(1, n1 * n2)
    step = max(1, 500_000 // per)
    V = np.asarray(vol)
    for z0 in range(0, n3, step):
        z1 = min(z0 + step, n3)
        zs = np.arange(z0 + 1, z1 + 1, dtype=float)[None, None, :]
        # coordsXform = xform * [x; y; z; 1], the products added in order
        xi = ((X[0, 0] * xs + X[0, 1] * ys) + X[0, 2] * zs) + X[0, 3]
        yi = ((X[1, 0] * xs + X[1, 1] * ys) + X[1, 2] * zs) + X[1, 3]
        zi = ((X[2, 0] * xs + X[2, 1] * ys) + X[2, 2] * zs) + X[2, 3]
        out[:, :, z0:z1] = interp3(V, yi, xi, zi, "linear", badval)
    return out


# ==============================================================================================
# imageMosaic, hist2, mutualInformation, clipRange
# ==============================================================================================
def image_mosaic(volume1, volume2, N=None):
    """``mosaic = imageMosaic(volume1, volume2, N)``: a checkerboard of N x N blocks (default
    ``round(max(Ny,Nx)/15)``), ``volume1`` on the blocks where ``[ones(N) zeros(N); zeros(N)
    ones(N)]`` tiled from the top left corner is 1, ``volume2`` elsewhere, slice by slice, NaN
    set to 0 first. MATLAB fails for N = 0 (images under 8 pixels: ValueError here)."""
    v1 = np.asarray(volume1, dtype=float)
    v2 = np.asarray(volume2, dtype=float)
    if v1.shape != v2.shape:
        raise ValueError("imageMosaic: the two volumes must have the same size")
    two_d = v1.ndim == 2
    ny, nx = v1.shape[0], v1.shape[1]
    nz = int(np.prod(v1.shape[2:])) if v1.ndim > 2 else 1
    v1 = v1.reshape((ny, nx, nz), order="F")
    v2 = v2.reshape((ny, nx, nz), order="F")
    if N is None:
        N = int(mlab.mround(max(ny, nx) / 15))
    N = int(N)
    if N <= 0:
        raise ValueError("imageMosaic: a block size of 0 (MATLAB's repmat fails)")
    basic = np.block([[np.ones((N, N)), np.zeros((N, N))], [np.zeros((N, N)), np.ones((N, N))]])
    check = np.tile(basic, (math.ceil(ny / N), math.ceil(nx / N)))[:ny, :nx]
    notcheck = (check == 0).astype(float)
    mosaic = np.zeros((ny, nx, nz))
    for k in range(nz):
        s1 = v1[:, :, k].copy()
        s2 = v2[:, :, k].copy()
        s1[np.isnan(s1)] = 0
        s2[np.isnan(s2)] = 0
        mosaic[:, :, k] = check * s1 + notcheck * s2
    return mosaic[:, :, 0] if two_d else mosaic


def _good_range(a, n_total):
    """hist2.m / clipRange's range: the centres of the first and last of ``hist(v, 100)``'s bins
    holding more than ``length(v)/1000`` values (None when no bin does)."""
    cnt, val = _hist_of_chunks(_flat_chunks(a), 100)
    good = np.flatnonzero(cnt > n_total / 1000)
    if good.size == 0:
        return None
    return float(val[good.min()]), float(val[good.max()])


def hist2(v1, v2, nbins=None):
    """``[h, binWidths, bins] = hist2(v1, v2, nbins)`` (mrAlign/hist2.m): the joint histogram,
    nbins x nbins (default ``round(sqrt(numel/10))``), of two arrays of the same size over the
    range of each one's ``hist(v, 100)`` bins holding more than numel/1000 values (bin centres);
    value pairs fall in bin ``round((v - minVal)/binWidth)`` -- so the first half bin is left
    out -- and only those within 1..nbins in both count. ``binWidths = [w1 w2]``, ``bins =
    [minVal1:w1:maxVal1; ...]'`` as two columns (MATLAB fails when the two colon ranges differ in
    length, ValueError here). Chunk by chunk (the counts are exact either way)."""
    a = np.asarray(v1)
    b = np.asarray(v2)
    if a.shape != b.shape:
        raise ValueError("Array sizes must be equal")
    n = a.size
    if nbins is None:
        nbins = int(mlab.mround(math.sqrt(n / 10)))
    nbins = int(nbins)
    r1 = _good_range(a, n)
    r2 = _good_range(b, n)
    if r1 is None or r2 is None:
        raise ValueError("hist2: no bin of hist(v,100) holds more than length(v)/1000 values")
    min1, max1 = r1
    min2, max2 = r2
    w1 = (max1 - min1) / nbins
    w2 = (max2 - min2) / nbins
    bins1 = mlab.mcolon(min1, w1, max1).ravel()
    bins2 = mlab.mcolon(min2, w2, max2).ravel()
    if bins1.size != bins2.size:
        raise ValueError("Dimensions of arrays being concatenated are not consistent.")
    bins = np.column_stack([bins1, bins2]) if bins1.size else np.zeros((0, 2))
    h = np.zeros(nbins * nbins)
    fa = a.reshape(-1)
    fb = b.reshape(-1)
    for i in range(0, n, _CHUNK):
        ca = np.asarray(fa[i:i + _CHUNK], dtype=float)
        cb = np.asarray(fb[i:i + _CHUNK], dtype=float)
        with np.errstate(invalid="ignore", divide="ignore"):
            bi = mlab.mround((ca - min1) / w1)
            bj = mlab.mround((cb - min2) / w2)
        ok = (1 <= bi) & (bi <= nbins) & (1 <= bj) & (bj <= nbins)
        lin = (bi[ok].astype(np.int64) - 1) * nbins + (bj[ok].astype(np.int64) - 1)
        h += np.bincount(lin, minlength=nbins * nbins)
    return h.reshape(nbins, nbins), np.array([w1, w2]), bins


def mutual_information(a, b, normalize=0, nbins=None):
    """``[Iab, Pab, Pa, Pb] = mutualInformation(a, b, normalize, nbins)``: ``H(a) + H(b) -
    H(a,b)`` (or ``(H(a)+H(b))/H(a,b)`` with ``normalize``) from :func:`hist2`'s joint
    histogram, the entropies summing only the finite ``P.*log(P)`` terms. Default nbins
    ``round(sqrt(length(a)/10))`` -- MATLAB's length, the largest dimension, where hist2's own
    default counts every element. As in MATLAB, ``Pa`` (a 1 x nbins row) is the sum over hist2's
    first dimension -- b's marginal -- and ``Pb`` (nbins x 1) a's. (mrAlignGUI's
    mutual-information menu item is not in mrAlignGUI.fig and only warns 'not yet implemented':
    the function alone is ported.)"""
    if nbins is None:
        nbins = int(mlab.mround(math.sqrt(mlab.mlength(np.asarray(a)) / 10)))
    ab_hist, _w, _bins = hist2(a, b, nbins)
    a_hist = ab_hist.sum(axis=0, keepdims=True)    # sum(abHist, 1): 1 x nbins
    b_hist = ab_hist.sum(axis=1, keepdims=True)    # sum(abHist, 2): nbins x 1
    N = _seq_sum(a_hist)
    Pa = a_hist / N
    Pb = b_hist / N
    Pab = ab_hist / N

    def entropy(P):
        with np.errstate(divide="ignore", invalid="ignore"):
            H = P * np.log(P)
        return -_seq_sum(np.ravel(H, order="F")[np.isfinite(np.ravel(H, order="F"))])

    Ha, Hb, Hab = entropy(Pa), entropy(Pb), entropy(Pab)
    if normalize:
        with np.errstate(divide="ignore", invalid="ignore"):
            Iab = (Ha + Hb) / Hab
    else:
        Iab = Ha + Hb - Hab
    return float(Iab), Pab, Pa, Pb


def clip_range(image) -> np.ndarray:
    """mrAlignGUI.m's subfunction ``cRange = clipRange(image)``: the display clip of a volume --
    the centres of the first and last of ``hist(image(:), 100)``'s bins holding more than
    ``numel/1000`` values; ``[0 1]`` when no bin does (an image of NaN), ``[c c+1]`` when both
    are the same bin. Returns ``np.array([clipMin, clipMax])``. Chunk by chunk (a 320 x 320 x
    224 volume needs no copy of itself)."""
    a = np.asarray(image)
    r = _good_range(a, a.size)
    if r is None:
        clip_min, clip_max = 0.0, 1.0
    else:
        clip_min, clip_max = r
    if clip_max == clip_min:
        clip_max = clip_max + 1
    return np.array([clip_min, clip_max], dtype=float)
