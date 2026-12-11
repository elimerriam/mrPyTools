"""File > Print... (plot/mrprint.py: mrPrint) and what it is made of: the Image Processing
Toolbox's strel / imdilate / imerode / imfill / bwperim (render/imgproc.py), mrTools' upSample
and upBlur (io/flat.py), the FigureSpec pieces it added (plot/figure.py). Without Qt: synthetic
images and views, literal transcriptions of mrPrint.m's code written here statement by statement
(getROIPerimeterRGB, the circular aperture, the line clipping), MATLAB's published strel
neighbourhoods, and the example session's left flat map (read only). The comparison with
MATLAB's own figures is tests/test_mrprint_reference.py; the window that prints and saves them
is tested in tests/test_gui.py."""

import math
import os

import numpy as np
import pytest

import _example_data
from _session_factory import make_session
from mrpytools.core.mlr import close_session, mlr
from mrpytools.core.view import view_get, view_set
from mrpytools.io import flat as FL
from mrpytools.io.matfile import MatStruct
from mrpytools.plot import figure as FG
from mrpytools.plot import mrprint as MP
from mrpytools.render import imgproc as I

# mrPrint's messages (mlr.warn: warnings.warn without a GUI) are asserted on where they matter
pytestmark = pytest.mark.filterwarnings(r"ignore:\(mrPrint\):UserWarning")


@pytest.fixture(autouse=True)
def _fresh_warning():
    MP.reset_print_warning()
    yield
    MP.reset_print_warning()


# ==============================================================================================
# strel, imdilate, imerode, imfill, bwperim
# ==============================================================================================
# getnhood(strel('disk',8)) as MATLAB displays it ("Flat STREL object containing 185 neighbors.
# Decomposition: 4 STREL objects containing a total of 24 neighbors")
_DISK8_ROWS = [4, 3, 2, 1, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4]      # leading zeros per row


def test_strel_disk_is_matlabs_decomposed_disk():
    """strel('disk',R) with MATLAB's default N = 4: periodic lines plus, when they fall short,
    a horizontal and a vertical line -- the neighbourhoods MATLAB documents: R = 4 an octagon
    of 37 (4 lines, 12 neighbours), R = 5 of 69 in 9 x 9 (6 strels, 18), R = 8 of 185 in
    15 x 15 (4 strels, 24); R < 3 the Euclidean disk; R = 32 (mrPrint's) radius 31."""
    for r, shape, n, nseq, nnb in ((4, (7, 7), 37, 4, 12), (5, (9, 9), 69, 6, 18),
                                   (8, (15, 15), 185, 4, 24), (32, (63, 63), 3285, 6, 94)):
        nh = I.strel_disk(r)
        seq = I.strel_disk_lines(r)
        assert nh.shape == shape and int(nh.sum()) == n, r
        assert len(seq) == nseq and sum(len(c) for c in seq) == nnb, r
        assert np.array_equal(nh, nh.T) and np.array_equal(nh, nh[::-1, ::-1])
    nh8 = I.strel_disk(8)
    for row, lead in enumerate(_DISK8_ROWS):
        assert np.array_equal(nh8[row], np.r_[np.zeros(lead), np.ones(15 - 2 * lead),
                                              np.zeros(lead)].astype(bool)), row
    xx, yy = np.meshgrid(np.arange(-2, 3), np.arange(-2, 3))
    assert np.array_equal(I.strel_disk(2), xx ** 2 + yy ** 2 <= 4)
    with pytest.raises(ValueError):
        I.strel_disk_lines(2.5)


def test_strel_square_origin_and_validation():
    """strel('square',W): the origin is element floor((W+1)/2), so an even square reaches one
    pixel further down and right; W = 0 is empty; a fractional W errors (MATLAB's validation)."""
    assert sorted(map(tuple, I.strel_square(2)[0])) == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert sorted(map(tuple, I.strel_square(3)[0])) == [(a, b) for a in (-1, 0, 1)
                                                         for b in (-1, 0, 1)]
    assert {tuple(o) for o in I.strel_square(4)[0]} == {(a, b) for a in (-1, 0, 1, 2)
                                                         for b in (-1, 0, 1, 2)}
    assert len(I.strel_square(0)[0]) == 0
    with pytest.raises(ValueError):
        I.strel_square(2.5)
    x = np.zeros((5, 5), bool)
    x[2, 2] = True
    out = I.imdilate(x, I.strel_square(2))
    assert np.array_equal(np.argwhere(out), [[2, 2], [2, 3], [3, 2], [3, 3]])
    assert not I.imdilate(x, I.strel_square(0)).any()


def _brute(a, offsets, erode):
    """Dilation (any a(z - b)) / erosion (all a(z + b)) by an explicit list of offsets, pixel by
    pixel, nothing / everything beyond the image."""
    m, n = a.shape
    out = np.ones_like(a) if erode else np.zeros_like(a)
    for i in range(m):
        for j in range(n):
            vals = []
            for dr, dc in offsets:
                ii, jj = (i + dr, j + dc) if erode else (i - dr, j - dc)
                vals.append(bool(a[ii, jj]) if (0 <= ii < m and 0 <= jj < n) else erode)
            out[i, j] = all(vals) if erode else any(vals)
    return out


def test_imdilate_imerode_are_the_whole_neighbourhoods():
    """Dilating / eroding by the components in turn equals doing it by their whole neighbourhood
    -- MATLAB pads by the total reach, 0 for a dilation and 1 for an erosion -- also at the
    image's edges, and for the even square's one-sided reach."""
    rng = np.random.default_rng(4)
    a = rng.random((23, 29)) > 0.9
    a[0, 5] = a[22, 28] = True                    # on the edges
    for seq in (I.strel_disk_lines(5), I.strel_disk_lines(2), I.strel_square(2),
                I.strel_square(3)):
        full = I._offsets(I.imdilate(np.pad(np.ones((1, 1), bool), 12), seq)) \
            if len(seq) > 1 else seq[0]
        assert np.array_equal(I.imdilate(a, seq), _brute(a, full, False))
        d = I.imdilate(a, seq)
        assert np.array_equal(I.imerode(d, seq), _brute(d, full, True))
    # erosion: beyond the image counts as set (an all-ones image stays)
    assert I.imerode(np.ones((6, 7), bool), I.strel_disk_lines(5)).all()


def test_imfill_holes_is_four_connected():
    """imfill(BW,'holes'): background not reachable from the edge through 4-connected
    background is filled -- a pocket open only diagonally is a hole."""
    ring = np.zeros((9, 9), bool)
    ring[2, 2:7] = ring[6, 2:7] = ring[2:7, 2] = ring[2:7, 6] = True
    assert I.imfill_holes(ring)[3:6, 3:6].all()
    opened = ring.copy()
    opened[4, 6] = False                          # a gap: the inside reaches the edge
    assert not I.imfill_holes(opened)[3:6, 3:6].any()
    diag = np.zeros((7, 7), bool)                 # a pocket whose only exit is diagonal
    diag[1, 1:4] = diag[3, 1:3] = diag[1:4, 1] = True
    diag[2, 3] = True
    filled = I.imfill_holes(diag)
    assert filled[2, 2] and not diag[2, 2]
    assert np.array_equal(I.imfill_holes(np.zeros((4, 4), bool)), np.zeros((4, 4), bool))


def test_bwperim_four_connected_with_the_edge():
    b = np.zeros((6, 7), bool)
    b[1:5, 1:6] = True
    p = I.bwperim(b)
    assert p[1, 1:6].all() and p[4, 1:6].all() and p[1:5, 1].all() and p[1:5, 5].all()
    assert not p[2:4, 2:5].any()
    full = I.bwperim(np.ones((4, 5)))             # the edge counts as unset
    assert full[0].all() and full[-1].all() and not full[1:3, 1:4].any()


# ==============================================================================================
# upSample, upBlur
# ==============================================================================================
def _brute_upconv(x, filt, edges):
    """upConv of a vector by 2 with the origin at the filter's middle: out(i) = sum over the
    input k of x(k) * filt(i - 2k + mid), the filter's part beyond the result dropped ('zero',
    the MEX's); or ('reflect1', upConv.m's) the zero-stuffed vector reflected about its edge
    samples (rconv2: u(-p) = u(p), u(L-1+p) = u(L-1-p)) and convolved."""
    m = len(x)
    r = 2 * m
    mid = len(filt) // 2
    out = np.zeros(r)
    if edges == "zero":
        for i in range(r):
            for k in range(m):
                j = i - 2 * k + mid
                if 0 <= j < len(filt):
                    out[i] += x[k] * filt[j]
        return out
    u = np.zeros(r)
    u[::2] = x
    for i in range(r):
        for j in range(len(filt)):
            p = i + j - mid
            p = -p if p < 0 else (2 * (r - 1) - p if p > r - 1 else p)
            out[i] += u[p] * filt[j]
    return out


def test_up_sample_is_upconv_m_with_reflected_edges():
    """mrTools' upSample: [.125 .5 .75 .5 .125] after upsampling by 2, dim 1 then dim 2, level
    after level -- by default as upConv.m computes it (the edges reflected whatever upSample
    asks: Apple Silicon MATLAB has no compiled upConv), with ``edges='zero'`` as the MEX does
    (zeros beyond the edges, the image darkening towards them)."""
    filt = [0.125, 0.5, 0.75, 0.5, 0.125]
    rng = np.random.default_rng(1)
    for edges in ("reflect1", "zero"):
        kw = {} if edges == "reflect1" else {"edges": "zero"}
        for m in (5, 6, 9):
            x = rng.random(m)
            np.testing.assert_allclose(FL.up_sample(x.reshape(-1, 1), 1, **kw).ravel(),
                                       _brute_upconv(x, filt, edges), atol=1e-15)
            np.testing.assert_allclose(FL.up_sample(x.reshape(1, -1), 1, **kw).ravel(),
                                       _brute_upconv(x, filt, edges), atol=1e-15)
        im = rng.random((6, 7))
        one = FL.up_sample(im, 1, **kw)
        rows = np.stack([_brute_upconv(im[:, j], filt, edges) for j in range(7)], axis=1)
        both = np.stack([_brute_upconv(rows[i], filt, edges) for i in range(12)], axis=0)
        np.testing.assert_allclose(one, both, atol=1e-14)
        np.testing.assert_array_equal(FL.up_sample(im, 2, **kw),
                                      FL.up_sample(FL.up_sample(im, 1, **kw), 1, **kw))
        np.testing.assert_array_equal(FL.up_sample(im, 0, **kw), im)
    # away from the edges the two agree; at them 'zero' is darker (a constant image stays
    # constant with reflected edges, every output sample's taps summing to 1)
    im = rng.random((8, 9))
    a, b = FL.up_sample(im, 1), FL.up_sample(im, 1, edges="zero")
    np.testing.assert_allclose(a[3:-3, 3:-3], b[3:-3, 3:-3], atol=1e-14)
    np.testing.assert_allclose(FL.up_sample(np.ones((6, 6)), 2), 1.0, atol=1e-14)
    z = FL.up_sample(np.ones((6, 6)), 1, edges="zero")
    assert z[0, 0] < 1.0 and z[-1, -1] < 1.0 and abs(z[5, 5] - 1.0) < 1e-14
    with pytest.raises(ValueError):
        FL.up_sample(im, 1.5)
    with pytest.raises(ValueError):
        FL.up_sample(im, 1, edges="circular")


def test_up_blur_is_upconv_with_reflected_edges():
    """upBlur (mrTools' and matlabPyrTools', the same code): sqrt(2)*binom5, 'reflect1' edges --
    away from the edges the same as 'zero' with that filter; a constant image upsampled stays
    constant (x sqrt(2)^2) where the reflection keeps it."""
    rng = np.random.default_rng(2)
    im = rng.random((8, 9))
    filt = FL._named_filter("binom5")
    u = FL.up_blur(im, 1)
    assert u.shape == (16, 18)
    z = FL._up_conv(FL._up_conv(im, filt, 0, 2, edges="zero"), filt, 1, 2, edges="zero")
    np.testing.assert_allclose(u[4:-4, 4:-4], z[4:-4, 4:-4], atol=1e-14)
    np.testing.assert_allclose(FL.up_blur(np.ones((6, 6)), 1)[3:-3, 3:-3], 0.5, atol=1e-12)
    np.testing.assert_array_equal(FL.up_blur(im, 2), FL.up_blur(FL.up_blur(im, 1), 1))


# ==============================================================================================
# the FigureSpec pieces mrPrint uses
# ==============================================================================================
def test_figure_pieces_for_the_print_figure():
    t = FG.Text(1, 2, "lV1", edgecolor=[1, 1, 0], backgroundcolor=(0, 0, 0), fontsize=10)
    assert t.edgecolor == (1.0, 1.0, 0.0) and t.backgroundcolor == (0.0, 0.0, 0.0)
    assert t.fontsize == 10.0
    for bad in (dict(edgecolor=(1, 0)), dict(fontsize=0), dict(fontsize=float("nan"))):
        with pytest.raises(ValueError):
            FG.Text(0, 0, "x", **bad)
    cb = FG.Colorbar("southoutside", cmap=np.zeros((4, 3)), limits=[0, 1], ticks=[0, 0.5],
                     ticklabels=["0", "3.14"], title="ph", color=[1, 1, 1])
    assert cb.limits == (0.0, 1.0) and cb.ticks == [0.0, 0.5] and cb.color == (1.0, 1.0, 1.0)
    for bad in (dict(limits=(1, 1)), dict(ticks=[0, 1], ticklabels=["a"]),
                dict(ticklabels=["a"]), dict(color=(1, 1))):
        with pytest.raises(ValueError):
            FG.Colorbar("southoutside", **bad)
    p = FG.Panel(0, 0, image=FG.Image(np.zeros((2, 2, 3))), colorbar=cb)
    lo, hi, colors = FG.colorbar_colors(p)
    assert (lo, hi) == (0.0, 1.0) and colors.shape == (4, 3)
    p2 = FG.Panel(0, 0, image=FG.Image(np.arange(4.0).reshape(2, 2), clim=(0, 2)),
                  colorbar=FG.Colorbar())
    assert FG.colorbar_colors(p2)[:2] == (0.0, 2.0)
    with pytest.raises(ValueError):
        FG.colorbar_colors(FG.Panel(0, 0, image=FG.Image(np.zeros((2, 2, 3))),
                                    colorbar=FG.Colorbar()))
    assert FG.FigureSpec("f", 1, 1, bgcolor=[0, 0, 0]).bgcolor == (0.0, 0.0, 0.0)
    assert FG.FigureSpec("f", 1, 1).bgcolor is None


# ==============================================================================================
# masks
# ==============================================================================================
def _matlab_circular(base_im, black=0.0):
    """mrPrint.m:127-149, statement by statement (the for loop over circd = maxd:-1:mind)."""
    rows, cols = base_im.shape
    xc, yc = cols / 2, rows / 2
    x = np.arange(1, cols + 1) - xc
    y = np.arange(1, rows + 1) - yc
    xx, yy = np.meshgrid(x, y)
    d = np.sqrt(xx ** 2 + yy ** 2)
    maxd, mind = d.max(), d.min()
    circd = maxd
    k = 0
    while maxd - k >= mind - 1e-12:
        circd = maxd - k
        with np.errstate(invalid="ignore"):
            if not np.any(base_im[d <= circd] <= black):
                break
        k += 1
    return d > circd, circd


def test_circular_mask_is_mrprints_aperture():
    im = np.ones((40, 50))
    im[:3, :] = 0                                  # black rows at the top
    im[30:, 45:] = 0                               # and a black corner
    mask, circd, xc, yc = MP.circular_mask(im)
    m_mask, m_circd = _matlab_circular(im)
    assert circd == m_circd and np.array_equal(mask, m_mask)
    assert (xc, yc) == (25.0, 20.0) and not (im[~mask] <= 0).any()
    # nothing black: no mask; NaN is not black -- unless mask_nan
    nan = np.ones((20, 20))
    nan[:4] = np.nan
    mask, circd, *_ = MP.circular_mask(nan)
    assert not mask.any() and circd == pytest.approx(math.hypot(10, 10))
    mask2, circd2, *_ = MP.circular_mask(nan, mask_nan=True)
    assert mask2.any() and circd2 < circd
    np.testing.assert_array_equal(MP.remove_black_mask(np.array([[0, np.nan, 1]])),
                                  [[True, False, False]])
    np.testing.assert_array_equal(MP.remove_black_mask(np.array([[0, np.nan, 1]]),
                                                       mask_nan=True), [[True, True, False]])
    # every step fails (all black): circd keeps the loop's last value
    mask, circd, *_ = MP.circular_mask(np.zeros((6, 6)))
    m_mask, m_circd = _matlab_circular(np.zeros((6, 6)))
    assert circd == m_circd and np.array_equal(mask, m_mask)


# ==============================================================================================
# getROIPerimeterRGB
# ==============================================================================================
def _roi(x, y, color=(1.0, 0.0, 0.0)):
    return MatStruct(x=np.asarray(x, float), y=np.asarray(y, float), s=np.zeros(0),
                     color=np.asarray(color, float))


def _shape_rois(n=60):
    """A blob with a notch and a hole, a diagonal band, a small square near the bottom right
    (x: image rows, y: columns), on an n x n image."""
    xx, yy = np.meshgrid(np.arange(1, n + 1), np.arange(1, n + 1), indexing="ij")
    blob = (((xx - 20) ** 2 + (yy - 22) ** 2 < 9 ** 2) & ~((abs(yy - 22) < 2) & (xx > 20))
            & ~((xx - 19) ** 2 + (yy - 20) ** 2 < 2 ** 2))
    band = (abs(xx - yy - 5) < 2) & (xx > 30) & (xx < 55)
    sq = (xx >= 52) & (xx <= 58) & (yy >= 50) & (yy <= 58)
    out = []
    for shape, color in ((blob, (1, 0, 0)), (band, (0, 1, 0)), (sq, (0, 0, 1))):
        x, y = np.nonzero(shape)
        out.append(_roi(x + 1, y + 1, color))
    return out


def _shift_or(a, offsets):
    """out(z) = any a(z - b) over the offsets b, nothing beyond the image (a Minkowski sum),
    by slicing."""
    m, n = a.shape
    out = np.zeros_like(a, dtype=bool)
    for dr, dc in offsets:
        src = a[max(0, -dr):m - max(0, dr), max(0, -dc):n - max(0, dc)]
        out[max(0, dr):max(0, dr) + src.shape[0], max(0, dc):max(0, dc) + src.shape[1]] |= src
    return out


def _conv_dilate(a, nh):
    """Dilation by a symmetric odd neighbourhood: conv2(a, nh, 'same') > 0 (zeros beyond)."""
    return I.conv2_same(np.asarray(a, float), np.asarray(nh, float)) > 0


def _conv_erode(a, nh):
    """Erosion by a symmetric neighbourhood, everything beyond the image set: not a dilation
    of the complement (whose outside is then unset)."""
    return ~_conv_dilate(~np.asarray(a, bool), nh)


def _literal_perimeter(rois, image_size, f, w, filled, which, color_name="default"):
    """getROIPerimeterRGB (mrPrint.m:458-595) statement by statement on MATLAB's whole canvas,
    the morphology done another way (convolutions with the whole strel('disk',32)
    neighbourhood, shifted copies for the square)."""
    from mrpytools.core.colormaps import color2rgb
    from mrpytools.io.flat import blur_pyrtools
    from mrpytools.mlab import mcolon, mround
    up = (int(image_size[0]) * f, int(image_size[1]) * f)          # upSampImSize
    roi_rgb = np.zeros(up + (3,))
    roi_mask = np.zeros(up, bool)
    data_mask = None
    disk = I.strel_disk(32)
    for r, roi in enumerate(rois, start=1):
        x = roi.x * f
        y = roi.y * f
        sq = f * f
        hx = np.zeros(len(x) * sq)
        hy = np.zeros(len(y) * sq)
        for ii in range(1, f + 1):
            ox = (ii - f - .5) + f / 2
            for jj in range(1, f + 1):
                oy = (jj - f - .5) + f / 2
                hx[(ii - 1) * f + jj - 1::sq] = x + ox
                hy[(ii - 1) * f + jj - 1::sq] = y + oy
        hx, hy = mround(hx), mround(hy)
        good = (hx > 0) & (hy > 0) & (hx < up[1]) & (hy < up[0])
        bits = np.zeros(up)
        for a, b in zip(hy[good], hx[good]):                        # sub2ind(up, hy, hx)
            bits[int(a) - 1, int(b) - 1] = 1
        if f <= 2:
            bits = blur_pyrtools(bits, 2)
            bits[bits < np.median(bits)] = 0
            bits[bits != 0] = 1
        if r == which:
            data_mask = bits
            continue
        if filled:
            t = _conv_erode(_conv_dilate(bits, disk), disk)
            t = I.imfill_holes(t)
            if t.all():
                t[:] = False
            W = 2 * int(w)                                          # strel('square', 2w)
            o = (W + 1) // 2                                        # its origin (1-based)
            offs = [(a + 1 - o, b + 1 - o) for a in range(W) for b in range(W)]
            bits = _shift_or(I.bwperim(t), offs).astype(float)
        else:
            k = np.ravel(mcolon(-w, 1.0, w))
            e = np.exp(-(k / w) ** 2)
            filt = (np.outer(e, e) > .367).astype(float)
            bits = (I.conv2_same(bits, filt) > 0.1).astype(float) - bits
        color = (np.asarray(roi.color, float) if color_name == "default"
                 else np.asarray(color2rgb(color_name), float))
        roi_rgb += bits[:, :, None] * color
        roi_mask |= bits != 0
    return roi_rgb, roi_mask, data_mask


@pytest.mark.parametrize("f,w,filled,which,color", [
    (1, 1, 1, 0, "default"), (1, 2, 1, 0, "default"), (1, 1, 0, 0, "default"),
    (1, 2, 0, 0, "default"), (1, 1.5, 0, 0, "default"), (1, 1, 1, 2, "default"),
    (1, 1, 1, 0, "magenta"), (2, 1, 1, 0, "default")])
def test_roi_perimeter_is_getroiperimeterrgb(f, w, filled, which, color):
    """roi_perimeter_rgb against the statement-by-statement transcription (brute-force
    morphology, MATLAB's whole canvas): MATLAB's mode exactly; on a square image the fixed mode
    too (its canvas is the same)."""
    n = 60
    rois = _shape_rois(n)
    size = (n * f, n * f)
    want = _literal_perimeter(rois, size, f, w, filled, which, color)
    for matlab in (True, False):
        got = MP.roi_perimeter_rgb(rois, size, up_sample_factor=f, line_width=w,
                                   filled_perimeter=filled, which_roi_is_mask=which,
                                   roi_color=color, matlab=matlab, crop=False)
        np.testing.assert_allclose(got[0], want[0], atol=1e-12)
        np.testing.assert_array_equal(got[1], want[1])
        if which:
            np.testing.assert_array_equal(got[2], want[2])
        else:
            assert got[2] is None
    assert want[1].any()


@pytest.mark.parametrize("f,n", [(2, 150), (4, 50)])
def test_the_cropped_canvas_is_the_whole_canvas(f, n):
    """An upsampled canvas is computed where the image reaches plus a margin: the same outlines
    there as on MATLAB's whole canvas (4 / 16 times larger), the median counting the zeros
    left out."""
    xx, yy = np.meshgrid(np.arange(1, n + 1), np.arange(1, n + 1), indexing="ij")
    block = (xx >= n - 9) & (xx <= n - 1) & (yy >= n - 12) & (yy <= n - 2)   # at the edges
    x, y = np.nonzero(block)
    rois = [_roi(x + 1, y + 1, (1, 0, 0)), _roi([5, 5, 6], [n - 6, n - 5, n - 5], (0, 1, 0))]
    size = (n * f, n * f)
    whole = MP.roi_perimeter_rgb(rois, size, up_sample_factor=f, crop=False, matlab=True,
                                 which_roi_is_mask=2)
    part = MP.roi_perimeter_rgb(rois, size, up_sample_factor=f, matlab=True,
                                which_roi_is_mask=2)
    assert part[1].shape[0] < whole[1].shape[0]
    r, c = part[1].shape
    np.testing.assert_array_equal(part[1], whole[1][:r, :c])
    np.testing.assert_array_equal(part[0], whole[0][:r, :c])
    np.testing.assert_array_equal(part[2], whole[2][:r, :c])
    assert not whole[1][r:].any() and not whole[1][:, c:].any()
    assert part[1].any() and part[2].any()


def test_median_with_zeros():
    rng = np.random.default_rng(5)
    for extra in (0, 1, 7, 1000):
        v = np.concatenate([rng.random(50) * (rng.random(50) > 0.6), -rng.random(3)])
        full = np.concatenate([v, np.zeros(extra)])
        assert MP._median_with_zeros(v, extra) == pytest.approx(np.median(full), abs=1e-15)


def test_non_square_canvas_keeps_every_column():
    """MATLAB's canvas is rows x cols indexed (column, row): on a wide image the ROI pixels in
    the columns beyond the image's height are dropped -- no outline there; the fixed canvas
    (cols x rows) keeps them."""
    rois = [_roi(np.repeat(np.arange(90, 100), 10), np.tile(np.arange(300, 310), 10))]
    m = MP.roi_perimeter_rgb(rois, (200, 400), matlab=True)
    fx = MP.roi_perimeter_rgb(rois, (200, 400))
    assert not m[1].any()
    assert fx[1].shape == (400, 200) and fx[1].T[80:110, 290:320].any()
    sq = MP.roi_perimeter_rgb(rois, (400, 400), matlab=True)     # square: the same canvas
    np.testing.assert_array_equal(sq[1], MP.roi_perimeter_rgb(rois, (400, 400))[1])


def test_line_width_zero_and_fractional():
    rois = [_roi(np.repeat(np.arange(50, 60), 10), np.tile(np.arange(50, 60), 10))]
    assert MP.roi_perimeter_rgb(rois, (120, 120))[1].any()
    assert not MP.roi_perimeter_rgb(rois, (120, 120), line_width=0)[1].any()
    assert not MP.roi_perimeter_rgb(rois, (120, 120), line_width=0,
                                    filled_perimeter=0)[1].any()
    m = MP.roi_perimeter_rgb(rois, (120, 120), line_width=0, filled_perimeter=0, matlab=True)
    assert m[1].any() and (m[0] < 0).any()       # MATLAB: the ROI negated (black once clipped)
    with pytest.raises(ValueError):
        MP.roi_perimeter_rgb(rois, (120, 120), line_width=1.25, matlab=True)
    a = MP.roi_perimeter_rgb(rois, (120, 120), line_width=1.25)
    b = MP.roi_perimeter_rgb(rois, (120, 120), line_width=1.0)  # round(2.5) = 3 vs 2
    assert a[1].sum() > b[1].sum() > 0


# ==============================================================================================
# lines, labels, colour bar
# ==============================================================================================
def _matlab_clip(x, y, circd, xc, yc, method):
    """mrPrint.m:394-422 element by element."""
    x = np.array(x, float) - xc
    y = np.array(y, float) - yc
    d = np.sqrt(x ** 2 + y ** 2)
    if method == "Max radius":
        with np.errstate(divide="ignore", invalid="ignore"):
            ang = np.arctan(y / x)
        ysign = (y > 0) * 2 - 1
        xsign = (x > 0) * 2 - 1
        nx, ny = circd * np.cos(ang), circd * np.sin(ang)
        for i in np.ndindex(x.shape):
            if d[i] > circd:
                x[i], y[i] = nx[i], ny[i]
        return xsign * np.abs(x) + xc, ysign * np.abs(y) + yc
    for i in np.ndindex(x.shape):
        if d[i] > circd:
            x[i] = y[i] = np.nan
    return x + xc, y + yc


def test_roi_lines_scaled_and_clipped_to_the_aperture():
    lines = MatStruct(x=np.array([[1.5, 10.5, 30.5], [1.5, 20.5, 30.5]]),
                      y=np.array([[0.5, 10.5, 29.5], [5.5, 10.5, 30.5]]))
    roi = MatStruct(lines=lines, color=np.array([1.0, 0.0, 0.0]))
    for method in ("Remove", "Max radius"):
        pim = MP.PrintImage(maskType="Circular", rois=[(1, roi)], circd=12.0, xCenter=16.0,
                            yCenter=16.0, f=2)
        (t,) = MP.roi_lines(pim, {"roiLineWidth": 2, "roiOutOfBoundsMethod": method})
        wx, wy = _matlab_clip(lines.x * 2, lines.y * 2, 12.0, 16.0, 16.0, method)
        got_x = t.x.reshape(-1, 3)[:, :2].T
        got_y = t.y.reshape(-1, 3)[:, :2].T
        np.testing.assert_allclose(got_x, wx, equal_nan=True)
        np.testing.assert_allclose(got_y, wy, equal_nan=True)
        assert np.isnan(t.x.reshape(-1, 3)[:, 2]).all() and t.width == 2
        assert t.color == (1.0, 0.0, 0.0)
    pim = MP.PrintImage(maskType="None", rois=[(1, roi)], circd=None, xCenter=None,
                        yCenter=None, f=1)
    (t,) = MP.roi_lines(pim, {"roiLineWidth": 1, "roiColor": "green"})
    assert t.color == (0.0, 1.0, 0.0)
    np.testing.assert_allclose(t.x[:2], [1.5, 1.5])


def test_print_colorbar_labels():
    out = MatStruct(colorbarCmap=np.linspace(0, 1, 256 * 3).reshape(256, 3),
                    colorbarRange=np.array([[0.0, 2 * np.pi]]))
    cb = MP.print_colorbar(out, {"colorbarLoc": "SouthOutside", "colorbarTitle": "ph"},
                           (0, 0, 0))
    assert cb.location == "southoutside" and cb.limits == (0.0, 1.0)
    assert cb.ticks == [0.0, 0.25, 0.5, 0.75, 1.0]
    assert cb.ticklabels == ["0", "1.57", "3.14", "4.71", "6.28"]
    assert cb.title == "ph" and cb.title_size == 14 and cb.color == (0.0, 0.0, 0.0)
    m = MP.print_colorbar(out, {"colorbarLoc": "EastOutside"}, (1, 1, 1), matlab=True)
    assert m.ticks == [0.5, 64.5, 128.5, 192.5, 256.5] and m.location == "eastoutside"
    assert MP.print_colorbar(out, {"colorbarLoc": "None"}, (0, 0, 0)) is None
    mlr.warn = lambda msg: warned.append(msg)
    warned = []
    two = MatStruct(colorbarCmap=np.zeros((256, 3, 2)), colorbarRange=np.array([[0, 1], [2, 4]]))
    cb2 = MP.print_colorbar(two, {"colorbarLoc": "SouthOutside"}, (0, 0, 0))
    assert cb2.ticklabels[-1] == "1" and any("multiple overlays" in w for w in warned)
    assert MP.print_colorbar(two, {"colorbarLoc": "SouthOutside"}, (0, 0, 0),
                             matlab=True).ticks == []
    assert MP.print_colorbar(MatStruct(colorbarCmap=None, colorbarRange=None),
                             {"colorbarLoc": "SouthOutside"}, (0, 0, 0)) is None
    del mlr.warn


# ==============================================================================================
# a synthetic volume and surface session
# ==============================================================================================
@pytest.fixture
def vol_view(tmp_path, headless_ui):
    from test_surfcontours import volume_base
    v = make_session(str(tmp_path / "s"), [np.zeros((4, 4, 3, 5), np.float32)])
    view_set(v, "newBase", volume_base(dims=(30, 32, 6)))
    for name, (r0, c0), color in (("A", (5, 6), "red"), ("B", (18, 20), "green")):
        vox = [(r, c, 3) for r in range(r0, r0 + 6) for c in range(c0, c0 + 5)]
        cc = np.asarray(vox, float).T
        view_set(v, "newROI", MatStruct(name=name, color=color, voxelSize=np.array([[1.0, 1, 1]]),
                                        xform=np.eye(4),
                                        coords=np.vstack([cc, np.ones((1, cc.shape[1]))])))
    view_set(v, "showROIs", "all")
    view_set(v, "currentROI", 1)
    view_set(v, "curSlice", 3)
    view_set(v, "curCoords", [15, 16, 3])
    mlr.warn = headless_ui.warn                  # (make_session silenced warnings: record them)
    yield v
    close_session()


def test_dialog_rows_for_a_volume(vol_view):
    rows = MP.print_params_info(vol_view, MP._display(vol_view, None))
    names = [r[0] for r in rows]
    assert names == ["title", "backgroundColor", "colorbarLoc", "colorbarTitle", "roiLineWidth",
                     "roiColor", "roiOutOfBoundsMethod", "roiLabels", "upSampleFactor"]
    by = {r[0]: r for r in rows}
    assert by["colorbarLoc"][1] == MP.COLORBAR_LOCATIONS
    assert by["roiColor"][1][0] == "default" and "yellow" in by["roiColor"][1]
    assert by["upSampleFactor"][1:] == [0, "type=numeric", "round=1", "incdec=[-1 1]",
                                        "minmax=[1 inf]", by["upSampleFactor"][-1]]
    assert by["title"][1].startswith(os.path.basename(str(mlr.home_dir).rstrip("/")) + ": ")


def test_mr_print_a_volume(vol_view, headless_ui):
    """The figure of a volume slice: the image as the view shows it, the two ROIs' lines (each
    ROI one NaN-separated trace in its colour -- the selected one in selectedROIColor), their
    labels with their own names, the colour bar of the base's grey scale, the title; the
    figure shown in the graph window and the warning once per session."""
    v = vol_view
    spec = MP.mr_print(v, use_default=True)
    assert headless_ui.figures[-1].spec is spec and spec.name == "Print figure"
    assert spec.bgcolor == (1.0, 1.0, 1.0) and spec.font_size == 16
    (p,) = spec.panels
    from mrpytools.render.display import refresh_display
    out = refresh_display(v)
    np.testing.assert_array_equal(p.image.data, np.clip(out.img, 0, 1))
    assert p.equal and p.axis_off and p.title_color == (0.0, 0.0, 0.0)
    assert len(p.traces) == 2 and {t.width for t in p.traces} == {1.0}
    for t, roi in zip(p.traces, [r for r in out.roi if r is not None]):
        np.testing.assert_array_equal(t.x.reshape(-1, 3)[:, :2].T, roi.lines.x)
        assert t.color == tuple(roi.color)
    assert [t.text for t in p.texts] == ["A", "B"]
    assert p.texts[0].edgecolor == p.traces[0].color and p.texts[0].fontsize == 10
    assert p.colorbar.location == "southoutside" and p.colorbar.title == ""
    assert len(headless_ui.warnings) == 1 and "PDF or SVG" in headless_ui.warnings[0]
    MP.mr_print(v, use_default=True, show=False)
    assert len(headless_ui.warnings) == 1                     # once per session
    # the dialog: Cancel -> nothing; values given -> no dialog
    headless_ui.params_dialog = lambda *a, **k: None
    assert MP.mr_print(v) is None
    black = MP.mr_print(v, params={"backgroundColor": "black", "roiLineWidth": 0,
                                   "colorbarLoc": "None", "upSampleFactor": 1}, show=False)
    (q,) = black.panels
    assert black.bgcolor == (0.0, 0.0, 0.0) and q.title_color == (1.0, 1.0, 1.0)
    assert q.traces == [] and q.texts == [] and q.colorbar is None
    assert q.image.data.shape == (2 * p.image.data.shape[0], 2 * p.image.data.shape[1], 3)


def test_labels_name_their_own_rois(vol_view):
    """With ROI 1 selected, visibleROIs is [2 1]; MATLAB names the r-th outline (ROI order) with
    visibleROIs(r): the names swap. Each outline carries its own name here."""
    v = vol_view
    assert [int(x) for x in np.ravel(view_get(v, "visibleROIs"))] == [2, 1]
    fixed = MP.mr_print(v, use_default=True, show=False).panels[0].texts
    matlab = MP.mr_print(v, use_default=True, show=False, matlab=True).panels[0].texts
    assert [t.text for t in fixed] == ["A", "B"] and [t.text for t in matlab] == ["B", "A"]
    assert [(t.x, t.y) for t in fixed] == [(t.x, t.y) for t in matlab]


def test_upsampled_volume_image(vol_view):
    """A volume slice upsampled (maskType 'None': the mask is never applied): 2^upSampleFactor
    times each side, no NaN; a negative factor is refused."""
    v = vol_view
    good = MP.print_image(v, MP._display(v, None), {"upSampleFactor": 1})
    assert good.f == 2 and not np.isnan(good.img).any()
    out = MP._display(v, None)
    assert view_get(v, "baseType") == 0
    pim = MP.print_image(v, out, {"upSampleFactor": 2})
    assert pim.img.shape[:2] == (4 * out.img.shape[0], 4 * out.img.shape[1])
    with pytest.raises(ValueError):
        MP.print_image(v, out, {"upSampleFactor": -1})


def _synthetic_flat(monkeypatch, rows=24, cols=30, seed=7):
    """mrPrint's input for a flat map without a session: refreshMLRDisplay's image, its base
    (NaN outside a patch, as makeFlat's flats; nothing <= 0; its RGB grey) and no ROIs;
    viewGet baseType 1."""
    rng = np.random.default_rng(seed)
    img = rng.random((rows, cols, 3)) * 0.8 + 0.1
    base_im = np.full((rows, cols), 0.5)
    base_im[:3] = np.nan
    base_im[:, -2:] = np.nan
    out = MatStruct(img=img, base=MatStruct(im=base_im, RGB=np.full(img.shape, 0.5)), roi=[])
    monkeypatch.setattr(MP, "_vg", lambda v, *a: 1.0 if a and a[0] == "baseType" else None)
    return out


def test_upsampled_flat_whose_circular_mask_holds_nothing(monkeypatch):
    """Upsampling divides the blurred mask by its maximum (mrPrint.m:170). A flat map's
    'Circular' mask that finds no black pixel -- with MATLAB's masks (``mask_nan=False``) every
    flat makeFlat makes, NaN outside the patch -- holds nothing, and MATLAB divides 0 by 0: the
    mask turns NaN and then, masked (:211), the whole image. Here the mask stays 0 and the
    image is the upsampled image."""
    out = _synthetic_flat(monkeypatch)
    params = {"maskType": "Circular", "upSampleFactor": 1, "backgroundColor": "white"}
    fixed = MP.print_image(None, out, params, mask_nan=False)
    assert fixed.f == 2 and fixed.img.shape == (48, 60, 3)
    assert not fixed.mask.any() and not np.isnan(fixed.img).any()
    np.testing.assert_allclose(fixed.img, np.clip(MP._upsample_rgb(out.img, 1), 0, 1),
                               atol=1e-15)
    matlab = MP.print_image(None, out, params, matlab=True)
    assert np.isnan(matlab.mask).all() and np.isnan(matlab.img).all()
    # 'Remove black' finding nothing: the same; with a black pixel the mask is not empty and
    # both modes divide by its maximum alike
    rb = dict(params, maskType="Remove black")
    assert not np.isnan(MP.print_image(None, out, rb, mask_nan=False).img).any()
    assert np.isnan(MP.print_image(None, out, rb, matlab=True).img).all()
    out.base.im[10, 10] = 0.0
    np.testing.assert_array_equal(MP.print_image(None, out, rb, mask_nan=False).img,
                                  MP.print_image(None, out, rb, matlab=True).img)


def test_flat_masks_take_nan_for_black_by_default(monkeypatch):
    """The user's decision (2026-11-30): the masks see a flat's NaN outside as black, so
    'Remove black' masks exactly it and 'Circular' takes the largest circle about the image's
    centre with no NaN pixel -- a clean disk on the figure's colour. MATLAB's masks look for
    pixels <= 0 and find nothing on makeFlat's flats (``mask_nan=False``, ``matlab=True``)."""
    out = _synthetic_flat(monkeypatch)
    nan = np.isnan(out.base.im)
    for mask_type in ("Remove black", "Circular"):
        for bg, value in (("white", 1.0), ("black", 0.0)):
            params = {"maskType": mask_type, "backgroundColor": bg}
            default = MP.print_image(None, out, params)
            assert default.mask[nan].all(), (mask_type, bg)
            assert np.all(default.img[nan] == value), (mask_type, bg)
            plain = MP.print_image(None, out, params, mask_nan=False)
            assert not plain.mask.any()
            np.testing.assert_array_equal(MP.print_image(None, out, params, matlab=True).img,
                                          plain.img)
            np.testing.assert_array_equal(default.img[~default.mask.astype(bool)],
                                          plain.img[~default.mask.astype(bool)])
            if mask_type == "Remove black":
                assert not default.mask[~nan].any()
        if mask_type == "Circular":
            # 24 x 30, centre (15, 12): NaN rows 1-3 (nearest 9 away), columns 29-30 (14 away);
            # the radius steps down from the far corner, sqrt(15^2 + 12^2), 1 at a time
            assert default.circd == pytest.approx(math.hypot(15, 12) - 11)
            m2, circd, *_ = MP.circular_mask(out.base.im, mask_nan=True)
            assert default.circd == circd and not (~m2 & nan).any()


@pytest.mark.session
def test_the_nan_mask_on_the_real_flat(flat_view):
    """The default masks on the left flat, NaN outside its patch. Against MATLAB's
    (``mask_nan=False``: they find nothing there) every pixel moves (1 - mask) of the way to the
    background: 'Circular' leaves the circle it finds (radius circd about the centre) as it was
    and paints the rest the background, 'Remove black' changes exactly the NaN pixels that were
    not the background already, 'None' changes nothing; upsampled, the centre stays."""
    v = flat_view
    out = MP._display(v, None)
    nan = np.isnan(np.asarray(out.base.im, dtype=float))
    rows, cols = nan.shape
    _, circd, xc, yc = MP.circular_mask(out.base.im, mask_nan=True)
    y, x = np.mgrid[1:rows + 1, 1:cols + 1]
    outside = np.hypot(x - xc, y - yc) > circd
    for opts in ({"roiSmooth": 0}, {"roiSmooth": 0, "backgroundColor": "black"},
                 {"roiSmooth": 0, "maskType": "Remove black"},
                 {"roiSmooth": 0, "maskType": "None"}, {"roiSmooth": 0, "upSampleFactor": 1}):
        d = MP.mr_print(v, params=opts, show=False)
        p = MP.mr_print(v, params=opts, show=False, mask_nan=False)
        bg = np.asarray(d.bgcolor, dtype=float)
        di, pi_ = (np.asarray(s.panels[0].image.data, dtype=float) for s in (d, p))
        assert np.all(np.abs(di - bg) <= np.abs(pi_ - bg) + 1e-12), opts
        h, w = di.shape[:2]
        np.testing.assert_array_equal(di[h // 2, w // 2], pi_[h // 2, w // 2])
        mask_type = opts.get("maskType", "Circular")
        changed = np.any(di != pi_, axis=2)
        if mask_type == "None":
            assert not changed.any()
        elif "upSampleFactor" in opts:
            assert changed.any()
        elif mask_type == "Remove black":
            np.testing.assert_array_equal(changed, nan & np.any(pi_ != bg, axis=2))
        else:
            assert np.all(di[outside] == bg) and not changed[~outside].any(), opts
            assert outside.any() and (~outside).any()


def test_multi_axis_prints_the_single_axis_image(vol_view, headless_ui):
    v = vol_view
    view_set(v, "baseMultiAxis", 1)
    spec = MP.mr_print(v, use_default=True, show=False)
    from mrpytools.render.display import disp_base
    want = disp_base(v, 1, drawn=True)
    np.testing.assert_array_equal(spec.panels[0].image.data, np.clip(want.img, 0, 1))
    assert any("multi-axis" in w for w in headless_ui.warnings)
    with pytest.raises(TypeError):
        MP.mr_print(v, use_default=True, show=False, matlab=True)


@pytest.fixture
def surf_view(tmp_path, headless_ui):
    from test_surfcontours import octahedron, surface_base, volume_base
    v = make_session(str(tmp_path / "s"), [np.zeros((4, 4, 3, 5), np.float32)])
    view_set(v, "newBase", volume_base())
    wm, tris = octahedron(radius=4.0)
    gm, _ = octahedron(radius=6.0)
    view_set(v, "newBase", surface_base("s1_Inf", wm, gm, tris))
    view_set(v, "curBase", 2)
    view_set(v, "rotate", 30)
    view_set(v, "tilt", 20)
    yield v
    close_session()


@pytest.fixture
def surf_wm_view(tmp_path, headless_ui):
    """A surface whose name has no 'inf': thresholdCurvature's default is 0, so its three
    threshold rows (contingent on it) default to []."""
    from test_surfcontours import octahedron, surface_base, volume_base
    v = make_session(str(tmp_path / "s"), [np.zeros((4, 4, 3, 5), np.float32)])
    view_set(v, "newBase", volume_base())
    wm, tris = octahedron(radius=4.0)
    gm, _ = octahedron(radius=6.0)
    view_set(v, "newBase", surface_base("s1_WM", wm, gm, tris))
    view_set(v, "curBase", 2)
    view_set(v, "rotate", 30)
    view_set(v, "tilt", 20)
    yield v
    close_session()


def test_params_set_a_control_before_its_rows_defaults(surf_wm_view):
    """``params={'thresholdCurvature': 1}`` is the dialog with the box ticked: the threshold
    rows contingent on it take their defaults (mrParamsDefault of the rows as given leaves them
    [] -- a 0 default shuts them off --, and the surface was not thresholded)."""
    from mrpytools.core.paramsinfo import mr_params_default
    v = surf_wm_view
    out = MP._display(v, None)
    info = MP.print_params_info(v, out)
    rows = {r[0]: r for r in info}
    assert rows["thresholdCurvature"][1] == 0
    assert mr_params_default(info).thresholdValue is None
    tick = MP.mr_print(v, params={"thresholdCurvature": 1}, show=False, surface_size=120)
    full = MP.mr_print(v, params={"thresholdCurvature": 1, "thresholdMin": 0.2,
                                  "thresholdMax": 0.5,
                                  "thresholdValue": rows["thresholdValue"][1]},
                       show=False, surface_size=120)
    plain = MP.mr_print(v, params={"thresholdCurvature": 0}, show=False, surface_size=120)
    np.testing.assert_array_equal(tick.panels[0].image.data, full.panels[0].image.data)
    assert not np.array_equal(tick.panels[0].image.data, plain.panels[0].image.data)
    # a popup given: on top of its list, the others' defaults kept
    rows2 = MP._info_with_values(info, {"backgroundColor": "black", "nope": 3})
    assert dict((r[0], r[1]) for r in rows2)["backgroundColor"] == ["black", "white"]
    assert [r[0] for r in rows2] == [r[0] for r in info]


def test_which_roi_is_mask_matches_roi_numbers_only(monkeypatch):
    """getROIPerimeterRGB takes the ROI whose number equals whichROIisMask (r ==
    params.whichROIisMask): 1.5, -1 or a number past the last ROI match none -- 1.5 is not
    ROI 1 --, and MATLAB then errors (dataMask is [] with roiSmooth, undefined without); here
    the figure has no mask and a warning says why."""
    warned = []
    out = _synthetic_flat(monkeypatch, rows=60, cols=60)
    out.roi = _shape_rois(60)
    monkeypatch.setattr(mlr, "warn", warned.append)
    base = {"roiSmooth": 1, "maskType": "None", "roiLineWidth": 1, "filledPerimeter": 1,
            "roiColor": "default", "whichROIisMask": 0}
    plain = MP.print_image(None, out, base).img
    one = MP.print_image(None, out, dict(base, whichROIisMask=1)).img
    assert not np.array_equal(one, plain)
    for bad in (1.5, -1, 4, float("nan")):
        p = dict(base, whichROIisMask=bad)
        np.testing.assert_array_equal(MP.print_image(None, out, p).img, plain)
        assert any(f"whichROIisMask {bad:g}:" in w for w in warned), bad
        with pytest.raises(ValueError, match="incompatible sizes"):
            MP.print_image(None, out, p, matlab=True)
        with pytest.raises(NameError):
            MP.print_image(None, out, dict(p, roiSmooth=0), matlab=True)
    # roiSmooth off: the mask works here (MATLAB: dataMask undefined)
    m0 = MP.print_image(None, out, dict(base, whichROIisMask=1, roiSmooth=0)).img
    assert not np.array_equal(m0, MP.print_image(None, out, dict(base, roiSmooth=0)).img)
    with pytest.raises(NameError):
        MP.print_image(None, out, dict(base, whichROIisMask=1, roiSmooth=0), matlab=True)


def test_large_upsampling_is_refused_before_allocating(monkeypatch, vol_view, headless_ui):
    """upSampleFactor 4 of a 361 x 361 flat map is a 5776 x 5776 image (some 3 GB to compute):
    refused with a message before anything is allocated (mr_print warns and returns None;
    print_image raises); 3 (2888 x 2888) is made; ``max_pixels=None`` lifts the limit."""
    out = _synthetic_flat(monkeypatch, rows=361, cols=361)
    msg = MP.upsample_size_error(None, out, {"upSampleFactor": 4})
    assert msg and "5776 x 5776" in msg and "33.4 million" in msg
    assert MP.upsample_size_error(None, out, {"upSampleFactor": 3}) is None
    assert MP.upsample_size_error(None, out, {"upSampleFactor": 4}, max_pixels=None) is None
    assert MP.upsample_size_error(None, out, {"upSampleFactor": 0}) is None
    assert "upSampleFactor 1000 would make" in MP.upsample_size_error(
        None, out, {"upSampleFactor": 1000})                   # (the dialog's minmax: [1 inf])
    monkeypatch.setattr(MP, "_upsample_rgb", lambda *a, **k: pytest.fail("allocated"))
    with pytest.raises(ValueError, match="5776 x 5776"):
        MP.print_image(None, out, {"upSampleFactor": 4})
    monkeypatch.undo()
    v = vol_view
    n_figs = len(headless_ui.figures)
    assert MP.mr_print(v, params={"upSampleFactor": 2}, max_pixels=100) is None
    assert len(headless_ui.figures) == n_figs
    assert any("upSampleFactor 2 would make" in w for w in headless_ui.warnings)
    assert MP.mr_print(v, params={"upSampleFactor": 2}, show=False) is not None


def test_print_dialog_number_fields_keep_their_value_out_of_range(vol_view):
    """mrParamsDialog's buttonHandler (mrParamsDialog.m:575-597): a number outside minmax (by
    more than 1e-11) is refused and the field shows its old value again -- not clamped.
    upSampleFactor's default 0 is outside its minmax [1 inf]: Return in it keeps 0 (the port
    turned it into 1, upsampling the figure); roiLineWidth -1 keeps 1 (the port gave 0); in
    range a value is taken, rounded as round=1 says; a step that would leave the range keeps
    the value."""
    from mrpytools.core.paramsinfo import parse_params_info, parse_value, step_text
    rows = {p.name: p for p in parse_params_info(MP.print_params_info(vol_view,
                                                                      MP._display(vol_view,
                                                                                  None)))}
    up, width = rows["upSampleFactor"], rows["roiLineWidth"]
    assert up.minmax == (1.0, float("inf")) and width.minmax == (0.0, float("inf"))
    assert parse_value(up, "0", 0.0) == 0.0
    assert parse_value(up, "-3", 0.0) == 0.0 and parse_value(up, "2.6", 0.0) == 3.0
    assert parse_value(up, step_text(up, "0", 1), 0.0) == 1.0
    assert parse_value(up, step_text(up, "1", -1), 1.0) == 1.0
    assert parse_value(width, "-1", 1.0) == 1.0 and parse_value(width, "0", 1.0) == 0.0
    assert parse_value(width, "2.5", 1.0) == 2.5 and parse_value(width, "x", 1.0) == 1.0
    assert parse_value(width, "-1e-12", 1.0) == -1e-12          # MATLAB's 1e-11 slack


def test_mr_print_a_surface(surf_view, headless_ui):
    """A surface: the dialog's curvature rows (thresholdCurvature on for an 'inf' surface,
    thresholdValue the grey vertices' mean to 0.01), no ROI or upsampling rows; the figure an
    image of the surface on the background colour, framed tightly; two tones when asked."""
    v = surf_view
    out = MP._display(v, None)
    rows = {r[0]: r for r in MP.print_params_info(v, out)}
    assert list(rows) == ["title", "backgroundColor", "colorbarLoc", "colorbarTitle",
                          "thresholdCurvature", "thresholdValue", "thresholdMin", "thresholdMax"]
    assert rows["thresholdCurvature"][1] == 1
    rgb = np.asarray(out.img).reshape(-1, 3)
    grey = (rgb[:, 0] == rgb[:, 1]) & (rgb[:, 2] == rgb[:, 1])
    assert rows["thresholdValue"][1] == pytest.approx(round(rgb[grey, 0].mean() * 100) / 100)
    spec = MP.mr_print(v, params={"thresholdCurvature": 0}, show=False, surface_size=120)
    img = spec.panels[0].image.data
    assert max(img.shape[:2]) <= 121 and img.shape[2] == 3
    assert np.all(img[0, 0] == 1.0)                            # the white background
    centre = img[img.shape[0] // 2, img.shape[1] // 2]
    assert not np.all(centre == 1.0)                           # the surface
    two = MP.mr_print(v, params={"thresholdCurvature": 1, "thresholdValue": 0.5,
                                 "thresholdMin": 0.2, "thresholdMax": 0.7,
                                 "backgroundColor": "black"}, show=False,
                      surface_size=120).panels[0].image.data
    inside = ~np.all(two == 0.0, axis=2)
    assert two[inside].min() >= 0.2 - 1e-12 and two[inside].max() <= 0.7 + 1e-12
    # the vertices: grey ones below the threshold become thresholdMin, the others thresholdMax
    colors = np.array([[0.3, 0.3, 0.3], [0.6, 0.6, 0.6], [0.5, 0.5, 0.5], [1, 0, 0]])
    t = MP._threshold(colors, {"thresholdValue": 0.5, "thresholdMin": 0.2,
                               "thresholdMax": 0.7})
    np.testing.assert_array_equal(t, [[0.2] * 3, [0.7] * 3, [0.7] * 3, [1, 0, 0]])


# ==============================================================================================
# the rasteriser
# ==============================================================================================
def test_render_surface_draws_the_nearer_face_with_interpolated_colours():
    """Two squares one behind the other, seen from the front (view(0, 0): x to the right, z up,
    the camera on the -y side): the nearer one shows, its vertex colours interpolated; the
    background outside; a patch blends over its own faces; XDir reversed mirrors the picture;
    camup -z turns it by 180 degrees; a face with a NaN colour is not drawn."""
    sq = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)            # (x, z)
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    near = dict(vertices=np.c_[sq[:, 0], np.full(4, -5.0), sq[:, 1]], faces=faces,
                colors=np.array([[1, 0, 0], [1, 0, 0], [0, 0, 1], [0, 0, 1]], float))
    far = dict(vertices=np.c_[sq[:, 0] + 5, np.zeros(4), sq[:, 1]], faces=faces,
               colors=np.ones((4, 3)) * .5)

    def draw(meshes, up=1, rev=False):
        return MP.render_surface(meshes, 0, 0, up, size=150, bgcolor=(0, 1, 0), margin=0.0,
                                 xdir_reverse=rev)
    img = draw([far, near])
    assert img.shape == (100, 150, 3)                        # 15 wide, 10 tall: 10 px a unit
    left = img[50, 45]                                         # x 4.55: the near square
    assert left[1] == 0 and left[0] > 0 and left[2] > 0        # red to blue
    assert np.allclose(img[50, 135], 0.5)                      # x 13.55: only the far one
    top, bottom = img[2, 45], img[97, 45]                      # z 9.75 (blue) and 0.25 (red)
    assert top[2] > 0.9 and bottom[0] > 0.9
    np.testing.assert_allclose(draw([far, near], rev=True), img[:, ::-1], atol=1e-12)
    np.testing.assert_allclose(draw([far, near], up=-1), img[::-1, ::-1], atol=1e-12)
    patch = np.full((4, 3), np.nan)
    patch[[0, 1, 2]] = [1, 1, 1]                               # face 0 only (x > z)
    p = draw([far, dict(near, patches=[(patch, 0.5)])])
    np.testing.assert_allclose(p[90, 90], 0.5 * img[90, 90] + 0.5, atol=1e-12)  # x 9, z 1
    np.testing.assert_array_equal(p[7, 7], img[7, 7])                           # x .75, z 9.3
    nan_near = dict(near, colors=np.array([[np.nan, 0, 0], [1, 0, 0], [0, 0, 1], [0, 0, 1]]))
    np.testing.assert_array_equal(draw([far, nan_near])[50, 45], [0, 1, 0])   # neither face
    empty = MP.render_surface([], 0, 90, size=8, bgcolor=(1, 1, 1))
    assert empty.shape == (8, 8, 3) and np.all(empty == 1)
    # looking straight down (view(0, 90)): x right, y up; camup -z turns it over
    top_view = MP.render_surface([far], 0, 90, 1, size=60, margin=0.0, xdir_reverse=False)
    flipped = MP.render_surface([far], 0, 90, -1, size=60, margin=0.0, xdir_reverse=False)
    np.testing.assert_allclose(flipped, top_view[::-1, ::-1], atol=1e-12)


# ==============================================================================================
# the example session's left flat map (read only)
# ==============================================================================================
@pytest.fixture
def flat_view(session_dir, headless_ui):
    from mrpytools.core.mlr import open_session
    from mrpytools.core.view import new_view
    from mrpytools.io import matfile
    from mrpytools.io.anat import load_anat
    from mrpytools.io.matfile import as_list
    from mrpytools.io.session import load_analysis_file
    anat = os.path.join(session_dir, "Anatomy")
    # the left Rad45 flat, found by the part of its name that is not the subject's ID
    flat_file = _example_data.find_name(anat, "*_left_WM_Flat_77_44_114_Rad45.hdr")
    open_session(session_dir)
    v = new_view()
    view_set(v, "curGroup", "Averages")
    view_set(v, "curScan", 1)
    view_set(v, "newAnalysis", load_analysis_file(
        os.path.join(session_dir, "Averages", "corAnal", "corAnal.mat")))
    view_set(v, "curOverlay", 3)
    lv = matfile.loadmat(os.path.join(session_dir, "mrLastView.mat"), variable_names=["view"])
    r1 = as_list(lv["view"].ROIs)[0]
    r2 = r1.copy()
    keep = r2.coords[0] < np.median(r2.coords[0])
    r2.coords = r2.coords[:, keep]
    r2.name, r2.color = "lV1half", "cyan"
    view_set(v, "newROI", r1)
    view_set(v, "newROI", r2)
    view_set(v, "currentROI", 1)
    load_anat(v, flat_file, anat)
    yield v
    close_session()


@pytest.mark.session
def test_flat_print_defaults(flat_view, headless_ui):
    """The left flat map with the defaults: the dialog's flat rows; the smoothed outlines
    painted into the image (roiSmooth: no lines), only near the ROIs; the labels; the
    colour bar of ph (0 ... 2 pi); the circular mask takes the NaN outside the patch for black
    (MATLAB's finds nothing to mask there: ``mask_nan=False``)."""
    v = flat_view
    out = MP._display(v, None)
    names = [r[0] for r in MP.print_params_info(v, out)]
    assert names[4:] == ["maskType", "roiLineWidth", "roiColor", "roiOutOfBoundsMethod",
                         "roiLabels", "roiSmooth", "whichROIisMask", "filledPerimeter",
                         "upSampleFactor"]
    spec = MP.mr_print(v, use_default=True, show=False)
    (p,) = spec.panels
    assert p.traces == [] and [t.text for t in p.texts] == ["lV1", "lV1half"]
    plain = MP.mr_print(v, params={"roiSmooth": 0}, show=False).panels[0]
    changed = np.any(p.image.data != plain.image.data, axis=2)
    assert 500 < changed.sum() < 5000
    assert len(plain.traces) == 2
    matlabs = MP.mr_print(v, params={"roiSmooth": 0}, show=False, mask_nan=False).panels[0]
    np.testing.assert_array_equal(matlabs.image.data, np.clip(out.img, 0, 1))  # nothing masked
    assert np.all(plain.image.data[0, 0] == 1.0)              # the corner: white
    rows, cols = plain.image.data.shape[:2]
    np.testing.assert_array_equal(plain.image.data[rows // 2, cols // 2],
                                  matlabs.image.data[rows // 2, cols // 2])
    assert p.colorbar.ticklabels == ["0", "1.57", "3.14", "4.71", "6.28"]
    assert p.colorbar.title == "ph"
    # an ROI as mask: outside ROI 2 only the base (grey); works with roiSmooth off too
    m = MP.mr_print(v, params={"whichROIisMask": 2}, show=False).panels[0].image.data
    m0 = MP.mr_print(v, params={"whichROIisMask": 2, "roiSmooth": 0}, show=False)
    assert m0 is not None
    grey = np.isclose(m[:, :, 0], m[:, :, 1]) & np.isclose(m[:, :, 1], m[:, :, 2])
    assert grey.mean() > 0.8
    with pytest.raises(NameError):
        MP.mr_print(v, params={"whichROIisMask": 2, "roiSmooth": 0}, show=False, matlab=True)
    headless_ui.calls.clear()
    MP.mr_print(v, params={"whichROIisMask": 5}, show=False)
    assert any("whichROIisMask 5" in w for w in headless_ui.warnings)
    # upsampled with nothing masked: MATLAB's NaN image
    up = MP.mr_print(v, params={"upSampleFactor": 1}, show=False, matlab=True)
    assert np.isnan(up.panels[0].image.data).all()
    up_fixed = MP.mr_print(v, params={"upSampleFactor": 1}, show=False)
    assert not np.isnan(up_fixed.panels[0].image.data).any()
