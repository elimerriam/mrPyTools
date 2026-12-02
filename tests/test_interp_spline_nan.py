"""A 'spline' of data that hold a NaN is 'linear' by default, with a warning -- the user's decision
of 2026-12-01 (render/interpn.py; docs/differences.md, "'cubic' / 'spline' with NaN in the data").
``matlab=True``, or ``render.interpn.MATLAB_SPLINE_NAN = True``, keeps MATLAB R2025b's rule: every
slice across the last griddedInterpolant dimension that holds a NaN is dropped (compared with
MATLAB in tests/test_interp_reference.py, transcribed in tests/test_interp_cubic.py).

For interp3, interp2, interpn (an array, and a series read frame by frame), Gridded /
interp3_prepare, warpAffine3 (with and without a border), warpAffineInterp3 and Apply MotionComp
Transforms' frame reader: the default gives exactly -- bit for bit -- what the same function gives
for 'linear', and says so once per call (through ``warn`` when it is given, else ``mlr.warn``);
data without NaN give the spline they always gave (the default and MATLAB's rule agree there,
without a warning); ``matlab=True`` and the flag give MATLAB's rule."""

from types import SimpleNamespace

import numpy as np
import pytest

from _session_factory import make_session
from mrpytools.analysis import applymotioncomp as AMC
from mrpytools.analysis.registration import warp_affine3, warp_affine_interp3
from mrpytools.core.mlr import close_session
from mrpytools.core.view import view_get
from mrpytools.io.tseries import load_tseries
from mrpytools.render import interpn as IN
from mrpytools.render.imgproc import interp2, interp3, interp3_prepare
from mrpytools.render.interpn import (Gridded, LazyLast, interpn, interpn_linear,
                                      spline_nan_fallback, spline_nan_message)

pytestmark = pytest.mark.filterwarnings("ignore:.*interpolated with 'linear' instead of 'spline'")

A_ROT = np.array([[0.995, -0.0998, 0, 0.8], [0.0998, 0.995, 0, -0.5], [0, 0, 1, 0.3],
                  [0, 0, 0, 1.0]])
EXTRAPS = (None, -5.0, np.nan)
MATLAB_LINE = "Warning: All data points with NaN in their value will be ignored."


def _same(a, b):
    """Bit for bit: one dtype and shape, the same numbers, NaN where NaN, the same signs."""
    a, b = np.asarray(a), np.asarray(b)
    assert a.dtype == b.dtype and a.shape == b.shape, (a.dtype, a.shape, b.dtype, b.shape)
    assert np.array_equal(a, b, equal_nan=True)
    ok = ~np.isnan(a)
    assert np.array_equal(np.signbit(a.real[ok]), np.signbit(b.real[ok]))


def _volume(rng, shape=(6, 7, 5), nans=((2, 3, 1), (4, 5, 3)), cplx=False):
    V = rng.normal(size=shape) * 5 + 50
    if cplx:
        V = V + 1j * rng.normal(size=shape)
    for p in nans:
        V[p] = np.nan
    return V


def _queries(rng, shape, m=300):
    """Points inside and up to half a voxel outside, ten grid nodes, a NaN, an Inf and a -Inf."""
    q = [rng.uniform(0.5, n + 0.5, m) for n in shape]
    for d, c in enumerate(q):
        c[:3] = [np.nan, np.inf, -np.inf] if d == 0 else [2.0, 2.0, 2.0]
        c[3:13] = np.arange(10) % shape[d] + 1.0
    return q


@pytest.fixture(autouse=True)
def _every_call_warns(monkeypatch):
    """The tests here check the warning of every call: no once-a-minute rule (its own test below
    puts the interval back)."""
    monkeypatch.setattr(IN, "SPLINE_NAN_REPEAT_SECONDS", 0.0)


class _Counting:
    """An array that counts the frames read."""

    def __init__(self, a):
        self.a, self.shape, self.dtype, self.reads = a, a.shape, a.dtype, []

    def __getitem__(self, key):
        self.reads.append(int(key[-1]))
        return self.a[key]


# ----------------------------------------------------------------------------------------------
# interp3, interp2, interpn
# ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("cplx", [False, True])
def test_interp3_spline_with_nan_is_its_linear(headless_ui, cplx):
    rng = np.random.default_rng(1)
    V = _volume(rng, cplx=cplx)
    q = _queries(rng, V.shape)
    for extrap in EXTRAPS:
        headless_ui.calls.clear()
        got = interp3(V, q[1], q[0], q[2], "spline", extrap)
        assert headless_ui.warnings == [spline_nan_message("interp3", "slice")]
        assert headless_ui.warnings[0] == (
            "(interp3) Data with NaN interpolated with 'linear' instead of 'spline' (MATLAB's "
            "spline would drop every slice holding a NaN; matlab=True reproduces it)")
        _same(got, interp3(V, q[1], q[0], q[2], "linear", extrap))
    shaped = [c.reshape(20, 15) for c in q]
    _same(interp3(V, shaped[1], shaped[0], shaped[2], "spline"),
          interp3(V, shaped[1], shaped[0], shaped[2], "linear"))
    # linear in every respect: NaN outside without an extrap, where a spline extrapolates ...
    assert np.isnan(interp3(V, [0.6], [2.0], [2.0], "spline")[0])
    assert np.isfinite(interp3(np.nan_to_num(V), [0.6], [2.0], [2.0], "spline")[0])
    # ... NaN only where a NaN sample has a weight: the NaN's node, not the node beside it
    assert np.isnan(interp3(V, [4.0], [3.0], [2.0], "spline")[0])          # V[2, 3, 1]
    assert interp3(V, [5.0], [3.0], [2.0], "spline")[0] == V[2, 4, 1]


def test_interp2_spline_with_nan_is_its_linear(headless_ui):
    rng = np.random.default_rng(2)
    A = rng.normal(size=(6, 7)) * 3
    A[2, 3] = np.nan
    q = _queries(rng, A.shape)
    for extrap in EXTRAPS:
        headless_ui.calls.clear()
        got = interp2(A, q[1], q[0], "spline", extrap)
        assert headless_ui.warnings == [spline_nan_message("interp2", "row")]
        _same(got, interp2(A, q[1], q[0], "linear", extrap))


@pytest.mark.parametrize("shape,nan,unit", [((6, 7, 5), (2, 3, 1), "slice"),
                                            ((5, 6, 4, 7), (1, 2, 3, 4), "frame"),
                                            ((6, 7), (2, 3), "column"), ((9,), (3,), "sample")])
def test_interpn_spline_with_nan_is_interpn_linear(headless_ui, shape, nan, unit):
    rng = np.random.default_rng(3)
    V = rng.normal(size=shape)
    V[nan] = np.nan
    q = _queries(rng, shape)
    for extrap in EXTRAPS:
        headless_ui.calls.clear()
        got = interpn(V, q, "spline", extrap)
        assert headless_ui.warnings == [spline_nan_message("interpn", unit)]
        _same(got, interpn_linear(V, q, np.nan if extrap is None else extrap))
    Vc = V + 1j * rng.normal(size=shape)                     # complex data: a complex 'linear'
    got = interpn(Vc, q, "spline", -2.0)
    assert np.iscomplexobj(got)
    _same(got, interpn_linear(Vc, q, -2.0))
    _same(got.real, interpn_linear(Vc.real, q, -2.0))


def test_interpn_series_read_frame_by_frame(headless_ui):
    """A series read frame by frame falls back when a frame the spline reads holds a NaN -- to
    interpn_linear of the series, the dense array's numbers, which reads only the frames around
    the query times (the spline stops at the first frame with a NaN). A long series' NaN frame
    far from the query times is not read: the spline, MATLAB's rule to rounding."""
    rng = np.random.default_rng(4)
    V = rng.normal(size=(4, 5, 3, 9))
    V[1, 2, 0, 4] = np.nan
    q = _queries(rng, V.shape)
    got = interpn(LazyLast.of(V), q, "spline", -7.0)
    assert headless_ui.warnings == [spline_nan_message("interpn", "frame")]
    _same(got, interpn_linear(V, q, -7.0))
    _same(got, interpn(V, q, "spline", -7.0))
    _same(interpn(LazyLast.of(V), q, "spline"), interpn_linear(V, q, np.nan))
    # what is read: frames 1-5 by the spline (the 5th holds the NaN), then the three frames
    # around the query times 2.2-3.8
    qt = [rng.uniform(1, n, 50) for n in V.shape[:3]] + [rng.uniform(2.2, 3.8, 50)]
    cnt = _Counting(V)
    _same(interpn(LazyLast.of(cnt), qt, "spline", np.nan), interpn_linear(V, qt, np.nan))
    assert cnt.reads[:5] == [0, 1, 2, 3, 4] and sorted(set(cnt.reads[5:])) == [1, 2, 3]
    assert len(cnt.reads) == 8
    # a named caller and its own channel (a compute stage's job.messages.warn)
    said = []
    headless_ui.calls.clear()
    interpn(LazyLast.of(V), q, "spline", -7.0, warn=said.append, caller="sliceTimeCorrect")
    assert said == [spline_nan_message("sliceTimeCorrect", "frame")]
    assert headless_ui.warnings == []
    # 80 frames, the NaN in frame 76, queries at times 3-8: not read, the spline, no warning
    W = rng.normal(size=(3, 4, 3, 80))
    W[1, 1, 1, 75] = np.nan
    qw = [rng.uniform(1, n, 30) for n in W.shape[:3]] + [rng.uniform(3, 8, 30)]
    cnt = _Counting(W)
    lazy = interpn(LazyLast.of(cnt), qw, "spline", np.nan)
    assert 75 not in cnt.reads and said == [spline_nan_message("sliceTimeCorrect", "frame")]
    assert headless_ui.warnings == []
    np.testing.assert_allclose(lazy, interpn(W, qw, "spline", np.nan, matlab=True), rtol=1e-13,
                               atol=1e-13)
    assert np.abs(lazy - interpn_linear(W, qw, np.nan)).max() > 1e-3     # (a spline, not linear)
    # the array itself holds the NaN, which its spline would read: 'linear'
    _same(interpn(W, qw, "spline", np.nan), interpn_linear(W, qw, np.nan))


def test_prepared_interpolants_fall_back_once(headless_ui):
    """interp3_prepare (getNewSpaceOverlay, mlrImageXform, mlrVol): the warning when the volume is
    prepared, not at every call; Gridded in interpn's order falls back to interpn_linear, in
    interp2's to interp2's 'linear'."""
    rng = np.random.default_rng(5)
    V = _volume(rng)
    q = _queries(rng, V.shape)
    g = interp3_prepare(V, "spline")
    assert isinstance(g, Gridded) and g.fallback and g.kind == "linear" and g.method == "spline"
    assert headless_ui.warnings == [spline_nan_message("interp3", "slice")]
    for extrap in EXTRAPS:
        _same(interp3(g, q[1], q[0], q[2], "spline", extrap),
              interp3(V, q[1], q[0], q[2], "linear", extrap))
    assert len(headless_ui.warnings) == 1
    headless_ui.calls.clear()
    gn = Gridded(V, "spline")
    _same(gn(q, -3.0), interpn_linear(V, q, -3.0))
    _same(gn(q), interpn_linear(V, q, np.nan))
    A = V[:, :, 1]
    _same(Gridded(A, "spline", gi_order=(1, 0))([q[0], q[1]]), interp2(A, q[1], q[0], "linear"))
    assert headless_ui.warnings == [spline_nan_message("interpn", "slice"),
                                    spline_nan_message("interp2", "row")]
    said = []
    Gridded(V, "spline", warn=said.append, caller="mlrImageXform")
    assert said == [spline_nan_message("mlrImageXform", "slice")]
    # (a prepared interpolant keeps its data: changing V afterwards changes nothing)
    W = V.copy()
    g = interp3_prepare(W, "spline")
    before = interp3(g, q[1], q[0], q[2], "spline")
    W[:] = 0
    _same(interp3(g, q[1], q[0], q[2], "spline"), before)


# ----------------------------------------------------------------------------------------------
# warpAffine3, warpAffineInterp3, Apply MotionComp Transforms
# ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("B", [0, 2])
@pytest.mark.parametrize("cplx", [False, True])
def test_warp_affine3_spline_with_nan_is_its_linear(headless_ui, B, cplx):
    rng = np.random.default_rng(6)
    V = _volume(rng, cplx=cplx)
    for A in (np.eye(4), A_ROT):
        for bad in (np.nan, -5.0):
            headless_ui.calls.clear()
            got = warp_affine3(V, A, bad, B, "spline")
            assert headless_ui.warnings == [spline_nan_message("warpAffine3", "slice")]
            _same(got, warp_affine3(V, A, bad, B, "linear"))
            _same(warp_affine3(V, A, bad, B, "spline", (5, 8, 4)),
                  warp_affine3(V, A, bad, B, "linear", (5, 8, 4)))
    said = []
    headless_ui.calls.clear()
    warp_affine3(V, A_ROT, np.nan, B, "spline", warn=said.append)
    assert said == [spline_nan_message("warpAffine3", "slice")] and headless_ui.warnings == []


def test_warp_affine3_falls_back_to_mycinterp3_not_interp3():
    """Why warpAffine3's own 'linear' (myCinterp3.c's 1e-8 edge move) and not interp3's: an
    identity warp puts points exactly on the last column, row and slice, where warpAffine3's
    'linear' -- MATLAB's MEX, bit for bit -- takes 1e-8 of the neighbour and interp3's 'linear'
    the voxel itself. The spline's fallback is the former: what interpMethod 'linear' gives."""
    rng = np.random.default_rng(7)
    V = _volume(rng)
    got = warp_affine3(V, np.eye(4), np.nan, 0, "spline")
    x, y, z = np.meshgrid(np.arange(1.0, 8), np.arange(1.0, 7), np.arange(1.0, 6))
    plain = interp3(V, x, y, z, "linear", np.nan)
    _same(plain, V)
    edge = np.zeros(V.shape, dtype=bool)
    edge[-1], edge[:, -1], edge[:, :, -1] = True, True, True
    ok = ~np.isnan(got) & ~np.isnan(plain)
    assert np.array_equal(got[~edge & ok], plain[~edge & ok])
    assert np.all(got[edge & ok] != plain[edge & ok])
    np.testing.assert_allclose(got[edge & ok], plain[edge & ok], rtol=1e-7, atol=0)
    # the edge point beside the NaN at V[4, 5, 3] takes 1e-8 of it: NaN, as in MATLAB's 'linear'
    assert np.isnan(got[4, 6, 3]) and np.isfinite(plain[4, 6, 3])


def test_warp_affine_interp3_spline_with_nan_is_its_linear(headless_ui):
    rng = np.random.default_rng(8)
    ts = rng.normal(size=(5, 6, 4, 7)) * 10 + 100
    ts[2, 2, 1, 3] = np.nan
    st = np.array([0.1, -0.2, 0.3, 0.0])
    for frame in (1, 4, 7):
        for A in (np.eye(4), A_ROT):
            headless_ui.calls.clear()
            got = warp_affine_interp3(ts, frame, A, st, np.nan, "spline")
            assert headless_ui.warnings == [spline_nan_message("warpAffineInterp3", "frame")]
            _same(got, warp_affine_interp3(ts, frame, A, st, np.nan, "linear"))
    ts32 = ts.astype(np.float32)
    _same(warp_affine_interp3(ts32, 7, A_ROT, -st, 0.0, "spline"),
          warp_affine_interp3(ts32, 7, A_ROT, -st, 0.0, "linear"))
    # read one frame at a time: the spline up to the frame with the NaN (the 4th), then the
    # frames around frame 2's slice times (1.7-2.2)
    cnt = _Counting(ts)
    _same(warp_affine_interp3(cnt, 2, A_ROT, st, np.nan, "spline"),
          warp_affine_interp3(ts, 2, A_ROT, st, np.nan, "linear"))
    assert cnt.reads[:4] == [0, 1, 2, 3] and sorted(set(cnt.reads[4:])) == [0, 1, 2]
    # data without NaN in the frames read: the spline (and no warning)
    headless_ui.calls.clear()
    clean = np.nan_to_num(ts, nan=100.0)
    a = warp_affine_interp3(clean, 4, A_ROT, st, np.nan, "spline")
    _same(a, warp_affine_interp3(clean, 4, A_ROT, st, np.nan, "spline", matlab=True))
    assert headless_ui.warnings == []


def test_apply_motion_comp_frame_reader(headless_ui):
    """Apply MotionComp Transforms' warps: a 'spline' of a target with a NaN gives the adapter's own
    'linear' (registration's arithmetic, bit for bit), its warning to the ``warn`` it is given --
    compute's job.messages.warn, as compute may run off the GUI thread -- not to mlr.warn."""
    rng = np.random.default_rng(9)
    ts = rng.random((9, 8, 7, 6)) * 100
    ts[3, 3, 3, 2] = np.nan
    A = np.array([[0.999, -0.03, 0.01, 0.6], [0.03, 0.999, 0.0, -0.4], [0.0, 0.0, 1.0, 0.3],
                  [0, 0, 0, 1.0]])

    def frames(a, b):
        return ts[..., a - 1:b]
    said = []
    for frame, st in ((3, np.linspace(-0.5, 0.4, 7)), (1, np.linspace(0.1, 0.9, 7)),
                      (6, np.linspace(-0.9, -0.1, 7))):
        said.clear()
        got = AMC.warp_affine_interp3_frames(frames, 6, ts.shape[:3], frame, A, st, np.nan,
                                             "spline", warn=said.append)
        assert said == [spline_nan_message("warpAffineInterp3", "frame")]
        _same(got, AMC.warp_affine_interp3_frames(frames, 6, ts.shape[:3], frame, A, st, np.nan,
                                                  "linear"))
    s = SimpleNamespace(transforms=[A] * 6, slice_times=None, total_frames=6, dims=ts.shape[:3],
                        interp_method="spline")
    said.clear()
    got = AMC._warp_frame(s, frames, 3, said.append)
    assert said == [spline_nan_message("warpAffine3", "slice")]
    s.interp_method = "linear"
    _same(got, AMC._warp_frame(s, frames, 3))
    assert headless_ui.warnings == []


@pytest.mark.parametrize("stc", [0.0, 1.0])
def test_apply_motion_comp_transforms_command(tmp_path, headless_ui, stc):
    """The command (compute in this thread): a 'spline' motion compensation applied to a target
    with a NaN voxel gives the scan a 'linear' one gives, and the warnings compute kept in the
    job are said through mlr.warn when it is done, one per warped frame."""
    from test_applymotioncomp import (T, _motion_params, _params, _scan, _transforms,
                                      add_motion_comp_scans)
    target = _scan(1)
    target[3, 4, 2, :] = np.nan                         # one voxel, every frame (outside a mask)
    v = make_session(str(tmp_path / "s"), [_scan(0), target], junk=0)
    try:
        for k, interp in enumerate(("spline", "linear"), 1):
            mp = _motion_params(sliceTimeCorrection=stc, interpMethod=interp)
            add_motion_comp_scans(v, [1], [_transforms(6)], [mp])
            headless_ui.calls.clear()
            AMC.apply_motion_comp_transform(v, _params(motionCorrectedScanList=[k],
                                                       targetScanList=[2],
                                                       destinationGroupName=interp))
            name = "warpAffineInterp3" if stc else "warpAffine3"
            unit = "frame" if stc else "slice"
            assert headless_ui.warnings == ([spline_nan_message(name, unit)] * T
                                            if interp == "spline" else [])
        spline = load_tseries(v, 1, None, None, None, None, "single",
                              view_get(v, "groupNum", "spline"))
        linear = load_tseries(v, 1, None, None, None, None, "single",
                              view_get(v, "groupNum", "linear"))
        assert np.isnan(linear).any() and np.isfinite(linear).any()
        _same(spline, linear)
    finally:
        close_session()


# ----------------------------------------------------------------------------------------------
# data without NaN; MATLAB's rule; the grid's own error
# ----------------------------------------------------------------------------------------------
def test_data_without_nan_give_the_spline_as_before(headless_ui):
    """Without NaN the default and MATLAB's rule are the same spline, bit for bit, with no warning
    (tests/test_interp_cubic.py and test_interp_reference.py check that spline's numbers)."""
    rng = np.random.default_rng(10)
    V = _volume(rng, nans=())
    q = _queries(rng, V.shape)
    ts = rng.normal(size=(5, 6, 4, 7))
    q4 = _queries(rng, ts.shape)
    st = np.array([0.1, -0.2, 0.3, 0.0])
    pairs = [
        lambda **k: interp3(V, q[1], q[0], q[2], "spline", None, **k),
        lambda **k: interp3(V, q[1], q[0], q[2], "spline", -5.0, **k),
        lambda **k: interp2(V[:, :, 1], q[1], q[0], "spline", None, **k),
        lambda **k: interpn(V, q, "spline", None, **k),
        lambda **k: interp3(interp3_prepare(V, "spline", **k), q[1], q[0], q[2], "spline"),
        lambda **k: interpn(ts, q4, "spline", np.nan, **k),
        lambda **k: interpn(LazyLast.of(ts), q4, "spline", None, **k),
        lambda **k: warp_affine3(V, A_ROT, np.nan, 0, "spline", **k),
        lambda **k: warp_affine3(V, A_ROT, np.nan, 2, "spline", **k),
        lambda **k: warp_affine_interp3(ts, 4, A_ROT, st, np.nan, "spline", **k),
    ]
    for f in pairs:
        _same(f(), f(matlab=True))
    assert headless_ui.warnings == [] and headless_ui.messages == []
    assert np.isfinite(interp3(V, [0.6], [2.0], [2.0], "spline")[0])        # extrapolated
    assert not np.allclose(pairs[0](), interp3(V, q[1], q[0], q[2], "linear"), equal_nan=True)


def test_matlab_true_and_the_flag_give_matlabs_rule(headless_ui, monkeypatch):
    rng = np.random.default_rng(11)
    V = _volume(rng)
    q = _queries(rng, V.shape)
    lin = interp3(V, q[1], q[0], q[2], "linear")
    headless_ui.calls.clear()
    matlab = interp3(V, q[1], q[0], q[2], "spline", matlab=True)
    assert headless_ui.warnings == [] and headless_ui.messages == [MATLAB_LINE]
    assert np.isfinite(matlab[3:]).all()                    # MATLAB's: finite, the NaN node too
    assert not np.allclose(matlab, lin, equal_nan=True)
    monkeypatch.setattr(IN, "MATLAB_SPLINE_NAN", True)
    _same(interp3(V, q[1], q[0], q[2], "spline"), matlab)
    _same(interp3(interp3_prepare(V, "spline"), q[1], q[0], q[2], "spline"), matlab)
    _same(interp3(V, q[1], q[0], q[2], "spline", matlab=False), lin)       # the call says
    assert not interp3_prepare(V, "spline").fallback
    monkeypatch.setattr(IN, "MATLAB_SPLINE_NAN", False)
    # MATLAB's error with fewer than two slices left; the default interpolates them linearly
    W = rng.normal(size=(4, 5, 3))
    W[0, 0, :2] = np.nan
    one = [np.array([2.0]), np.array([3.0]), np.array([2.5])]
    with pytest.raises(ValueError, match="at least two data points"):
        interpn(W, one, "spline", matlab=True)
    _same(interpn(W, one, "spline"), interpn_linear(W, one))
    # the flag also rules the lazy series and the warps
    ts = rng.normal(size=(5, 6, 4, 7))
    ts[2, 2, 1, 3] = np.nan
    q4 = _queries(rng, ts.shape)
    monkeypatch.setattr(IN, "MATLAB_SPLINE_NAN", True)
    _same(interpn(LazyLast.of(ts), q4, "spline", np.nan),
          interpn(LazyLast.of(ts), q4, "spline", np.nan, matlab=True))
    _same(warp_affine3(V, A_ROT, np.nan, 0, "spline"),
          warp_affine3(V, A_ROT, np.nan, 0, "spline", matlab=True))


def test_the_grid_error_stands_and_other_methods_are_untouched(headless_ui):
    """A spline needs two samples in every dimension: with NaN as without, the error (the
    fallback is for the NaN only). 'cubic', 'linear' and 'nearest' never fall back."""
    rng = np.random.default_rng(12)
    V = _volume(rng)
    flat = V[:, :, 1:2]                                        # one slice, holding a NaN
    with pytest.raises(ValueError):
        interp3(flat, [2.0], [2.0], [1.0], "spline")
    with pytest.raises(ValueError):
        warp_affine3(flat, np.eye(4), np.nan, 0, "spline")
    # with a border the grid has 1 + 2B slices: the spline's grid, so the fallback
    _same(warp_affine3(flat, np.eye(4), np.nan, 2, "spline"),
          warp_affine3(flat, np.eye(4), np.nan, 2, "linear"))
    assert not spline_nan_fallback("cubic", V) and not spline_nan_fallback("linear", V)
    assert spline_nan_fallback("spline", V) and spline_nan_fallback("*SPLINE", V)
    assert not spline_nan_fallback("spline", V, matlab=True)
    assert not spline_nan_fallback("spline", flat) and spline_nan_fallback("spline", flat,
                                                                           grid=(10, 11, 5))
    assert not spline_nan_fallback("spline", np.nan_to_num(V))
    headless_ui.calls.clear()
    q = _queries(rng, V.shape)
    for m in ("nearest", "linear", "cubic"):
        interp3(V, q[1], q[0], q[2], m)
        assert not getattr(interp3_prepare(V, m), "fallback", False)
    assert headless_ui.warnings == []


def test_the_warning_is_said_once_a_minute(headless_ui, monkeypatch):
    """The display redraws an overlay at every slider step and motion compensation warps frame by
    frame, each a call: the same warning within IN.SPLINE_NAN_REPEAT_SECONDS is said once; another
    caller's text, or the same after the interval, is said again."""
    monkeypatch.setattr(IN, "SPLINE_NAN_REPEAT_SECONDS", 60.0)
    rng = np.random.default_rng(13)
    V = _volume(rng)
    q = _queries(rng, V.shape)
    for _ in range(5):
        interp3(V, q[1], q[0], q[2], "spline")
    assert len(headless_ui.warnings) == 1
    interp2(V[:, :, 1], q[1], q[0], "spline")                  # interp2's own text
    assert len(headless_ui.warnings) == 2
    monkeypatch.setattr(IN, "SPLINE_NAN_REPEAT_SECONDS", 0.0)
    interp3(V, q[1], q[0], q[2], "spline")
    assert len(headless_ui.warnings) == 3
