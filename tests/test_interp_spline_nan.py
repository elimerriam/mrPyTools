"""A 'spline' of data that hold a NaN is 'linear' by default, with a warning -- the user's decision
of 2026-12-01 (render/interpn.py; docs/differences.md, "'cubic' / 'spline' with NaN in the data") --
and so is a 'spline' of data that hold an Inf or a -Inf (with or without NaN): his decision of
2026-12-02, the same rule and warning machinery, the warning naming what the data hold.
``matlab=True``, or ``render.interpn.MATLAB_SPLINE_NAN = True``, keeps MATLAB R2025b's rule: every
slice across the last griddedInterpolant dimension that holds a NaN is dropped, and an Inf left in
the data makes every value NaN inside (compared with MATLAB in tests/test_interp_reference.py,
transcribed in tests/test_interp_cubic.py).

For interp3, interp2, interpn (an array, and a series read frame by frame), Gridded /
interp3_prepare, warpAffine3 (with and without a border), warpAffineInterp3 and Apply MotionComp
Transforms' frame reader: the default gives exactly -- bit for bit -- what the same function gives
for 'linear', and says so once per call (through ``warn`` when it is given, else ``mlr.warn``);
finite data give the spline they always gave (the default and MATLAB's rule agree there, without a
warning); ``matlab=True`` and the flag give MATLAB's rule.

Since 2026-12-02 (the review of the Inf extension): a time series is decided once, for all its
frames -- a series read frame by frame checks every frame once, and the frame-by-frame loops of
motion compensation, sliceTimeCorrect and Apply MotionComp Transforms decide before their loop,
with one warning, so a scan is never part spline, part linear --; MATLAB's rule on a series is
NaN everywhere inside for an Inf in a frame it keeps, as on an array, inside the kept frames' (or
slices') range; and complex 'linear' keeps the other part of a sample with an Inf in one part."""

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
from mrpytools.render.interpn import (Gridded, LazyLast, interpn, interpn_linear, nonfinite_kind,
                                      spline_nan_fallback, spline_nan_message)

pytestmark = pytest.mark.filterwarnings("ignore:.*interpolated with 'linear' instead of 'spline'")

A_ROT = np.array([[0.995, -0.0998, 0, 0.8], [0.0998, 0.995, 0, -0.5], [0, 0, 1, 0.3],
                  [0, 0, 0, 1.0]])
EXTRAPS = (None, -5.0, np.nan)
#: MATLAB's warning when a spline drops slices holding a NaN, as part F recorded it
MATLAB_LINE = ("Warning: Columns of data containing NaN values have been ignored during "
               "interpolation.")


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
    """A series read frame by frame is decided on all its frames (the rule for a series,
    2026-12-02): when any frame holds a NaN, interpn_linear of the series -- the dense array's
    numbers --, which reads only the frames around the query times. The spline checks each frame
    it reads and stops at the first with a NaN; the frames it did not read are then checked, once
    each, and the LazyLast remembers the answers. A NaN frame of a long series far from the query
    times -- which the spline itself would not read -- makes it 'linear' too."""
    rng = np.random.default_rng(4)
    V = rng.normal(size=(4, 5, 3, 9))
    V[1, 2, 0, 4] = np.nan
    q = _queries(rng, V.shape)
    got = interpn(LazyLast.of(V), q, "spline", -7.0)
    assert headless_ui.warnings == [spline_nan_message("interpn", "frame")]
    _same(got, interpn_linear(V, q, -7.0))
    _same(got, interpn(V, q, "spline", -7.0))
    _same(interpn(LazyLast.of(V), q, "spline"), interpn_linear(V, q, np.nan))
    # what is read: frames 1-5 by the spline (the 5th holds the NaN), frames 6-9 once each (the
    # rest of the series checked), then the three frames around the query times 2.2-3.8
    qt = [rng.uniform(1, n, 50) for n in V.shape[:3]] + [rng.uniform(2.2, 3.8, 50)]
    cnt = _Counting(V)
    lazy = LazyLast.of(cnt)
    _same(interpn(lazy, qt, "spline", np.nan), interpn_linear(V, qt, np.nan))
    assert cnt.reads[:9] == list(range(9)) and sorted(set(cnt.reads[9:])) == [1, 2, 3]
    assert len(cnt.reads) == 12
    # the same LazyLast again: nothing is checked twice, only the linear's frames are read
    del cnt.reads[:]
    _same(interpn(lazy, qt, "spline", np.nan), interpn_linear(V, qt, np.nan))
    assert sorted(cnt.reads) == [1, 2, 3]
    # a named caller and its own channel (a compute stage's job.messages.warn)
    said = []
    headless_ui.calls.clear()
    interpn(LazyLast.of(V), q, "spline", -7.0, warn=said.append, caller="sliceTimeCorrect")
    assert said == [spline_nan_message("sliceTimeCorrect", "frame")]
    assert headless_ui.warnings == []
    # 80 frames, the NaN in frame 76, queries at times 3-8: the spline does not reach it, the
    # check reads it once -- the whole series 'linear', said once
    W = rng.normal(size=(3, 4, 3, 80))
    W[1, 1, 1, 75] = np.nan
    qw = [rng.uniform(1, n, 30) for n in W.shape[:3]] + [rng.uniform(3, 8, 30)]
    cnt = _Counting(W)
    said.clear()
    _same(interpn(LazyLast.of(cnt), qw, "spline", np.nan, warn=said.append),
          interpn_linear(W, qw, np.nan))
    assert cnt.reads.count(75) == 1 and said == [spline_nan_message("interpn", "frame")]
    # a finite value there: the spline -- every frame checked once, the far ones by the check
    W0 = W.copy()
    W0[1, 1, 1, 75] = 0.0
    cnt = _Counting(W0)
    lazy = interpn(LazyLast.of(cnt), qw, "spline", np.nan)
    assert sorted(set(cnt.reads)) == list(range(80)) and cnt.reads.count(75) == 1
    np.testing.assert_allclose(lazy, interpn(W0, qw, "spline", np.nan), rtol=1e-13, atol=1e-13)
    assert np.abs(lazy - interpn_linear(W0, qw, np.nan)).max() > 1e-3     # (a spline, not linear)
    # the array itself holds the NaN: 'linear'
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
    # read one frame at a time: the spline up to the frame with the NaN (the 4th), the other
    # frames once each (the rest of the series checked), then the frames around frame 2's slice
    # times (1.7-2.2)
    cnt = _Counting(ts)
    _same(warp_affine_interp3(cnt, 2, A_ROT, st, np.nan, "spline"),
          warp_affine_interp3(ts, 2, A_ROT, st, np.nan, "linear"))
    assert cnt.reads[:7] == list(range(7)) and sorted(set(cnt.reads[7:])) == [0, 1, 2]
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


@pytest.mark.parametrize("bad", [np.nan, np.inf])
@pytest.mark.parametrize("stc", [0.0, 1.0])
def test_apply_motion_comp_transforms_command(tmp_path, headless_ui, stc, bad):
    """The command (compute in this thread): a 'spline' motion compensation applied to a target
    with a NaN voxel -- or an Inf voxel -- gives the scan a 'linear' one gives, and the warning
    compute kept in the job is said through mlr.warn when it is done: once for the scan (the rule
    for a series, decided before compute's frame loop)."""
    from test_applymotioncomp import (T, _motion_params, _params, _scan, _transforms,
                                      add_motion_comp_scans)
    target = _scan(1)
    target[3, 4, 2, :] = bad                            # one voxel, every frame (outside a mask)
    what = "NaN" if np.isnan(bad) else "Inf"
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
            assert headless_ui.warnings == ([spline_nan_message(name, unit, what)]
                                            if interp == "spline" else [])
        assert T > 1
        spline = load_tseries(v, 1, None, None, None, None, "single",
                              view_get(v, "groupNum", "spline"))
        linear = load_tseries(v, 1, None, None, None, None, "single",
                              view_get(v, "groupNum", "linear"))
        assert not np.isfinite(linear).all() and np.isfinite(linear).any()
        if what == "Inf":
            assert np.isinf(linear).any()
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
    with pytest.raises(ValueError, match="Insufficient finite values"):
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


# ----------------------------------------------------------------------------------------------
# +-Inf in the data: 'linear' as for NaN (the user's decision of 2026-12-02)
# ----------------------------------------------------------------------------------------------
#: the non-finite values of each case, put at the sites _SITES[k] (cut to the array's dimensions:
#: in a 3-D volume slices z = 1 and 3, in a matrix rows 2 and 4), and what the warning names
INF_CASES = {"Inf": ((0, np.inf),), "-Inf": ((1, -np.inf),), "+-Inf": ((0, np.inf), (1, -np.inf)),
             "NaN and Inf": ((0, np.inf), (1, np.nan))}
WHAT = {"Inf": "Inf", "-Inf": "Inf", "+-Inf": "Inf", "NaN and Inf": "NaN and Inf"}
_SITES = ((2, 3, 1, 4), (4, 5, 3, 2))


def _poisoned(rng, case, shape=(6, 7, 5), cplx=False):
    """A random array with the non-finite values of ``case`` (INF_CASES)."""
    V = _volume(rng, shape, nans=(), cplx=cplx)
    for k, val in INF_CASES[case]:
        V[tuple(i % n for i, n in zip(_SITES[k], shape))] = val
    return V


def test_nonfinite_kind_and_the_texts():
    """What the warning names (render/interpn.py nonfinite_kind) and its three texts -- the NaN
    text as before, the Inf text in the user's words of 2026-12-02, one text for both."""
    assert nonfinite_kind(np.ones(3)) == "" and nonfinite_kind(np.arange(3)) == ""
    assert nonfinite_kind(np.zeros(0)) == ""
    assert nonfinite_kind([1.0, np.nan]) == "NaN"
    assert nonfinite_kind([1.0, np.inf]) == "Inf" == nonfinite_kind(np.float32([-np.inf]))
    assert nonfinite_kind([np.inf, -np.inf]) == "Inf"
    assert nonfinite_kind([np.nan, -np.inf]) == "NaN and Inf"
    assert nonfinite_kind(np.array([complex(1.0, np.inf)])) == "Inf"         # either part counts
    assert nonfinite_kind(np.array([complex(np.nan, 1.0), complex(1.0, -np.inf)])) == "NaN and Inf"
    assert spline_nan_message("interp3", "slice") == spline_nan_message("interp3", "slice", "NaN")
    assert spline_nan_message("interp3", "slice", "Inf") == (
        "(interp3) Data with Inf interpolated with 'linear' instead of 'spline' (MATLAB's spline "
        "would be NaN everywhere; matlab=True reproduces it)")
    assert spline_nan_message("interp3", "slice", "NaN and Inf") == (
        "(interp3) Data with NaN and Inf interpolated with 'linear' instead of 'spline' (MATLAB's "
        "spline would drop every slice holding a NaN and be NaN everywhere if a slice it keeps "
        "holds an Inf; matlab=True reproduces it)")
    assert "every frame holding a NaN" in spline_nan_message("interpn", "frame", "NaN and Inf")
    with pytest.raises(ValueError):
        spline_nan_message("interp3", "slice", "inf")


@pytest.mark.parametrize("cplx", [False, True])
@pytest.mark.parametrize("case", list(INF_CASES))
def test_interp3_spline_with_inf_is_its_linear(headless_ui, case, cplx):
    rng = np.random.default_rng(21)
    V = _poisoned(rng, case, cplx=cplx)
    q = _queries(rng, V.shape)
    for extrap in EXTRAPS:
        headless_ui.calls.clear()
        got = interp3(V, q[1], q[0], q[2], "spline", extrap)
        assert headless_ui.warnings == [spline_nan_message("interp3", "slice", WHAT[case])]
        _same(got, interp3(V, q[1], q[0], q[2], "linear", extrap))
    # linear in every respect: the Inf's own node is the Inf, sign kept -- complex data too, its
    # other part kept (numpy's complex product made it NaN until 2026-12-02); the node beside it
    # keeps its value (the Inf has weight 0 there); NaN outside without an extrap
    site, at = ((4, 5, 3), ([6.0], [5.0], [4.0])) if case == "-Inf" else ((2, 3, 1),
                                                                           ([4.0], [3.0], [2.0]))
    node = interp3(V, *at, "spline")[0]
    assert np.isinf(V[site].real) and node == V[site] and np.signbit(node.real) == (case == "-Inf")
    assert interp3(V, [5.0], [3.0], [2.0], "spline")[0] == V[2, 4, 1]
    assert np.isnan(interp3(V, [0.6], [2.0], [2.0], "spline")[0])


@pytest.mark.parametrize("case", list(INF_CASES))
def test_interp2_spline_with_inf_is_its_linear(headless_ui, case):
    rng = np.random.default_rng(22)
    A = _poisoned(rng, case, shape=(6, 7))
    q = _queries(rng, A.shape)
    for extrap in EXTRAPS:
        headless_ui.calls.clear()
        got = interp2(A, q[1], q[0], "spline", extrap)
        assert headless_ui.warnings == [spline_nan_message("interp2", "row", WHAT[case])]
        _same(got, interp2(A, q[1], q[0], "linear", extrap))


@pytest.mark.parametrize("case", ["Inf", "+-Inf", "NaN and Inf"])
@pytest.mark.parametrize("shape,unit", [((6, 7, 5), "slice"), ((5, 6, 4, 7), "frame"),
                                        ((6, 7), "column"), ((9,), "sample")])
def test_interpn_spline_with_inf_is_interpn_linear(headless_ui, shape, unit, case):
    rng = np.random.default_rng(23)
    V = _poisoned(rng, case, shape)
    q = _queries(rng, shape)
    for extrap in EXTRAPS:
        headless_ui.calls.clear()
        got = interpn(V, q, "spline", extrap)
        assert headless_ui.warnings == [spline_nan_message("interpn", unit, WHAT[case])]
        _same(got, interpn_linear(V, q, np.nan if extrap is None else extrap))
    Vc = V + 1j * rng.normal(size=shape)                     # complex data: a complex 'linear'
    with np.errstate(invalid="ignore"):                      # (its complex products: inf * 0j)
        got = interpn(Vc, q, "spline", -2.0)
        assert np.iscomplexobj(got)
        _same(got, interpn_linear(Vc, q, -2.0))


def test_interpn_series_with_inf_read_frame_by_frame(headless_ui):
    """A series read frame by frame whose frames hold an Inf is 'linear', as for a NaN: decided on
    all its frames (the spline stopping at the first such frame it reads, the others checked once
    each), the warning naming what the frames hold -- all of them, wherever they are, not only the
    first one read -- and an Inf frame far beyond the spline's reach makes it 'linear' too."""
    rng = np.random.default_rng(24)
    V = rng.normal(size=(4, 5, 3, 9))
    V[1, 2, 0, 4] = np.inf
    q = _queries(rng, V.shape)
    got = interpn(LazyLast.of(V), q, "spline", -7.0)
    assert headless_ui.warnings == [spline_nan_message("interpn", "frame", "Inf")]
    _same(got, interpn_linear(V, q, -7.0))
    _same(got, interpn(V, q, "spline", -7.0))
    _same(interpn(LazyLast.of(V), q, "spline"), interpn_linear(V, q, np.nan))
    # what is read: frames 1-5 by the spline (the 5th holds the Inf), frames 6-9 once each, then
    # the three frames around the query times 2.2-3.8
    qt = [rng.uniform(1, n, 50) for n in V.shape[:3]] + [rng.uniform(2.2, 3.8, 50)]
    cnt = _Counting(V)
    _same(interpn(LazyLast.of(cnt), qt, "spline", np.nan), interpn_linear(V, qt, np.nan))
    assert cnt.reads[:9] == list(range(9)) and sorted(set(cnt.reads[9:])) == [1, 2, 3]
    assert len(cnt.reads) == 12
    # the text names what the series' frames hold: a NaN in frame 3 and the Inf in frame 5, a
    # -Inf in frame 3 and a NaN in frame 5, a NaN and an Inf in frame 3 alone, a NaN in frame 3 and
    # an Inf in frame 9 (beyond the frame the spline stops at: found by the check)
    for sites, what in ((((2, np.nan), (4, np.inf)), "NaN and Inf"),
                        (((2, -np.inf), (4, np.nan)), "NaN and Inf"),
                        (((2, np.nan), (2, np.inf)), "NaN and Inf"),
                        (((2, np.nan), (8, np.inf)), "NaN and Inf"),
                        (((2, -np.inf), (8, -np.inf)), "Inf")):
        W = V.copy()
        W[1, 2, 0, 4] = 0.0
        for k, (frame, val) in enumerate(sites):
            W[(2, 3)[k], (2, 4)[k], (2, 1)[k], frame] = val
        said = []
        _same(interpn(LazyLast.of(W), q, "spline", -7.0, warn=said.append),
              interpn_linear(W, q, -7.0))
        assert said == [spline_nan_message("interpn", "frame", what)], (sites, said)
    # 80 frames, an Inf in frame 76, queries at times 3-8: beyond the spline's reach, read by the
    # check -- 'linear', where the spline (which does not depend on that frame) would have stayed
    Wl = rng.normal(size=(3, 4, 3, 80))
    Wl[1, 1, 1, 75] = np.inf
    qw = [rng.uniform(1, n, 30) for n in Wl.shape[:3]] + [rng.uniform(3, 8, 30)]
    cnt = _Counting(Wl)
    headless_ui.calls.clear()
    lazy = interpn(LazyLast.of(cnt), qw, "spline", np.nan)
    assert cnt.reads.count(75) == 1
    assert headless_ui.warnings == [spline_nan_message("interpn", "frame", "Inf")]
    _same(lazy, interpn_linear(Wl, qw, np.nan))
    _same(interpn(Wl, qw, "spline", np.nan), interpn_linear(Wl, qw, np.nan))   # the array too


def test_prepared_interpolants_with_inf_fall_back_once(headless_ui):
    """interp3_prepare / Gridded: the warning, naming what the data hold, when the volume is
    prepared, not at every call."""
    rng = np.random.default_rng(25)
    V = _poisoned(rng, "+-Inf")
    q = _queries(rng, V.shape)
    g = interp3_prepare(V, "spline")
    assert isinstance(g, Gridded) and g.fallback and g.kind == "linear" and g.method == "spline"
    assert g.fallback_kind == "Inf" and not g.inf_poisoned
    assert headless_ui.warnings == [spline_nan_message("interp3", "slice", "Inf")]
    for extrap in EXTRAPS:
        _same(interp3(g, q[1], q[0], q[2], "spline", extrap),
              interp3(V, q[1], q[0], q[2], "linear", extrap))
    assert len(headless_ui.warnings) == 1
    headless_ui.calls.clear()
    Vb = _poisoned(rng, "NaN and Inf")
    gn = Gridded(Vb, "spline")
    assert gn.fallback_kind == "NaN and Inf"
    _same(gn(q, -3.0), interpn_linear(Vb, q, -3.0))
    _same(gn(q), interpn_linear(Vb, q, np.nan))
    A = V[:, :, 1]                                             # the Inf's slice (not the -Inf's)
    _same(Gridded(A, "spline", gi_order=(1, 0))([q[0], q[1]]), interp2(A, q[1], q[0], "linear"))
    assert headless_ui.warnings == [spline_nan_message("interpn", "slice", "NaN and Inf"),
                                    spline_nan_message("interp2", "row", "Inf")]
    said = []
    Gridded(V, "spline", warn=said.append, caller="mlrImageXform")
    assert said == [spline_nan_message("mlrImageXform", "slice", "Inf")]
    g = Gridded(np.nan_to_num(V, posinf=1.0, neginf=-1.0), "spline")
    assert not g.fallback and g.fallback_kind == "" and g.kind == "spline"


@pytest.mark.parametrize("cplx", [False, True])
@pytest.mark.parametrize("case", ["Inf", "-Inf", "NaN and Inf"])
@pytest.mark.parametrize("B", [0, 2])
def test_warp_affine3_spline_with_inf_is_its_linear(headless_ui, B, case, cplx):
    rng = np.random.default_rng(26)
    V = _poisoned(rng, case, cplx=cplx)
    for A in (np.eye(4), A_ROT):
        for bad in (np.nan, -5.0):
            headless_ui.calls.clear()
            got = warp_affine3(V, A, bad, B, "spline")
            assert headless_ui.warnings == [spline_nan_message("warpAffine3", "slice",
                                                               WHAT[case])]
            _same(got, warp_affine3(V, A, bad, B, "linear"))
    said = []
    headless_ui.calls.clear()
    got = warp_affine3(V, A_ROT, np.nan, B, "spline", (5, 8, 4), warn=said.append)
    assert said == [spline_nan_message("warpAffine3", "slice", WHAT[case])]
    assert headless_ui.warnings == []
    _same(got, warp_affine3(V, A_ROT, np.nan, B, "linear", (5, 8, 4)))


def test_warp_affine_interp3_spline_with_inf_is_its_linear(headless_ui):
    rng = np.random.default_rng(27)
    ts = rng.normal(size=(5, 6, 4, 7)) * 10 + 100
    ts[2, 2, 1, 3] = np.inf
    ts[1, 4, 2, 5] = -np.inf
    st = np.array([0.1, -0.2, 0.3, 0.0])
    for frame in (1, 4, 7):
        for A in (np.eye(4), A_ROT):
            headless_ui.calls.clear()
            got = warp_affine_interp3(ts, frame, A, st, np.nan, "spline")
            assert headless_ui.warnings == [spline_nan_message("warpAffineInterp3", "frame",
                                                               "Inf")]
            _same(got, warp_affine_interp3(ts, frame, A, st, np.nan, "linear"))
    ts32 = ts.astype(np.float32)
    _same(warp_affine_interp3(ts32, 7, A_ROT, -st, 0.0, "spline"),
          warp_affine_interp3(ts32, 7, A_ROT, -st, 0.0, "linear"))
    # read one frame at a time: the spline up to the frame with the Inf (the 4th), the other
    # frames once each, then the frames around frame 2's slice times (1.7-2.2)
    cnt = _Counting(ts)
    _same(warp_affine_interp3(cnt, 2, A_ROT, st, np.nan, "spline"),
          warp_affine_interp3(ts, 2, A_ROT, st, np.nan, "linear"))
    assert cnt.reads[:7] == list(range(7)) and sorted(set(cnt.reads[7:])) == [0, 1, 2]
    # a NaN in another frame too: the text for both (what the series holds, wherever it is)
    ts[0, 0, 0, 1] = np.nan
    said = []
    warp_affine_interp3(ts, 4, A_ROT, st, np.nan, "spline", warn=said.append)
    ts[4, 5, 3, 1] = np.inf
    warp_affine_interp3(ts, 4, A_ROT, st, np.nan, "spline", warn=said.append)
    assert said == [spline_nan_message("warpAffineInterp3", "frame", "NaN and Inf")] * 2


def test_apply_motion_comp_frame_reader_with_inf(headless_ui):
    """Apply MotionComp Transforms' warps of a target with an Inf and a -Inf: the adapter's own
    'linear', the warning to the ``warn`` given (compute's job.messages.warn); a frame without
    either gives the spline, without a warning."""
    rng = np.random.default_rng(28)
    ts = rng.random((9, 8, 7, 6)) * 100
    ts[3, 3, 3, 2] = np.inf
    ts[5, 2, 4, 4] = -np.inf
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
        assert said == [spline_nan_message("warpAffineInterp3", "frame", "Inf")]
        _same(got, AMC.warp_affine_interp3_frames(frames, 6, ts.shape[:3], frame, A, st, np.nan,
                                                  "linear"))
    s = SimpleNamespace(transforms=[A] * 6, slice_times=None, total_frames=6, dims=ts.shape[:3],
                        interp_method="spline")
    said.clear()
    got = AMC._warp_frame(s, frames, 3, said.append)
    assert said == [spline_nan_message("warpAffine3", "slice", "Inf")]
    assert np.isinf(got).any()
    s.interp_method = "linear"
    _same(got, AMC._warp_frame(s, frames, 3))
    s.interp_method = "spline"
    said.clear()
    _same(AMC._warp_frame(s, frames, 1, said.append),
          warp_affine3(ts[..., 0], A, np.nan, 0, "spline", matlab=True))
    assert said == [] and headless_ui.warnings == []


def test_the_inf_warnings_are_said_once_a_minute(headless_ui, monkeypatch):
    """Each text has its minute: the Inf text (one for +Inf and -Inf), the NaN text, the text for
    both, each caller's; after the interval a text is said again."""
    monkeypatch.setattr(IN, "SPLINE_NAN_REPEAT_SECONDS", 60.0)
    rng = np.random.default_rng(29)
    q = _queries(rng, (6, 7, 5))
    v_inf, v_neg, v_both = (_poisoned(rng, c) for c in ("Inf", "-Inf", "NaN and Inf"))
    v_nan = _volume(rng)
    for _ in range(3):
        interp3(v_inf, q[1], q[0], q[2], "spline")
        interp3(v_neg, q[1], q[0], q[2], "spline")
    assert headless_ui.warnings == [spline_nan_message("interp3", "slice", "Inf")]
    for V in (v_nan, v_both, v_both, v_nan, v_inf):
        interp3(V, q[1], q[0], q[2], "spline")
    assert headless_ui.warnings[1:] == [spline_nan_message("interp3", "slice", "NaN"),
                                        spline_nan_message("interp3", "slice", "NaN and Inf")]
    interp2(v_inf[:, :, 1], q[1], q[0], "spline")              # interp2's own text
    warp_affine3(v_inf, A_ROT, np.nan, 0, "spline")            # warpAffine3's
    warp_affine3(v_neg, A_ROT, np.nan, 2, "spline")
    assert headless_ui.warnings[3:] == [spline_nan_message("interp2", "row", "Inf"),
                                        spline_nan_message("warpAffine3", "slice", "Inf")]
    monkeypatch.setattr(IN, "SPLINE_NAN_REPEAT_SECONDS", 0.0)
    interp3(v_inf, q[1], q[0], q[2], "spline")
    assert len(headless_ui.warnings) == 6


def test_finite_data_never_fall_back(headless_ui):
    """The rule is about the data's values: huge finite values, and integer arrays, give the
    spline -- MATLAB's rule's numbers, bit for bit -- without a warning."""
    rng = np.random.default_rng(30)
    V = _volume(rng, nans=()) * 1e300
    q = _queries(rng, V.shape)
    _same(interp3(V, q[1], q[0], q[2], "spline"), interp3(V, q[1], q[0], q[2], "spline",
                                                          matlab=True))
    _same(warp_affine3(V, A_ROT, -5.0, 0, "spline"),
          warp_affine3(V, A_ROT, -5.0, 0, "spline", matlab=True))
    ints = np.arange(6 * 7 * 5).reshape(6, 7, 5) % 11
    assert not spline_nan_fallback("spline", ints) and not Gridded(ints, "spline").fallback
    _same(interp3(ints, q[1], q[0], q[2], "spline"),
          interp3(ints.astype(float), q[1], q[0], q[2], "spline"))
    assert headless_ui.warnings == [] and headless_ui.messages == []


def test_matlab_true_gives_matlabs_nan_for_data_with_inf(headless_ui, monkeypatch):
    """MATLAB's rule (interp_check.m part F2e): one Inf or -Inf makes every value of the spline NaN
    inside -- the extrap value outside when one is given, NaN everywhere without --; with NaN too
    the slices holding a NaN are dropped first, so an Inf in such a slice leaves MATLAB's finite
    spline. No fallback warning (for Inf alone not MATLAB's NaN line either). Every function that
    takes an array; the flag does the same."""
    rng = np.random.default_rng(31)
    q = _queries(rng, (6, 7, 5))
    outside = np.zeros(q[0].size, dtype=bool)
    for c, n in zip(q, (6, 7, 5)):
        with np.errstate(invalid="ignore"):
            outside |= (c < 1) | (c > n)
    for case in INF_CASES:
        V = _poisoned(rng, case)
        headless_ui.calls.clear()
        assert np.isnan(interp3(V, q[1], q[0], q[2], "spline", matlab=True)).all()
        got = interp3(V, q[1], q[0], q[2], "spline", -5.0, matlab=True)
        assert np.isnan(got[~outside]).all() and (got[outside] == -5.0).all()
        assert np.isnan(interpn(V, q, "spline", matlab=True)).all()
        g = interp3_prepare(V, "spline", matlab=True)
        assert g.inf_poisoned and not g.fallback and g.fallback_kind == ""
        assert np.isnan(interp3(g, q[1], q[0], q[2], "spline")).all()
        k = 3 if case == "-Inf" else 1                          # the slice holding the Inf
        assert np.isnan(interp2(V[:, :, k], q[1], q[0], "spline", matlab=True)).all()
        for B in (0, 2):
            w = warp_affine3(V, A_ROT, -5.0, B, "spline", matlab=True)
            out = warp_affine3(np.ones(V.shape), A_ROT, -5.0, B, "linear") == -5.0
            assert (~out).any() and out.any() == (B == 0)     # (a border of 2 takes every point)
            assert np.isnan(w[~out]).all() and (w[out] == -5.0).all()
        assert headless_ui.warnings == []
        assert headless_ui.messages == ([MATLAB_LINE] * 6 if case == "NaN and Inf" else [])
    V4 = _poisoned(rng, "-Inf", (5, 6, 4, 7))
    assert np.isnan(interpn(V4, _queries(rng, V4.shape), "spline", np.nan, matlab=True)).all()
    # a NaN and an Inf in one slice: MATLAB drops it and no Inf is left -- its finite spline, the
    # same as with a NaN in place of the Inf
    V = _volume(rng, nans=())
    V[2, 3, 1], V[4, 5, 1] = np.nan, np.inf
    W = V.copy()
    W[4, 5, 1] = np.nan
    got = interp3(V, q[1], q[0], q[2], "spline", matlab=True)
    _same(got, interp3(W, q[1], q[0], q[2], "spline", matlab=True))
    assert np.isfinite(got[3:]).all()
    # the flag
    monkeypatch.setattr(IN, "MATLAB_SPLINE_NAN", True)
    V = _poisoned(rng, "Inf")
    headless_ui.calls.clear()
    assert np.isnan(interp3(V, q[1], q[0], q[2], "spline")).all()
    assert np.isnan(warp_affine3(V, np.eye(4), -5.0, 0, "spline")).all()
    assert not interp3_prepare(V, "spline").fallback
    assert headless_ui.warnings == [] and headless_ui.messages == []


def test_matlab_true_on_a_series_read_frame_by_frame_is_matlabs_nan_for_inf(headless_ui):
    """MATLAB's rule on a series read frame by frame (fixed 2026-12-02; before, a series was not
    checked for Inf under MATLAB's rule and its spline was evaluated through the Inf): an Inf in
    any frame it keeps makes every value inside NaN -- the extrap value outside --, as for an
    array; each frame is checked once, the frames beyond the spline's reach too, so the default's
    warning ("matlab=True reproduces it") holds for a series. warpAffineInterp3 with an Inf voxel
    in frame 60 of 120: every voxel inside NaN at every frame (the review measured 44 of 60 voxels
    finite, 13 NaN, 3 Inf before)."""
    rng = np.random.default_rng(32)
    V = rng.normal(size=(4, 5, 3, 9))
    V[1, 2, 0, 4] = np.inf
    q = [rng.uniform(1, n, 40) for n in V.shape]
    for d, (lo, hi) in enumerate(zip((1.0, 1.0, 1.0, 1.0), V.shape)):   # two nodes, far apart
        q[d][:2] = lo, float(hi)
    q[0][2], q[3][3], q[1][4] = 0.5, 9.5, np.nan                         # outside, outside, NaN
    for extrap in (None, -77.0):
        headless_ui.calls.clear()
        lazy = interpn(LazyLast.of(V), q, "spline", extrap, matlab=True)
        assert headless_ui.warnings == [] and headless_ui.messages == []
        _same(lazy, interpn(V, q, "spline", extrap, matlab=True))         # the array: MATLAB's
        if extrap is None:
            assert np.isnan(lazy).all()
        else:
            assert lazy[2] == lazy[3] == -77.0 and np.isnan(np.delete(lazy, [2, 3])).all()
    # 80 frames, an Inf in frame 76, queries at times 3-8 (beyond the spline's reach): MATLAB's
    # NaN everywhere, the frame read once by the check; a NaN in frame 76 instead: dropped, the
    # spline through the others -- the dense array's MATLAB rule
    W = rng.normal(size=(3, 4, 3, 80))
    W[1, 1, 1, 75] = np.inf
    qw = [rng.uniform(1, n, 30) for n in W.shape[:3]] + [rng.uniform(3, 8, 30)]
    cnt = _Counting(W)
    assert np.isnan(interpn(LazyLast.of(cnt), qw, "spline", -5.0, matlab=True)).all()
    assert cnt.reads.count(75) == 1
    W[1, 1, 1, 75] = np.nan
    headless_ui.calls.clear()
    lazy = interpn(LazyLast.of(W), qw, "spline", -5.0, matlab=True)
    assert headless_ui.messages == [MATLAB_LINE]
    np.testing.assert_allclose(lazy, interpn(W, qw, "spline", -5.0, matlab=True), rtol=1e-13,
                               atol=1e-13)
    # warpAffineInterp3 (the review's case): 120 frames, an Inf voxel in frame 60
    ts = rng.normal(size=(5, 4, 3, 120)) * 10 + 100
    ts[2, 2, 1, 59] = np.inf
    A = np.array([[0.995, -0.0998, 0, 0.3], [0.0998, 0.995, 0, -0.2], [0, 0, 1, 0.1],
                  [0, 0, 0, 1.0]])
    st = np.array([0.1, -0.2, 0.3])
    series = LazyLast.of(ts)
    for frame in (1, 10, 59, 60, 61, 120):
        w = warp_affine_interp3(series, frame, A, st, -5.0, "spline", matlab=True)
        inside = w != -5.0
        assert inside.sum() > 20 and np.isnan(w[inside]).all(), frame
        _same(w, warp_affine_interp3(ts, frame, A, st, -5.0, "spline", matlab=True))


def test_the_grid_error_stands_with_inf_too(headless_ui):
    """A spline needs two samples in every dimension: with an Inf as without, the error. 'cubic',
    'linear' and 'nearest' of data with Inf never fall back."""
    rng = np.random.default_rng(33)
    V = _poisoned(rng, "Inf")
    flat = V[:, :, 1:2]                                        # one slice, holding the Inf
    with pytest.raises(ValueError):
        interp3(flat, [2.0], [2.0], [1.0], "spline")
    with pytest.raises(ValueError):
        warp_affine3(flat, np.eye(4), np.nan, 0, "spline")
    _same(warp_affine3(flat, np.eye(4), np.nan, 2, "spline"),
          warp_affine3(flat, np.eye(4), np.nan, 2, "linear"))
    assert spline_nan_fallback("spline", V) and not spline_nan_fallback("spline", V, matlab=True)
    assert not spline_nan_fallback("cubic", V) and not spline_nan_fallback("linear", V)
    assert not spline_nan_fallback("spline", flat)
    assert spline_nan_fallback("spline", flat, grid=(10, 11, 5))
    headless_ui.calls.clear()
    q = _queries(rng, V.shape)
    with np.errstate(invalid="ignore"):
        for m in ("nearest", "linear", "cubic"):
            interp3(V, q[1], q[0], q[2], m)
            assert not getattr(interp3_prepare(V, m), "fallback", False)
    assert headless_ui.warnings == []


# ----------------------------------------------------------------------------------------------
# 2026-12-02, the review's findings: Inf - Inf in a cell, MATLAB's rule after dropped first / last
# slices, a series decided once (no mixed scan), complex data with an Inf in one part
# ----------------------------------------------------------------------------------------------
def test_a_cell_with_inf_and_minus_inf(headless_ui):
    """+Inf and -Inf side by side: the default's 'linear' is +Inf and -Inf at their nodes, NaN
    where both have a weight (Inf - Inf), the Inf alone where only it has one; complex data the
    same in the part that holds them, the other part kept. MATLAB's rule: NaN everywhere inside,
    the extrap value outside."""
    rng = np.random.default_rng(41)
    V = rng.normal(size=(5, 6, 5)) * 3 + 10
    V[2, 2, 2], V[2, 3, 2] = np.inf, -np.inf                   # x = 3 and 4, y = 3, z = 3
    x = np.array([3.0, 4.0, 3.5, 3.25, 2.5, 4.5, 1.0, 0.5])
    y = np.array([3.0, 3.0, 3.0, 3.5, 3.0, 3.0, 1.0, 3.0])
    z = np.array([3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 1.0, 3.0])
    for extrap in (None, -77.0):
        headless_ui.calls.clear()
        got = interp3(V, x, y, z, "spline", extrap)
        assert headless_ui.warnings == [spline_nan_message("interp3", "slice", "Inf")]
        _same(got, interp3(V, x, y, z, "linear", extrap))
        assert got[0] == np.inf and got[1] == -np.inf and np.isnan(got[2]) and np.isnan(got[3])
        assert got[4] == np.inf and got[5] == -np.inf and got[6] == V[0, 0, 0]
        assert np.isnan(got[7]) if extrap is None else got[7] == extrap
        mat = interp3(V, x, y, z, "spline", extrap, matlab=True)
        assert np.isnan(mat[:7]).all() and (np.isnan(mat[7]) if extrap is None
                                            else mat[7] == extrap)
    # interpn (4-D, a frame holding both) and complex data: the other part kept
    V4 = np.repeat(V[..., None], 4, axis=3) + np.arange(4.0)
    q4 = [y, x, z, np.full(x.shape, 2.5)]
    _same(interpn(V4, q4, "spline", -1.0), interpn_linear(V4, q4, -1.0))
    _same(interpn(LazyLast.of(V4), q4, "spline", -1.0), interpn_linear(V4, q4, -1.0))
    Vc = V + 1j * (rng.normal(size=V.shape) + 5)
    gc = interp3(Vc, x, y, z, "spline")
    _same(gc, interp3(Vc, x, y, z, "linear"))
    assert np.isfinite(gc.imag[:7]).all()
    assert gc[0].real == np.inf and gc[1].real == -np.inf and np.isnan(gc[2].real)
    assert gc[0].imag == Vc[2, 2, 2].imag and gc[1].imag == Vc[2, 3, 2].imag


def test_matlab_true_nan_in_the_first_or_last_slice_with_an_inf(headless_ui):
    """MATLAB's rule with a NaN in the first or last slice and an Inf in a slice it keeps: the
    kept slices' range (part F2c) is the inside, NaN there (the Inf, F2e), the extrap value beyond
    it -- z = 4.5 and 4.75 with a NaN in slice 5 of 5 (the review's B1: the port gave NaN there);
    without an extrap NaN everywhere. A NaN and an Inf in the same (dropped) slice: no Inf left,
    MATLAB's finite spline. The same for a series read frame by frame (its first or last frame)."""
    rng = np.random.default_rng(42)
    base = rng.normal(size=(4, 5, 5)) * 10
    x, y = np.full(8, 2.0), np.full(8, 2.0)
    z = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 4.5, 4.75])
    cases = [((1, 1, 4), (2, 3, 1), z > 4.0),                 # NaN in slice 5, Inf in slice 2
             ((1, 1, 0), (2, 3, 2), z < 2.0)]                 # NaN in slice 1, Inf in slice 3
    for nan_at, inf_at, beyond in cases:
        V = base.copy()
        V[nan_at], V[inf_at] = np.nan, np.inf
        headless_ui.calls.clear()
        got = interp3(V, x, y, z, "spline", -77.0, matlab=True)
        assert (got[beyond] == -77.0).all() and np.isnan(got[~beyond]).all(), got
        assert np.isnan(interp3(V, x, y, z, "spline", matlab=True)).all()
        g = interp3_prepare(V, "spline", matlab=True)
        assert g.inf_poisoned and g.axes[2].sites is not None
        _same(interp3(g, x, y, z, "spline", -77.0), got)
        assert headless_ui.messages == [MATLAB_LINE] * 3 and headless_ui.warnings == []
        # the default: interp3's 'linear', said once
        headless_ui.calls.clear()
        _same(interp3(V, x, y, z, "spline", -77.0), interp3(V, x, y, z, "linear", -77.0))
        assert headless_ui.warnings == [spline_nan_message("interp3", "slice", "NaN and Inf")]
        # the Inf in the NaN's slice instead: dropped with it -- the finite spline of the others
        W = base.copy()
        W[nan_at] = np.nan
        W[inf_at[:2] + (nan_at[2],)] = np.inf
        Wn = W.copy()
        Wn[np.isinf(Wn)] = np.nan
        fin = interp3(W, x, y, z, "spline", -77.0, matlab=True)
        _same(fin, interp3(Wn, x, y, z, "spline", -77.0, matlab=True))
        assert np.isfinite(fin[~beyond]).all() and (fin[beyond] == -77.0).all()
    # a series read frame by frame: a NaN in its last frame, an Inf in frame 2
    S = rng.normal(size=(3, 4, 3, 9))
    S[0, 0, 0, 8], S[1, 2, 1, 1] = np.nan, np.inf
    qs = [np.full(4, 2.0), np.full(4, 2.0), np.full(4, 2.0), np.array([3.0, 8.0, 8.5, 9.0])]
    for V in (S, LazyLast.of(S)):
        got = interpn(V, qs, "spline", -77.0, matlab=True)
        assert np.isnan(got[:2]).all() and (got[2:] == -77.0).all(), got
        assert np.isnan(interpn(V, qs, "spline", None, matlab=True)).all()


def _gradient_ts(shape, n, seed):
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    return (100 + 10 * np.sin(t / 7)[None, None, None, :] + rng.normal(size=shape + (n,)))


def test_a_series_is_decided_once(headless_ui, monkeypatch):
    """The rule for a series (2026-12-02; the review's C1: an Inf voxel in frame 60 of 120 made
    frames 29-91 'linear' and the others spline): a 'spline' of a series whose frames hold a NaN
    or an Inf anywhere is 'linear' at every frame -- warp_series_method decides it once before a
    frame loop (one warning), warp_affine_interp3 alone decides it at every call (the same answer).
    A finite series: the spline, nothing said; other methods, or MATLAB's rule: unchanged, nothing
    read to decide."""
    from mrpytools.analysis.registration import warp_series_method
    st = np.array([0.1, -0.2, 0.3])
    for bad in (np.inf, np.nan):
        ts = _gradient_ts((5, 4, 3), 100, 43)
        ts[2, 1, 1, 49] = bad
        what = "Inf" if np.isinf(bad) else "NaN"
        series = LazyLast.of(ts)
        headless_ui.calls.clear()
        assert warp_series_method(series, "spline", in_time=True) == "linear"
        assert headless_ui.warnings == [spline_nan_message("warpAffineInterp3", "frame", what)]
        assert warp_series_method(series, "spline") == "linear"          # each frame's volume
        assert headless_ui.warnings[-1] == spline_nan_message("warpAffine3", "slice", what)
        for frame in (1, 5, 30, 50, 71, 100):                            # far frames too
            lin = warp_affine_interp3(series, frame, A_ROT, st, np.nan, "linear")
            _same(warp_affine_interp3(series, frame, A_ROT, st, np.nan, "spline"), lin)
            _same(warp_affine_interp3(ts, frame, A_ROT, st, np.nan, "spline"), lin)
    # a finite series: the spline at every frame, no warning; MATLAB's rule and other methods:
    # nothing read to decide
    ts = _gradient_ts((5, 4, 3), 100, 44)
    cnt = _Counting(ts)
    series = LazyLast.of(cnt)
    headless_ui.calls.clear()
    for m in ("nearest", "linear", "cubic"):
        assert warp_series_method(series, m, in_time=True) == m
    assert warp_series_method(series, "spline", in_time=True, matlab=True) == "spline"
    monkeypatch.setattr(IN, "MATLAB_SPLINE_NAN", True)
    assert warp_series_method(series, "spline") == "spline"
    monkeypatch.setattr(IN, "MATLAB_SPLINE_NAN", False)
    assert cnt.reads == []
    assert warp_series_method(series, "spline", in_time=True) == "spline"
    assert sorted(cnt.reads) == list(range(100)) and headless_ui.warnings == []
    del cnt.reads[:]
    w = warp_affine_interp3(series, 50, A_ROT, st, np.nan, "spline")      # checked: nothing more
    assert len(set(cnt.reads)) == len(cnt.reads) < 100                      # (the spline's reach)
    assert np.abs(w - warp_affine_interp3(ts, 50, A_ROT, st, np.nan, "linear"))[
        np.isfinite(w)].max() > 1e-6
    # a LazyLast made from a checked one through an index map shares its answers
    del cnt.reads[:]
    mapped = LazyLast.of(series, [0] + list(range(100)))
    assert mapped.checked() and mapped.check() == ((), ()) and cnt.reads == []


def test_slice_time_correct_decides_the_series_once(tmp_path, headless_ui):
    """sliceTimeCorrect with 'spline' on a 70-frame scan with an Inf voxel in frame 35: every frame
    'linear' -- the scan equals the 'linear' run's, bit for bit --, said once (until 2026-12-02 the
    frames beyond ~30 of frame 35 stayed spline). A finite scan: the spline, nothing said."""
    from mrpytools.analysis import motioncomp as mc
    from mrpytools.core.view import view_get
    data = _gradient_ts((6, 5, 4), 70, 45).astype(np.float32)
    clean = data.copy()
    data[2, 2, 1, 34] = np.inf
    v = make_session(str(tmp_path / "s"), [data, clean], junk=0)
    try:
        def run(scan, method):
            p = mc.motion_comp_reconcile_params("Raw")
            p.sliceTimeCorrection, p.sliceTimeString = 1.0, "middle of TR"
            p.interpMethod, p.motionCompGroupName = method, f"STC_{scan}_{method}"
            p.targetScans = np.array([[float(scan)]])
            headless_ui.calls.clear()
            mc.slice_time_correct(v, p)
            said = list(headless_ui.warnings)
            g = view_get(v, "groupNum", p.motionCompGroupName)
            return load_tseries(v, 1, None, None, None, None, "single", g), said
        spline, said = run(1, "spline")
        assert said == [spline_nan_message("interpn", "frame", "Inf")]
        linear, said = run(1, "linear")
        assert said == []
        _same(spline, linear)
        spline, said = run(2, "spline")                     # the finite scan
        linear, _ = run(2, "linear")
        assert said == [] and np.isfinite(spline[..., 1:]).all()
        assert all(np.abs(spline[..., f] - linear[..., f]).max() > 1e-4 for f in (1, 34, 68))
    finally:
        close_session()


def test_motion_comp_frame_loops_decide_the_series_once(tmp_path, headless_ui):
    """Motion compensation's frame loops (between scans: warpAffine3 of each frame; within scan
    with slice-time correction: warpAffineInterp3) with 'spline' on a scan with a NaN voxel in one
    frame: every frame 'linear' -- the scan equals the 'linear' run's --, one warning for the scan
    (until 2026-12-02 between scans made only that frame 'linear', the others spline)."""
    from test_motioncomp import OFFS1, OFFS2, _scan as mc_scan
    from mrpytools.analysis import motioncomp as mc
    from mrpytools.core.view import view_get
    target = mc_scan(OFFS2)
    target[10, 12, 5, 3] = np.nan                       # one voxel of frame 4
    v = make_session(str(tmp_path / "s"), [mc_scan(OFFS1), target], junk=1)
    try:
        def run(fn, method, **kw):
            p = mc.motion_comp_reconcile_params("Raw")
            p.sliceTimeCorrection, p.driftCorrection, p.niters = 0.0, 0.0, 3.0
            p.interpMethod, p.motionCompGroupName = method, f"MC_{fn.__name__}_{method}"
            for k, val in kw.items():
                p[k] = val
            headless_ui.calls.clear()
            fn(v, p)
            said = list(headless_ui.warnings)
            g = view_get(v, "groupNum", p.motionCompGroupName)
            n = int(view_get(v, "nScans", g))
            return load_tseries(v, n, None, None, None, None, "double", g), said
        between = mc.motion_comp_between_scans
        spline, said = run(between, "spline")
        assert said == [spline_nan_message("warpAffine3", "slice")]
        linear, said = run(between, "linear")
        assert said == []
        _same(spline, linear)
        assert not np.isfinite(spline[..., 3]).all() and np.isfinite(spline[10:-10, 10:-10, 3:-3,
                                                                             0]).all()
        within = mc.motion_comp_within_scan
        stc = dict(sliceTimeCorrection=1.0, targetScans=np.array([[2.0]]))
        spline, said = run(within, "spline", **stc)
        assert said == [spline_nan_message("warpAffineInterp3", "frame")]
        linear, said = run(within, "linear", **stc)
        assert said == []
        _same(spline, linear)
    finally:
        close_session()


def test_apply_motion_comp_one_frame_with_nan_is_not_a_mixed_scan(tmp_path, headless_ui):
    """Apply MotionComp Transforms without slice-time correction (warpAffine3 of each frame), a
    target with a NaN voxel in one frame only: 'spline' gives every frame 'linear' -- the scan the
    'linear' run gives -- with one warning (until 2026-12-02 that frame alone was 'linear')."""
    from test_applymotioncomp import (T, _motion_params, _params, _scan, _transforms,
                                      add_motion_comp_scans)
    target = _scan(1)
    target[3, 4, 2, 1] = np.nan                         # frame 2 only
    v = make_session(str(tmp_path / "s"), [_scan(0), target], junk=0)
    try:
        for k, interp in enumerate(("spline", "linear"), 1):
            add_motion_comp_scans(v, [1], [_transforms(6)], [_motion_params(interpMethod=interp)])
            headless_ui.calls.clear()
            AMC.apply_motion_comp_transform(v, _params(motionCorrectedScanList=[k],
                                                       targetScanList=[2],
                                                       destinationGroupName=interp))
            assert headless_ui.warnings == ([spline_nan_message("warpAffine3", "slice")]
                                            if interp == "spline" else [])
        spline = load_tseries(v, 1, None, None, None, None, "single",
                              view_get(v, "groupNum", "spline"))
        linear = load_tseries(v, 1, None, None, None, None, "single",
                              view_get(v, "groupNum", "linear"))
        _same(spline, linear)
        assert T > 2 and np.isfinite(linear[..., 0]).sum() > 0
    finally:
        close_session()


def test_complex_linear_keeps_the_other_part_of_an_inf(headless_ui, monkeypatch):
    """Complex data with an Inf in one part (the review's D1: numpy's product made 7 + Inf j come
    out NaN + Inf j, at its own node too): 'linear' -- interp3's, interp2's, interpn_linear,
    warpAffine3's (with and without a border, and 'nearest'), the spline's fallback -- keeps the
    other part. Data without an infinite part: bit for bit numpy's arithmetic as before (signed
    zeros and NaN parts included), checked against the old products."""
    from mrpytools.analysis import registration as REG
    from mrpytools.render import imgproc
    V = np.full((4, 5, 3), complex(1.0, 2.0))
    V[1, 1, 1] = complex(7.0, np.inf)
    V[2, 3, 1] = complex(-np.inf, -3.0)
    x = np.array([2.0, 2.5, 4.0, 3.5])
    y = np.array([2.0, 2.0, 3.0, 3.0])
    z = np.full(4, 2.0)
    want = np.array([complex(7.0, np.inf), complex(4.0, np.inf), complex(-np.inf, -3.0),
                     complex(-np.inf, -0.5)])
    for got in (interp3(V, x, y, z, "linear"), interp3(V, x, y, z, "spline"),
                interpn_linear(V, [y, x, z]), interpn(V, [y, x, z], "spline"),
                interpn_linear(LazyLast.of(V), [y, x, z]),
                interp2(V[:, :, 1], x, y, "linear"), interp2(V[:, :, 1], x, y, "spline")):
        _same(got, want)
    w = warp_affine3(V, np.eye(4), np.nan, 0, "linear")
    assert w[1, 1, 1] == complex(7.0, np.inf) and w[2, 3, 1] == complex(-np.inf, -3.0)
    assert warp_affine3(V, np.eye(4), np.nan, 0, "nearest")[1, 1, 1] == complex(7.0, np.inf)
    assert warp_affine3(V, np.eye(4), np.nan, 2, "linear")[1, 1, 1] == complex(7.0, np.inf)
    _same(warp_affine3(V, A_ROT, np.nan, 0, "spline"), warp_affine3(V, A_ROT, np.nan, 0, "linear"))
    # without an infinite part: the old products, bit for bit (signed zeros, NaN parts)
    rng = np.random.default_rng(46)
    F = rng.normal(size=(6, 7, 5)) + 1j * rng.normal(size=(6, 7, 5))
    F.real[rng.random(F.shape) < 0.2] = -0.0
    F.imag[rng.random(F.shape) < 0.2] = -0.0
    F.real[rng.random(F.shape) < 0.1] = 0.0
    F[3, 3, 2] = complex(np.nan, 1.0)
    F[1, 5, 3] = complex(2.0, np.nan)
    q = _queries(rng, F.shape)
    q = [np.round(c * 2) / 2 for c in q]                     # half-voxel points: many exact zeros

    def calls():
        return [interp3(F, q[1], q[0], q[2], "linear", -1.0), interp2(F[:, :, 2], q[1], q[0]),
                interpn_linear(F, q, -1.0), interpn_linear(LazyLast.of(F), q, -1.0),
                warp_affine3(F, A_ROT, np.nan, 0, "linear"), warp_affine3(F, A_ROT, -2.0, 2, "linear"),
                warp_affine3(F, np.eye(4), np.nan, 0, "nearest")]
    new = calls()
    monkeypatch.setattr(IN, "_cmul_real", lambda a, w, w_first=False: w * a if w_first else a * w)
    monkeypatch.setattr(imgproc, "_cmul_real", lambda a, w, w_first=False: a * w)
    monkeypatch.setattr(REG, "_join_parts", lambda re, im: re + 1j * im)
    old = calls()
    for a, b in zip(new, old):
        a, b = np.asarray(a), np.asarray(b)
        for pa, pb in ((a.real, b.real), (a.imag, b.imag)):
            nan = np.isnan(pa)
            assert np.array_equal(nan, np.isnan(pb))
            assert np.array_equal(pa[~nan].view(np.int64), pb[~nan].view(np.int64))
