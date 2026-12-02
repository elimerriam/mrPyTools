"""Compare 'cubic' and 'spline' interpolation with MATLAB R2025b: validation/interp_check.m (suite
'interp' of tests/_reference.py; the tests skip while validation/reference_interp.mat is missing).
Nothing is assumed in the port that MATLAB's file does not settle: every case MATLAB records is
compared, and where MATLAB raised an error the port has to raise one too (ValueError or
NotImplementedError). The port's two deliberate differences are compared with ``matlab=True``
(MATLAB's rules) and the default is checked where it differs: 'cubic' skips a NaN sample of weight
exactly 0, where MATLAB makes the value NaN; a 'spline' of data that hold a NaN is interp3's
'linear' (the user's decision of 2026-12-01), where MATLAB drops every slice holding a NaN.

A. interp3 / interpn on random volumes of several sizes (also with a dimension of 1, 2 or 3),
   'cubic' and 'spline', extrap NaN / -77 / not given, at interior points, grid nodes, the boundary,
   just inside and outside it, and a NaN query.
B. NaN in the data (zero weights beside it, lines through it, far away), NaN / Inf queries.
C. interp2 and 4-D interpn (dense and with the last dimension read frame by frame); 4-D 'nearest'
   and 'linear' at deliberate .5 coordinates; a sliceTimeCorrect-style query of every grid point.
D. warpAffine3 with the four methods, badVal NaN / -5, border 0 / 2, outSize.
E. warpAffineInterp3 with the four methods, slice times, a middle, the first and the last frame.
F. (added after the first run; skip until interp_check is run again) probes of the rules derived
   from A-E: NaN query points with another coordinate outside, the slices a spline drops, the
   'cubic' NaN halo, Inf in the data, a spline at +-Inf, warpAffine3's border near .5.

Cubic and the other methods are compared to 1e-9 (the arithmetic is the same up to the order of the
sums); a message lists every case that differs."""

import numpy as np
import pytest

from _reference import SUITES, reference
from mrpytools.analysis.registration import (interpn_linear, interpn_nearest, warp_affine3,
                                             warp_affine_interp3)
from mrpytools.io.matfile import MatStructArray, is_empty
from mrpytools.render.imgproc import interp2, interp3
from mrpytools.render.interpn import Gridded, LazyLast, interpn, spline_nan_message

pytestmark = [pytest.mark.matlab_reference("interp"),
              # the port's default for a spline of data with NaN says it is 'linear' (checked here)
              pytest.mark.filterwarnings("ignore:.*interpolated with 'linear' instead of 'spline'")]

RTOL, ATOL = 1e-9, 1e-9
ERRORS = (ValueError, NotImplementedError)


@pytest.fixture(scope="module")
def ref():
    if "interp" not in SUITES:
        pytest.skip("suite 'interp' not registered in tests/_reference.py yet")
    return reference("interp")


@pytest.fixture(autouse=True)
def _every_call_warns(monkeypatch):
    """The comparisons check the default's spline-with-NaN warning case by case: no
    once-a-minute rule here (render/interpn.py SPLINE_NAN_REPEAT_SECONDS)."""
    from mrpytools.render import interpn as _interpn
    monkeypatch.setattr(_interpn, "SPLINE_NAN_REPEAT_SECONDS", 0.0)



def _items(x):
    if isinstance(x, MatStructArray):
        return [x[i] for i in range(len(x))]
    return [x]


def _row(x):
    return np.ravel(np.asarray(x, dtype=float))


def _err(e, key):
    v = e.get(key)
    return "" if is_empty(v) else str(v)


def _compare(label, got_fn, want, err, bad, rtol=RTOL, atol=ATOL, shape=None):
    """One case: MATLAB's result ``want`` (or its error message ``err``) against ``got_fn()``."""
    if err:
        try:
            got_fn()
        except ERRORS:
            return
        except Exception as exc:                                    # noqa: BLE001
            bad.append(f"{label}: MATLAB raised {err!r}; port raised {type(exc).__name__}: {exc}")
            return
        bad.append(f"{label}: MATLAB raised {err!r}; the port returned a result")
        return
    try:
        got = np.asarray(got_fn(), dtype=float)
    except Exception as exc:                                        # noqa: BLE001
        bad.append(f"{label}: port raised {type(exc).__name__}: {exc}; MATLAB gave a result")
        return
    want = np.asarray(want, dtype=float)
    if shape is not None:
        want = want.reshape(shape)
    else:
        got, want = got.ravel(), want.ravel()
    if got.shape != want.shape:
        bad.append(f"{label}: shape {got.shape} vs MATLAB {want.shape}")
        return
    nan_g, nan_w = np.isnan(got), np.isnan(want)
    if not np.array_equal(nan_g, nan_w):
        idx = np.flatnonzero(nan_g.ravel() != nan_w.ravel())[:6].tolist()
        bad.append(f"{label}: NaN pattern differs at {idx} (port {nan_g.ravel()[idx].tolist()},"
                   f" MATLAB {nan_w.ravel()[idx].tolist()})")
        return
    ok = ~nan_w
    if not np.allclose(got[ok], want[ok], rtol=rtol, atol=atol):
        d = np.abs(got[ok] - want[ok])
        bad.append(f"{label}: max difference {d.max():.3g} at {int(np.argmax(d))}")


def _report(bad):
    assert not bad, f"{len(bad)} cases differ from MATLAB:\n" + "\n".join(bad[:40])


def test_random_volumes(ref):
    bad = []
    for k, c in enumerate(_items(ref.cases)):
        V = np.asarray(c.V, dtype=float)
        sz = tuple(int(s) for s in np.ravel(c.sz))
        V = V.reshape(sz)
        xq, yq, zq = _row(c.xq), _row(c.yq), _row(c.zq)
        extrap = float(c.extrap) if bool(np.ravel(c.hasExtrap)[0]) else None
        label = f"case {k + 1} {sz} {c.method} extrap={extrap}"
        _compare(label + " interp3", lambda: interp3(V, xq, yq, zq, str(c.method), extrap),
                 c.out3, _err(c, "err3"), bad)
        _compare(label + " interpn", lambda: interpn(V, [yq, xq, zq], str(c.method), extrap),
                 c.outN, _err(c, "errN"), bad)
        if not _err(c, "err3"):                                     # a prepared interpolant
            g = lambda: Gridded(V, str(c.method))([yq, xq, zq], extrap)       # noqa: E731
            _compare(label + " Gridded", g, c.out3, "", bad)
    _report(bad)


def test_nan_in_the_data(ref, headless_ui):
    """MATLAB's NaN rules (render/interpn.py), compared with ``matlab=True``: 'spline' drops the
    slices across dimension 3 that hold a NaN (finite everywhere); 'cubic' counts a NaN of weight
    0. The defaults: a 'spline' of data with a NaN is interp3's 'linear', bit for bit, said once
    per call (the user's decision of 2026-12-01); 'cubic' keeps MATLAB's number wherever MATLAB has
    one and, where MATLAB's is NaN only because of a NaN at weight 0, the value no NaN can
    change."""
    bad = []
    Vn = np.asarray(ref.nanV, dtype=float)
    q = np.asarray(ref.nanQ, dtype=float)
    for c in _items(ref.nanCases):
        extrap = float(c.extrap)
        m = str(c.method)
        label = f"NaN data {m} extrap={extrap}"
        _compare(label + " matlab=True",
                 lambda: interp3(Vn, q[:, 1], q[:, 0], q[:, 2], m, extrap, matlab=True),
                 c.out3, _err(c, "err3"), bad)
        if _err(c, "err3"):
            continue
        headless_ui.calls.clear()
        got = interp3(Vn, q[:, 1], q[:, 0], q[:, 2], m, extrap)
        want = _row(c.out3)
        if m == "spline":
            # the port's default: interp3's 'linear' where MATLAB's spline drops slices
            lin = interp3(Vn, q[:, 1], q[:, 0], q[:, 2], "linear", extrap)
            if not np.array_equal(got, lin, equal_nan=True):
                bad.append(f"{label}: the default is not interp3's 'linear'")
            if headless_ui.warnings != [spline_nan_message("interp3", "slice")]:
                bad.append(f"{label}: the default's warnings {headless_ui.warnings}")
            if np.allclose(got[~np.isnan(got)], want[~np.isnan(got)], rtol=RTOL, atol=ATOL):
                bad.append(f"{label}: MATLAB's spline equals 'linear' here: the case tests nothing")
            continue
        fin = ~np.isnan(want)
        _compare(label + " (default, where MATLAB is finite)", lambda: got[fin], want[fin], "", bad)
        extra = np.isnan(want) & ~np.isnan(got)
        assert extra.any(), "the recorded nodes beside the NaN should be NaN in MATLAB's 'cubic'"
        # those values cannot depend on the NaN sample: any number in its place gives the same
        for fill in (0.0, 1e6):
            Vf = np.where(np.isnan(Vn), fill, Vn)
            alt = interp3(Vf, q[:, 1], q[:, 0], q[:, 2], m, extrap)
            if not np.array_equal(alt[extra], got[extra]):
                bad.append(f"{label}: default value at {np.flatnonzero(extra)} depends on the NaN sample")
    _report(bad)


def test_nan_and_inf_queries(ref):
    """NaN / Inf query points on clean data and on data with a NaN; there a 'spline' compares
    MATLAB's rule (``matlab=True``) and the default is interp3's 'linear'."""
    bad = []
    q = np.asarray(ref.infQ, dtype=float)
    for V, cases, name in ((np.asarray(ref.nanV, dtype=float), ref.infCases, "NaN data"),
                           (np.asarray(ref.infV, dtype=float), ref.infCases2, "clean data")):
        for c in _items(cases):
            extrap = float(c.extrap) if bool(np.ravel(c.hasExtrap)[0]) else None
            m = str(c.method)
            label = f"NaN/Inf queries, {name}, {m} extrap={extrap}"
            mat = True if (m == "spline" and np.isnan(V).any()) else None
            _compare(label, lambda: interp3(V, q[:, 1], q[:, 0], q[:, 2], m, extrap, matlab=mat),
                     c.out3, _err(c, "err3"), bad)
            if mat and not np.array_equal(interp3(V, q[:, 1], q[:, 0], q[:, 2], m, extrap),
                                          interp3(V, q[:, 1], q[:, 0], q[:, 2], "linear", extrap),
                                          equal_nan=True):
                bad.append(f"{label}: the default is not interp3's 'linear'")
    _report(bad)


def test_interp2(ref):
    bad = []
    A = np.asarray(ref.A2, dtype=float)
    x, y = _row(ref.x2), _row(ref.y2)
    for c in _items(ref.interp2):
        extrap = -77.0 if bool(np.ravel(c.hasExtrap)[0]) else None
        _compare(f"interp2 {c.method} extrap={extrap}",
                 lambda: interp2(A, x, y, str(c.method), extrap),
                 c.out, _err(c, "err"), bad)
    _report(bad)


def test_interpn_4d(ref):
    bad = []
    V4 = np.asarray(ref.V4, dtype=float)
    q = np.asarray(ref.q4, dtype=float)
    coords = [q[:, d] for d in range(4)]
    for c in _items(ref.interpn4):
        extrap = -77.0 if bool(np.ravel(c.hasExtrap)[0]) else None
        label = f"interpn 4-D {c.method} extrap={extrap}"
        _compare(label, lambda: interpn(V4, coords, str(c.method), extrap), c.out, _err(c, "err"), bad)
        _compare(label + " (lazy)", lambda: interpn(LazyLast.of(V4), coords, str(c.method), extrap),
                 c.out, _err(c, "err"), bad)
    _report(bad)


def test_warp_affine3(ref):
    bad = []
    vol = np.asarray(ref.vol, dtype=float)
    for k, w in enumerate(_items(ref.warps)):
        A = np.asarray(w.A, dtype=float)
        bv = float(np.ravel(w.badVal)[0])
        B = int(np.ravel(w.B)[0])
        out_size = [int(s) for s in np.ravel(w.outSize)]
        label = f"warpAffine3 #{k + 1} {w.method} badVal={bv} B={B} outSize={out_size}"
        _compare(label, lambda: warp_affine3(vol, A, bv, B, str(w.method), out_size),
                 w.out, _err(w, "err"), bad)
    _report(bad)


def test_warp_affine_interp3(ref):
    bad = []
    ts = np.asarray(ref.ts, dtype=float)
    for k, w in enumerate(_items(ref.warpInterp)):
        A = np.asarray(w.A, dtype=float)
        bv = float(np.ravel(w.badVal)[0])
        st = _row(w.sliceTimes)
        frame = int(np.ravel(w.frame)[0])
        label = f"warpAffineInterp3 #{k + 1} {w.method} frame={frame} badVal={bv} st0={st[0]:.3g}"
        _compare(label, lambda: warp_affine_interp3(ts, frame, A, st, bv, str(w.method)),
                 w.out, _err(w, "err"), bad)
    _report(bad)


def test_interpn_4d_nearest_linear_ties(ref):
    bad = []
    V4 = np.asarray(ref.V4, dtype=float)
    q = np.asarray(ref.q4h, dtype=float)
    coords = [q[:, d] for d in range(4)]
    fn = {"nearest": interpn_nearest, "linear": interpn_linear}
    for c in _items(ref.interpn4h):
        m = str(c.method)
        extrap = -77.0 if bool(np.ravel(c.hasExtrap)[0]) else np.nan
        label = f"interpn 4-D {m} extrap={extrap}"
        _compare(label, lambda: fn[m](V4, coords, extrap), c.out, _err(c, "err"), bad)
        _compare(label + " (lazy)", lambda: fn[m](LazyLast.of(V4), coords, extrap), c.out,
                 _err(c, "err"), bad)
    _report(bad)


def test_interpn_full_array_query(ref):
    """sliceTimeCorrect's call: query arrays the size of the volume (MATLAB's own column-major
    order for the flat coordinates)."""
    bad = []
    V4 = np.asarray(ref.V4, dtype=float)
    cs = [np.asarray(getattr(ref, k), dtype=float) for k in ("stY", "stX", "stZ", "stT")]
    shape = cs[0].shape
    flat = [c.ravel(order="F") for c in cs]
    for c in _items(ref.interpnFull):
        m = str(c.method)
        if m == "nearest":
            fn = lambda: interpn_nearest(V4, flat, np.nan)                       # noqa: E731
            fl = lambda: interpn_nearest(LazyLast.of(V4), flat, np.nan)          # noqa: E731
        elif m == "linear":
            fn = lambda: interpn_linear(V4, flat, np.nan)                        # noqa: E731
            fl = lambda: interpn_linear(LazyLast.of(V4), flat, np.nan)           # noqa: E731
        else:
            fn = lambda: interpn(V4, flat, m, np.nan)                            # noqa: E731
            fl = lambda: interpn(LazyLast.of(V4), flat, m, np.nan)               # noqa: E731
        want = None if _err(c, "err") else np.asarray(c.out, dtype=float).ravel(order="F")
        _compare(f"full-array {m}", fn, want, _err(c, "err"), bad)
        _compare(f"full-array {m} (lazy)", fl, want, _err(c, "err"), bad)
        assert shape == (5, 6, 4)
    _report(bad)


def _probe_fn(p):
    """The port's call of one part-F probe (MATLAB's rules: ``matlab=True``)."""
    V = np.asarray(p.V, dtype=float).reshape([int(s) for s in np.ravel(p.sz)])
    Q = np.asarray(p.Q, dtype=float).reshape(-1, V.ndim if str(p.fn) == "interpn"
                                             else (3 if str(p.fn) == "interp3" else 2))
    cols = [Q[:, k] for k in range(Q.shape[1])]
    m = str(p.method)
    has = bool(np.ravel(p.hasExtrap)[0])
    extrap = float(np.ravel(p.extrap)[0]) if has else None
    fn = str(p.fn)
    if fn == "interp3":
        return lambda: interp3(V, cols[0], cols[1], cols[2], m, extrap, matlab=True)
    if fn == "interp2":
        return lambda: interp2(V, cols[0], cols[1], m, extrap, matlab=True)
    if m in ("nearest", "linear"):
        f = interpn_nearest if m == "nearest" else interpn_linear
        return lambda: f(V, cols, np.nan if extrap is None else extrap)
    return lambda: interpn(V, cols, m, extrap, matlab=True)


def test_probes_of_the_derived_rules(ref):
    """interp_check.m part F (added after the first run): the rules render/interpn.py derived
    from parts A-E -- NaN query points with another coordinate outside, the NaN query rule of
    'nearest' / 'linear' in interp3 / interp2, the slices a spline drops (interp2's dimension,
    several, too few, the last), the 'cubic' NaN halo, the linear fallback, Inf in the data, a
    spline at +-Inf, 'cubic' with two frames -- through the port with MATLAB's switch."""
    if "probes" not in ref:
        pytest.skip("reference_interp.mat predates interp_check.m part F: re-run interp_check")
    bad = []
    for k, p in enumerate(_items(ref.probes)):
        label = (f"probe {k + 1} {p.name}: {p.fn} {p.method} "
                 f"extrap={float(np.ravel(p.extrap)[0]) if bool(np.ravel(p.hasExtrap)[0]) else None}")
        _compare(label, _probe_fn(p), p.out, _err(p, "err"), bad)
    _report(bad)


def test_warp_affine3_border_near_ties(ref):
    """interp_check.m part F5: warpAffine3 'nearest' with coordinates a few ulps from .5, border 0,
    1 and 2 (the port rounds the unshifted coordinate, as MATLAB's grid 1-B..n+B)."""
    if "warps2" not in ref:
        pytest.skip("reference_interp.mat predates interp_check.m part F: re-run interp_check")
    bad = []
    vol = np.asarray(ref.vol5, dtype=float)
    for k, w in enumerate(_items(ref.warps2)):
        A = np.asarray(w.A, dtype=float)
        bv = float(np.ravel(w.badVal)[0])
        B = int(np.ravel(w.B)[0])
        out_size = [int(s) for s in np.ravel(w.outSize)]
        _compare(f"warpAffine3 near ties #{k + 1} B={B}",
                 lambda: warp_affine3(vol, A, bv, B, str(w.method), out_size), w.out,
                 _err(w, "err"), bad)
    _report(bad)
