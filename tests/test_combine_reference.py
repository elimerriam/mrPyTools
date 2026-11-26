"""Combine/Transform Overlays against MATLAB, using validation/reference_combine.mat.

Run ``combine_check`` in MATLAB first (validation/combine_check.m: the 14 functions of
GLM_v2/combineTransformOverlayFunctions on synthetic overlays stored in the file, MATLAB
expressions on the same arrays, the Statistics Toolbox functions on fixed grids, and -- with the
session -- combineTransformOverlays itself on the Averages corAnal installed in memory; read-only).
Every test here skips while the reference file is absent (suite 'combine' of tests/_reference.py).

The ported functions run with ``matlab=True`` (MATLAB's arithmetic where the port fixes it), so
the numbers must agree to rounding; the fixed versions are then checked to differ only as
docs/differences.md says.
"""

import os

import numpy as np
import pytest

from _reference import reference
from mrpytools.combine import functions as F
from mrpytools.combine import mexpr as M
from mrpytools import specfun as S
from mrpytools.io.matfile import MatStruct, MatStructArray, as_list, is_empty

pytestmark = pytest.mark.matlab_reference("combine")

RTOL, ATOL = 1e-11, 1e-13        # statistics (betainc prefactor, LU vs closed-form 2x2, sums)


@pytest.fixture(scope="module")
def ref():
    return reference("combine")


def _cells(x):
    if x is None:
        return []
    if isinstance(x, np.ndarray) and x.dtype == object:
        return list(x.ravel(order="F"))
    return list(x) if isinstance(x, (list, tuple)) else [x]


def _arr(x):
    return np.asarray(x, dtype=float) if not isinstance(x, (bool, np.bool_)) else np.asarray(x)


def _close(got, want, rtol=RTOL, atol=ATOL, what=""):
    got = np.asarray(got, dtype=float)
    want = np.asarray(want, dtype=float)
    assert M.msize(got) == M.msize(want), f"{what}: size {M.msize(got)} vs {M.msize(want)}"
    got = got.reshape(want.shape)
    np.testing.assert_array_equal(np.isnan(got), np.isnan(want), err_msg=f"{what}: NaN positions")
    ok = ~np.isnan(want)
    np.testing.assert_allclose(got[ok], want[ok], rtol=rtol, atol=atol, err_msg=what)


def _entry(ref, name):
    e = ref.functions[name]
    if str(e.error or ""):
        pytest.skip(f"MATLAB could not run {name}: {e.error}")
    return e


def _inputs(ref):
    return ref.inputs


T = M.str2func


# ==============================================================================================
# the 14 functions
# ==============================================================================================
def test_p_to_z(ref):
    """MATLAB's norminv(1-p) with matlab=True; the fixed -norminv(p) differs from it only by
    MATLAB's rounding of 1-p -- at most half a spacing of the doubles below 1 (2^-54) through
    the slope of norminv, 2^-54/phi(Z): 2.4e-12 relative at p = 1e-6, 1.7e-10 at 1e-8, 1.1e-6
    at 1e-12 -- here allowed twice that plus 1e-12 relative (MATLAB's own norminv); p = 0 is
    MATLAB's 1e-16 (Z = 8.21) and the port's smallest double (Z = 38.47)."""
    i = _inputs(ref)
    want = _arr(_entry(ref, "PtoZ").value)
    _close(F.p_to_z(i.P, matlab=True), want, what="PtoZ")
    fixed = F.p_to_z(i.P)
    p = _arr(i.P)
    with np.errstate(invalid="ignore"):
        cmp = np.isfinite(want) & (p > 0)
    tol = 2.0 ** -53 / S.normpdf(fixed[cmp]) + 1e-12 * np.abs(fixed[cmp])
    excess = np.abs(fixed[cmp] - want[cmp]) - tol
    assert np.all(excess <= 0), f"PtoZ (fixed): {int(np.sum(excess > 0))} values beyond rounding"
    assert np.isinf(want[0, 1, 0]) and np.isfinite(fixed[0, 1, 0])          # p = 1e-20
    zero = p == 0
    np.testing.assert_allclose(want[zero], 8.209536151601387, rtol=1e-12)
    assert np.all(fixed[zero] > 38.4)


def test_coherence_to_p(ref):
    i = _inputs(ref)
    _close(F.coherence_to_p(i.Coh, 160, matlab=True), _entry(ref, "coherenceToP").value,
           what="coherenceToP")
    _close(F.coherence_to_p(i.Coh, 10, matlab=True), _entry(ref, "coherenceToP_n10").value,
           what="coherenceToP n=10")
    c = _arr(i.Coh)
    with np.errstate(invalid="ignore"):
        np.testing.assert_allclose(F.coherence_to_p(c, 160), (1 - c ** 2) ** (157 / 2),
                                   rtol=1e-13)


def test_fdr_and_hommel(ref):
    i = _inputs(ref)
    _close(F.fdr_adjustment(i.P), _entry(ref, "fdrAdjustment").value, rtol=0, atol=0, what="fdr")
    fdr, fwe = _cells(_entry(ref, "multipleTestsAdjustment").value)
    got = F.multiple_tests_adjustment(i.Psmall, nargout=2)
    _close(got[0], fdr, rtol=0, atol=0, what="multipleTestsAdjustment fdr")
    _close(got[1], fwe, rtol=0, atol=0, what="multipleTestsAdjustment Hommel")


def test_masks(ref):
    i = _inputs(ref)
    gt, le = T("@(x)x>0.5"), T("@(x)x<=0.3")
    for name, got in (("hardThreshold", F.hard_threshold(i.A, gt)),
                      ("hardThreshold0", F.hard_threshold(i.A, gt, np.array(0.0))),
                      ("maskAwithB", F.mask_a_with_b(i.A, i.B, le)),
                      ("maskBwithA", F.mask_b_with_a(i.A, i.B, le, np.array(-1.0)))):
        _close(got, _entry(ref, name).value, rtol=0, atol=0, what=name)
    for name, extra in (("maskWithLast", ()), ("maskWithLast0", (np.array(0.0),))):
        want = _cells(_entry(ref, name).value)
        got = F.mask_with_last(i.A, i.B, i.C, gt, *extra, nargout=2)
        for g, w in zip(got, want):
            _close(g, w, rtol=0, atol=0, what=name)


def test_index_and_weighted_mean(ref):
    i = _inputs(ref)
    for name, fn in (("indexMax", F.index_max), ("indexMin", F.index_min)):
        want = _cells(_entry(ref, name).value)
        for g, w in zip(fn(i.A, i.B, i.C, nargout=2), want):
            _close(g, w, rtol=0, atol=0, what=name)
    want = _cells(_entry(ref, "weightedMeanStd").value)
    for g, w in zip(F.weighted_mean_std(i.A, i.B, i.C, i.D, nargout=2), want):
        _close(g, w, rtol=1e-14, atol=1e-15, what="weightedMeanStd")


def test_spatial_smooth(ref):
    i = _inputs(ref)
    for name, fwhm in (("spatialSmooth15", 1.5), ("spatialSmooth2", 2.0),
                       ("spatialSmooth123", [1.0, 2.0, 3.0])):
        _close(F.spatial_smooth(i.Znan, np.array(fwhm), matlab=True), _entry(ref, name).value,
               rtol=1e-12, atol=1e-14, what=name)
    fixed = F.spatial_smooth(i.Znan, np.array([1.0, 2.0, 3.0]))
    assert not np.allclose(fixed, _arr(ref.functions.spatialSmooth123.value), equal_nan=True)


def test_cluster_com_max(ref):
    i = _inputs(ref)
    for name, test, extra in (("clusterComMax", T("@(x)x>1.65"), ()),
                              ("clusterComMax2", T("@(x)x>1"), (np.array(2.0),))):
        want = _cells(_entry(ref, name).value)
        got = F.cluster_com_max(i.Z, test, *extra, nargout=3, matlab=True)
        for g, w, part in zip(got, want, ("clusters", "centres of mass", "maxima")):
            _close(g, w, rtol=0, atol=0, what=f"{name} {part}")


def test_rm_hotelling_t2(ref):
    i = _inputs(ref)
    args = [a for pair in zip(_cells(i.hx), _cells(i.hy)) for a in pair]
    want = _cells(_entry(ref, "rmHotellingT2").value)
    got = F.rm_hotelling_t2(*args, nargout=3, matlab=True)
    for g, w, part in zip(got, want, ("P", "N", "T2")):
        _close(g, w, rtol=RTOL, atol=1e-15, what=f"rmHotellingT2 {part}")
    fixed = F.rm_hotelling_t2(*args, nargout=3)
    differs = np.zeros(np.shape(fixed[0]), bool)
    differs[0, 0, 0] = True                        # the voxel whose variables' NaNs differ
    _close(fixed[2][~differs], _arr(want[2])[~differs], what="T2 where the NaN masks agree")
    args50 = [a for pair in zip(_cells(i.h50x), _cells(i.h50y)) for a in pair]
    want50 = _cells(_entry(ref, "rmHotellingT2_50").value)
    for g, w, part in zip(F.rm_hotelling_t2(*args50, nargout=3, matlab=True), want50,
                          ("P", "N", "T2")):
        _close(g, w, rtol=RTOL, atol=1e-15, what=f"rmHotellingT2 (50 pairs) {part}")


# ==============================================================================================
# MATLAB expressions and built-ins
# ==============================================================================================
def test_expressions(ref):
    i = _inputs(ref)
    env = {"x": _arr(i.A), "y": _arr(i.B), "p": _arr(i.P)}
    e = ref.expressions
    bad = []
    for text, want, err in zip(_cells(e.exprs), _cells(e.results), _cells(e.errors)):
        text = str(text)
        if str(err or ""):
            with pytest.raises(M.MatlabExprError):
                M.evaluate(text, env)
            continue
        try:
            got = M.evaluate(text, env)
        except M.MatlabExprError as exc:
            bad.append(f"{text}: {exc}")
            continue
        try:
            if isinstance(want, str):
                assert got == want
            elif want is None:                        # MATLAB's [] (an empty cell element)
                assert M.msize(got) == (0, 0), f"size {M.msize(got)} vs MATLAB's []"
            else:
                _close(got, want, rtol=1e-13, atol=1e-15, what=text)
        except AssertionError as exc:
            bad.append(f"{text}: {str(exc).splitlines()[0]}")
    assert not bad, "\n".join(bad)


def test_two_output_expressions(ref):
    i = _inputs(ref)
    env = {"x": _arr(i.A)}
    e = ref.expressions
    res = np.asarray(e.results2, dtype=object)
    for k, text in enumerate(_cells(e.exprs2)):
        node = M.parse_expression(str(text))
        got = M._Evaluator({n: M.to_value(val) for n, val in env.items()},
                           M.default_resolve).call_node(node, 2)
        for g, w in zip(got, (res[0, k], res[1, k])):
            _close(g, w, rtol=0, atol=0, what=str(text))


def test_special_functions(ref):
    """Within the documented accuracy (specfun.py: betainc's lgamma prefactor ~2 eps times its
    terms, ~3e-13 relative for 160 degrees of freedom)."""
    s = ref.special
    _close(S.norminv(s.p), s.norminv.value, rtol=1e-14, atol=0, what="norminv")
    t, nu = _arr(s.t).reshape(-1, 1), _arr(s.nu).reshape(1, -1)
    _close(S.tcdf(t, nu), s.tcdf.value, rtol=1e-12, atol=1e-16, what="tcdf")
    _close(S.fcdf(_arr(s.fx).reshape(-1, 1), _arr(s.fv1).reshape(1, -1),
                  _arr(s.fv2).reshape(1, -1)), s.fcdf.value, rtol=1e-12, atol=1e-16, what="fcdf")
    _close(S.chi2cdf(_arr(s.cx).reshape(-1, 1), _arr(s.cnu).reshape(1, -1)), s.chi2cdf.value,
           rtol=1e-12, atol=1e-16, what="chi2cdf")
    _close(S.normcdf(s.zx), s.normcdf.value, rtol=1e-14, atol=1e-300, what="normcdf")
    _close(S.betainc(_arr(s.bx).reshape(-1, 1), _arr(s.ba).reshape(1, -1),
                     _arr(s.bb).reshape(1, -1)), s.betainc.value, rtol=1e-12, atol=1e-16,
           what="betainc")
    _close(S.gammainc(_arr(s.gx).reshape(-1, 1), _arr(s.ga).reshape(1, -1)), s.gammainc.value,
           rtol=1e-12, atol=1e-16, what="gammainc")


# ==============================================================================================
# combineTransformOverlays on the session's corAnal
# ==============================================================================================
@pytest.fixture(scope="module")
def driver(ref):
    if "driver" not in ref or is_empty(ref.get("driver")):
        pytest.skip("reference_combine.mat was made without the session argument")
    return ref.driver


@pytest.fixture
def corAnal_view(driver, session_dir):
    from mrpytools.core import prefs
    from mrpytools.core.mlr import close_session, open_session
    from mrpytools.core.view import new_view, view_set
    from mrpytools.io.session import load_analysis_file
    open_session(session_dir)
    prefs.set_pref("defaultPrecision", str(driver.defaultPrecision or "double"))
    v = new_view()
    view_set(v, "curGroup", str(driver.group))
    base = load_analysis_file(os.path.join(session_dir, str(driver.group), "corAnal",
                                           "corAnal.mat"))
    ovs = [o.copy(deep=False) for o in as_list(base.overlays)]
    ovs[1]["clip"] = _arr(driver.setup.ampClip).reshape(1, 2)
    for o, alpha in zip(ovs, _cells(driver.setup.alphaOverlay)):
        o["alphaOverlay"] = str(alpha) if not is_empty(alpha) else ""
    base = base.copy(deep=False)
    base["overlays"] = MatStructArray(ovs, None, (1, len(ovs)))
    yield v, base
    close_session()


def test_default_params(driver):
    from mrpytools.edit.combine import PARAM_FIELDS
    assert [str(n) for n in _cells(driver.paramInfoNames)] == list(PARAM_FIELDS)
    d = driver.defaultParams
    assert d.inputOutputType == "3D Array" and d.combinationMode == "Apply function to all overlays"
    assert float(d.nOutputOverlays) == 1 and float(d.clip) == 0 and float(d.baseSpace) == 0
    assert is_empty(d.baseSpaceInterp) and float(d.exportToNewGroup) == 0
    if is_empty(driver.overlayCombineTransformPaths):
        assert d.combineFunction == "PtoZ"


def test_combine_transform_overlays_runs(driver, corAnal_view):
    from mrpytools.core.view import view_get, view_set
    from mrpytools.edit.combine import combine_transform_overlays
    v, base = corAnal_view
    single = str(driver.defaultPrecision) == "single"
    slice_ = int(np.ravel(driver.slice)[0]) - 1
    problems = []
    for k, run in enumerate(_cells(driver.runs), start=1):
        params = run.params
        label = f"run {k} ({params.combineFunction})"
        names = [str(n) for n in _cells(run.names)]
        if not names and float(np.ravel(params.nOutputOverlays)[0]) > 0:
            problems.append(f"{label}: MATLAB installed nothing ({run.error}) -- not compared")
            continue
        a = base.copy(deep=False)
        a["clipAcrossOverlays"] = float(np.ravel(run.clipAcrossOverlays)[0])
        view_set(v, "newAnalysis", a)
        n0 = view_get(v, "numberofOverlays")
        p = MatStruct({f: params[f] for f in params.keys()})
        combine_transform_overlays(v, p, matlab=True)
        n1 = view_get(v, "numberofOverlays")
        new = [view_get(v, "overlay", o) for o in range(n0 + 1, n1 + 1)]
        if [str(o.name) for o in new] != names:
            problems.append(f"{label}: names {[str(o.name) for o in new]} vs MATLAB's {names}")
            continue
        rtol = 1e-6 if single else 1e-11
        for j, o in enumerate(new):
            data = np.asarray(as_list(o.data)[0], dtype=float)
            try:
                _close(o.clip, _cells(run.clip)[j], rtol=rtol, what="clip")
                _close(o.range, _cells(run.range)[j], rtol=rtol, what="range")
                assert o.type == str(_cells(run.type)[j])
                assert o.function == "combineTransformOverlays"
                assert str(o.interrogator or "") == str(_cells(run.interrogator)[j] or "")
                assert o.params.inputOutputType == str(_cells(run.inputOutputType)[j])
                _close(data[:, :, slice_], _cells(run.slices)[j], rtol=rtol, atol=1e-12,
                       what="slice")
                nnan = np.ravel(run.nnan)[j]
                assert int(np.isnan(data).sum()) == int(nnan), "NaN count"
                total = float(np.ravel(run.nansum)[j])
                assert np.nansum(data) == pytest.approx(total, rel=1e-9 if not single else 1e-5,
                                                        abs=1e-6)
            except AssertionError as exc:
                problems.append(f"{label}, {o.name}: {str(exc).splitlines()[0]}")
    skipped = [x for x in problems if "not compared" in x]
    failed = [x for x in problems if "not compared" not in x]
    assert not failed, "\n".join(failed + skipped)
