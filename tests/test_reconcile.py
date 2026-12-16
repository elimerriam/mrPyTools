"""Tests for analysis/reconcile.py (defaultReconcileParams, defaultMergeParams, corAnal*)."""

import os

import numpy as np
import pytest

from mrpytools.analysis import reconcile as rc
from mrpytools.core.mlr import mlr, close_session, open_session
from mrpytools.core.prefs import set_pref, get_pref
from mrpytools.io.matfile import MatStruct, MatStructArray


def _cell(*items):
    c = np.empty((1, len(items)), dtype=object)
    for i, x in enumerate(items):
        c[0, i] = x
    return c


@pytest.fixture
def synth(tmp_path):
    """Group G1 with scans tseries-a/b/c, group G2 with scan tseries-x."""
    close_session()
    def scans(names):
        return MatStructArray([MatStruct(fileName=n, dataSize=np.array([[2.0, 2.0, 1.0]])) for n in names])
    mlr.home_dir = str(tmp_path)
    mlr.session = MatStruct(description="synthetic")
    mlr.groups = MatStructArray([
        MatStruct(name="G1", scanParams=scans(["tseries-a.nii", "tseries-b.nii", "tseries-c.nii"]), auxParams=None),
        MatStruct(name="G2", scanParams=scans(["tseries-x.nii"]), auxParams=None)])
    old = get_pref("checkParamsConsistency")
    yield
    set_pref("checkParamsConsistency", old)
    close_session()


def _set_scans(names, g=1):
    mlr.groups[g - 1].scanParams = MatStructArray(
        [MatStruct(fileName=n, dataSize=np.array([[2.0, 2.0, 1.0]])) for n in names])


# ------------------------------------------------------------------------------- isequal
def test_isequal():
    assert rc.isequal(None, np.zeros((0, 0)))
    assert rc.isequal(None, "")
    assert not rc.isequal(None, np.zeros((1, 0)))
    assert rc.isequal(np.array([[1.0, 2.0]]), np.array([[1, 2]], dtype=np.int32))
    assert not rc.isequal(np.array([[1.0, 2.0]]), np.array([[1.0], [2.0]]))
    assert not rc.isequal(np.array([np.nan]), np.array([np.nan]))
    assert rc.isequaln(np.array([np.nan]), np.array([np.nan]))
    assert rc.isequal(MatStruct(a=1.0, b="x"), MatStruct(b="x", a=1.0))   # field order ignored
    assert not rc.isequal(MatStruct(a=1.0), MatStruct(a=1.0, b=2.0))
    assert rc.isequal(_cell("a", 1.0), _cell("a", 1.0))
    assert not rc.isequal(_cell("a"), "a")
    assert rc.isequal(np.ones((2, 3, 1)), np.ones((2, 3)))


def test_mr_str2num():
    assert rc.mr_str2num("3") == 3.0
    assert np.array_equal(rc.mr_str2num("[0 inf]"), np.array([[0.0, np.inf]]))
    assert rc.mr_str2num("abc") is None


# ------------------------------------------------------------------------------- default reconcile
def test_default_reconcile_first_time_adds_tseriesfile(synth):
    p = MatStruct(groupName="G1", scanList=np.array([[1.0, 3.0]]))
    newp, data = rc.default_reconcile_params("G1", p)
    assert data is None
    assert list(newp.tseriesFile.ravel()) == ["tseries-a.nii", "tseries-c.nii"]
    assert list(newp.keys()) == ["groupName", "scanList", "tseriesFile"]
    assert "tseriesFile" not in p                       # input not modified


def test_default_reconcile_identity(synth):
    p = MatStruct(groupName="G1", scanList=np.array([[1.0, 3.0]]),
                  tseriesFile=_cell("tseries-a.nii", "tseries-c.nii"))
    data = _cell(np.ones((2, 2)), None, 3 * np.ones((2, 2)))
    newp, newd = rc.default_reconcile_params("G1", p, data)
    assert rc.isequal(newp, p)
    assert newd.shape == (1, 3)
    assert np.array_equal(newd[0, 0], np.ones((2, 2))) and newd[0, 1] is None
    assert np.array_equal(newd[0, 2], 3 * np.ones((2, 2)))


def test_default_reconcile_reorders_and_drops(synth):
    p = MatStruct(groupName="G1", scanList=np.array([[1.0, 2.0, 3.0]]),
                  tseriesFile=_cell("tseries-a.nii", "tseries-b.nii", "tseries-c.nii"),
                  scanParams=_cell(MatStruct(k=1.0), MatStruct(k=2.0), MatStruct(k=3.0)))
    data = _cell("A", "B", "C")
    # scan b deleted, c moved first
    _set_scans(["tseries-c.nii", "tseries-a.nii"])
    newp, newd = rc.default_reconcile_params("G1", p, data)
    assert np.array_equal(newp.scanList, np.array([[2.0, 1.0]]))
    assert list(newp.tseriesFile.ravel()) == ["tseries-a.nii", "tseries-c.nii"]
    assert list(newd.ravel()) == ["C", "A"]
    assert [s.k for s in newp.scanParams.ravel()] == [3.0, 1.0]


def test_default_reconcile_all_gone(synth):
    p = MatStruct(scanNum=2.0, tseriesFile=_cell("tseries-zz.nii"),
                  scanParams=_cell(MatStruct(), MatStruct()))
    newp, newd = rc.default_reconcile_params("G1", p, _cell(1.0, 2.0))
    assert newp.scanNum is None
    assert newp.tseriesFile.shape == (0, 0)
    assert newd.shape == (0, 0)
    assert newp.scanParams.shape == (0, 0)


def test_default_reconcile_data_struct_filename(synth):
    p = MatStruct(scanList=np.array([[2.0]]), tseriesFile=_cell("tseries-b.nii"))
    d = MatStruct(filename="old.nii", filepath="/x/y/old.nii")
    _set_scans(["tseries-b.nii"])
    newp, newd = rc.default_reconcile_params("G1", p, _cell(None, d))
    assert newd[0, 0].filename == "tseries-b.nii"
    assert newd[0, 0].filepath == "/x/y/tseries-b.nii"
    assert d.filename == "old.nii"


def test_default_reconcile_cell_params(synth):
    p1 = MatStruct(scanNum=1.0, tseriesFile=_cell("tseries-b.nii"))
    p2 = MatStruct(scanNum=2.0, tseriesFile=_cell("tseries-a.nii"))  # data indexed by scanNum
    newp, newd = rc.default_reconcile_params("G1", _cell(p1, p2), _cell("d1", "d2", None))
    assert newp.shape == (1, 3)
    assert newp[0, 0].tseriesFile[0, 0] == "tseries-a.nii"
    assert newp[0, 1].tseriesFile[0, 0] == "tseries-b.nii"
    assert newp[0, 2] is None
    assert list(newd.ravel()) == ["d2", "d1", None]


def test_default_reconcile_cell_params_quirk_short_data(synth):
    # MATLAB quirk: params beyond length(data) are reconciled and then thrown away
    p1 = MatStruct(scanNum=1.0, tseriesFile=_cell("tseries-a.nii"))
    newp, newd = rc.default_reconcile_params("G1", _cell(p1), None)
    assert newp.shape == (1, 3) and all(x is None for x in newp.ravel())


def test_default_reconcile_groupname_from_params(synth):
    p = MatStruct(groupName="G2", scanList=np.array([[1.0]]))
    newp, _ = rc.default_reconcile_params("", p)
    assert newp.tseriesFile[0, 0] == "tseries-x.nii"


def test_default_reconcile_description(synth):
    p = MatStruct(groupName="G1", scanList=np.array([[1.0, 2.0, 3.0, 5.0]]),
                  description="glm on [x...x] done")
    newp, _ = rc.default_reconcile_params("G1", p)
    assert newp.description == "glm on G1: [1-3,5] done"
    p = MatStruct(scanNum=2.0, description="[x...x]")
    assert rc.mlr_fix_description_in_params(p).description == "2"


def test_default_reconcile_check_params(synth):
    info = _cell(_cell("n", 3.0, "minmax=[0 10]"), _cell("flag", 1.0, "type=checkbox"),
                 _cell("s", "abc"))
    p = MatStruct(paramInfo=info, n=20.0, flag=5.0)
    set_pref("checkParamsConsistency", "Yes")
    newp, _ = rc.default_reconcile_params("G1", p)
    assert newp.n == 10.0          # clamped to max
    assert newp.flag == 1.0        # invalid checkbox -> default
    assert newp.s == "abc"         # missing -> default
    set_pref("checkParamsConsistency", "No")
    newp, _ = rc.default_reconcile_params("G1", p)
    assert newp.n == 20.0 and "s" not in newp


def test_check_params_writes_defaults_with_matlabs_num2str(synth, monkeypatch):
    """mrParamsParse turns a contingent numeric default into num2str's text, and checkParams'
    message writes a numeric default with num2str: mlab.num2str, MATLAB's -- 0.123456 is
    '0.12346' (the module's own '%.4g' copy stored '0.1235', which reads back as another
    number), [10 2] is '10   2' (int2str's fields; the copy wrote '10  2')."""
    said = []
    monkeypatch.setattr(mlr, "disp", said.append)
    set_pref("checkParamsConsistency", "Yes")
    info = _cell(_cell("useFoo", 1.0, "type=checkbox"), _cell("foo", 0.123456, "contingent=useFoo"),
                 _cell("bar", np.array([[10.0, 2.0]])), _cell("baz", np.array([[0.5, 0.25]])))
    newp, _ = rc.default_reconcile_params("G1", MatStruct(paramInfo=info, useFoo=1.0))
    assert newp.foo == "0.12346"                                   # (a text, as in MATLAB)
    assert "(defaultReconcileParams) Using default value for foo (0.12346)" in said
    assert "(defaultReconcileParams) Using default value for bar (10   2)" in said
    assert "(defaultReconcileParams) Using default value for baz (0.5        0.25)" in said
    np.testing.assert_array_equal(newp.bar, [[10.0, 2.0]])


def test_default_reconcile_empty_params(synth):
    assert rc.default_reconcile_params("G1", None) == (None, None)


# ------------------------------------------------------------------------------- default merge
def test_default_merge_scanlist(synth):
    old = MatStruct(scanList=np.array([[1.0, 2.0]]), tseriesFile=_cell("tseries-a.nii", "tseries-b.nii"),
                    scanParams=_cell("o1", "o2"))
    new = MatStruct(scanList=np.array([[2.0]]), tseriesFile=_cell("tseries-b.nii"),
                    scanParams=_cell(None, "n2"))
    mp, md = rc.default_merge_params("G1", old, new, _cell("D1", "D2"), _cell(None, "N2"))
    assert np.array_equal(mp.scanList, np.array([[2.0, 1.0]]))
    assert list(mp.tseriesFile.ravel()) == ["tseries-b.nii", "tseries-a.nii"]
    assert list(mp.scanParams.ravel()) == ["o1", "n2"]
    assert list(md.ravel()) == ["D1", "N2"]
    assert np.array_equal(new.scanList, np.array([[2.0]]))     # input unchanged


def test_default_merge_no_newdata(synth):
    old = MatStruct(scanNum=np.array([[1.0]]), tseriesFile=_cell("tseries-a.nii"))
    new = MatStruct(scanNum=np.array([[3.0]]), tseriesFile=_cell("tseries-c.nii"))
    mp, md = rc.default_merge_params("G1", old, new)
    assert np.array_equal(mp.scanNum, np.array([[3.0, 1.0]]))
    assert md is None


def test_default_merge_cell(synth):
    mp, md = rc.default_merge_params("G1", _cell("o1", "o2"), _cell(None, "n2"), _cell("d1", "d2"), None)
    assert list(mp.ravel()) == ["o1", "n2"]
    assert list(md.ravel()) == ["d1"]


# ------------------------------------------------------------------------------- corAnal
def _coranal_params(files, recompute=(1.0, 1.0), trig=True):
    n = len(files)
    p = MatStruct(groupName="G1", recompute=np.array([list(recompute)]),
                  ncycles=np.array([[10.0 + i for i in range(n)]]),
                  detrend=_cell(*["Linear"] * n))
    if trig:
        p.trigonometricFunction = _cell(*["Cosine"] * n)
    p.spatialnorm = _cell(*["None"] * n)
    p.tseriesfile = _cell(*files)
    return p


def test_coranal_reconcile_defaults(synth):
    p, d = rc.coranal_reconcile_params("G1")
    assert list(p.keys()) == ["groupName", "recompute", "ncycles", "detrend", "trigonometricFunction",
                              "spatialnorm", "tseriesfile"]
    assert np.array_equal(p.recompute, np.zeros((1, 3))) and np.array_equal(p.ncycles, np.zeros((1, 3)))
    assert list(p.detrend.ravel()) == ["Highpass"] * 3
    assert list(p.trigonometricFunction.ravel()) == ["Sine"] * 3
    assert list(p.spatialnorm.ravel()) == ["Divide by mean"] * 3
    assert list(p.tseriesfile.ravel()) == ["tseries-a.nii", "tseries-b.nii", "tseries-c.nii"]
    assert d.shape == (1, 3) and all(x is None for x in d.ravel())


def test_coranal_reconcile_match(synth):
    p = _coranal_params(["tseries-c.nii", "tseries-a.nii"])
    newp, newd = rc.coranal_reconcile_params("G1", p, _cell("C", "A"))
    assert np.array_equal(newp.ncycles, np.array([[11.0, 0.0, 10.0]]))
    assert np.array_equal(newp.recompute, np.array([[1.0, 0.0, 1.0]]))
    assert list(newp.detrend.ravel()) == ["Linear", "Highpass", "Linear"]
    assert list(newp.trigonometricFunction.ravel()) == ["Cosine", "Sine", "Cosine"]
    assert list(newd.ravel()) == ["A", None, "C"]


def test_coranal_reconcile_old_params_without_trig(synth):
    p = _coranal_params(["tseries-a.nii"], recompute=(1.0,), trig=False)
    newp, _ = rc.coranal_reconcile_params("G1", p)
    assert list(newp.trigonometricFunction.ravel()) == ["Sine"] * 3
    assert "trigonometricFunction" not in p


def test_coranal_reconcile_any(synth):
    p = _coranal_params(["x", "y", "z"], recompute=(1.0, 0.0, 1.0))
    p.tseriesfile = "any"
    newp, _ = rc.coranal_reconcile_params("G1", p)
    assert np.array_equal(newp.ncycles, np.array([[10.0, 11.0, 12.0]]))
    assert list(newp.tseriesfile.ravel()) == ["tseries-a.nii", "tseries-b.nii", "tseries-c.nii"]


def test_coranal_merge(synth):
    files = ["tseries-a.nii", "tseries-b.nii", "tseries-c.nii"]
    old = _coranal_params(files, recompute=(1.0, 1.0, 1.0))
    old.trigonometricFunction = _cell("Cosine", "Cosine", "Cosine")
    new = rc.coranal_reconcile_params("G1")[0]
    new.recompute = np.array([[1.0, 0.0, 0.0]])
    new.ncycles = np.array([[5.0, 0.0, 0.0]])
    mp, md = rc.coranal_merge_params("G1", old, new, _cell("o1", "o2", "o3"), _cell("n1", None, None))
    assert np.array_equal(mp.recompute, np.array([[1.0, 1.0, 1.0]]))
    assert np.array_equal(mp.ncycles, np.array([[5.0, 11.0, 12.0]]))
    assert list(mp.detrend.ravel()) == ["Highpass", "Linear", "Linear"]
    # FIX (docs/differences.md): trigonometricFunction carried over from the old params
    assert list(mp.trigonometricFunction.ravel()) == ["Sine", "Cosine", "Cosine"]
    assert list(md.ravel()) == ["n1", "o2", "o3"]
    assert np.array_equal(new.ncycles, np.array([[5.0, 0.0, 0.0]]))   # input unchanged


# ------------------------------------------------------------------------------- feval
def test_feval_registry(synth):
    assert rc.RECONCILE_FUNCTIONS["corAnalReconcileParams"] is rc.coranal_reconcile_params
    p, d = rc.feval("corAnalReconcileParams", "G1", None, None)
    assert p.groupName == "G1"
    warned = []
    mlr.warn = warned.append                  # (ends with the test: conftest headless_ui)
    try:
        assert rc.feval("noSuchFunction", "G1", "P", "D") == ("P", "D")
        assert rc.feval("noSuchFunction", "G1", "P") == ("P", None)
        assert rc.feval("noSuchMerge", "G1", "O", "N", "OD", "ND") == ("N", "ND")
        assert len(warned) == 3
        rc.register_function("myRec", lambda g, p, d=None: (("X", p), d))
        assert rc.feval("myRec", "G1", 1.0)[0] == ("X", 1.0)
    finally:
        rc.RECONCILE_FUNCTIONS.pop("myRec", None)


# ------------------------------------------------------------------------------- example session
@pytest.mark.session
def test_session_coranal_reconcile_identity(session_dir):
    from mrpytools.io.session import load_analysis_file
    open_session(session_dir)
    try:
        a = load_analysis_file(os.path.join(session_dir, "Retinotopy", "corAnal", "corAnal.mat"))
        p, d = rc.coranal_reconcile_params("Retinotopy", a.params, a.d)
        assert rc.isequal(p, a.params)
        assert list(p.keys()) == list(a.params.keys())
        assert rc.isequaln(d, a.d)
        for o in a.overlays:
            op, od = rc.feval(o.reconcileFunction, "Retinotopy", o.params, o.data)
            assert rc.isequal(op, o.params) and rc.isequaln(od, o.data)
        # merge of identical params with recompute on -> new params
        mp, md = rc.coranal_merge_params("Retinotopy", a.params, a.params, a.d, a.d)
        assert rc.isequal(mp, a.params)
    finally:
        close_session()


def test_merge_warns_when_the_analyses_record_other_statistics(synth, monkeypatch):
    """Not in MATLAB: defaultMergeParams merges as before -- the new params' record over the
    saved scans too -- and warns when the saved analysis and the new one were computed another
    way: another record ('corrected' / 'matlab'; none -- an analysis MATLAB made -- counts as
    'matlab') or another version of it. Nothing is said when they agree, when every saved scan
    is replaced, or when neither carries a record (MATLAB's merge of MATLAB's analyses)."""
    said = []
    monkeypatch.setattr(mlr, "warn", said.append)

    def p(scans, record=None, version=None, name="erAnal"):
        out = MatStruct(groupName="G1", saveName=name, scanNum=np.array([scans], dtype=float),
                        tseriesFile=_cell(*["tseries-%s.nii" % "abc"[s - 1] for s in scans]))
        if record is not None:
            out.mrpytoolsStatistics = record
        if version is not None:
            out.mrpytoolsStatisticsVersion = float(version)
        return out

    w = rc.statistics_merge_warning
    assert w(p([1]), p([2])) == ""                                   # MATLAB's analyses
    assert w(p([1]), p([2], "matlab", 2)) == ""                      # computed alike
    assert w(p([1], "matlab"), p([2], "matlab", 2)) == ""
    assert w(p([1], "corrected", 2), p([2], "corrected", 2)) == ""
    assert w(p([1], "corrected"), p([1], "corrected", 2)) == ""      # every saved scan replaced
    text = w(p([1, 3], "corrected"), p([2], "corrected", 2))
    assert text.startswith("(saveAnalysis) Merging into the saved analysis erAnal, computed with "
                           "the statistics 'corrected' without a version")
    assert "'corrected', version 2" in text and "(scans 1, 3)" in text
    text = w(p([1]), p([2], "corrected", 2))
    assert "no mrpytoolsStatistics record" in text and "(scan 1)" in text
    assert "'matlab' (MATLAB's model" in w(p([1], "matlab", 2), p([2], "corrected", 2))
    # only an analysis' params (a scan list): Combine/Transform's overlay params carry a record
    # of the same name (which arithmetic made the values) and no scans -- nothing said
    assert w(MatStruct(), p([2], "corrected", 2)) == ""
    combine = MatStruct(combineFunction="Add", mrpytoolsStatistics="corrected")
    assert w(combine, MatStruct(combineFunction="Add", mrpytoolsStatistics="matlab")) == ""
    assert w(MatStruct(combine, scanNum=np.array([[1.0]])),
             MatStruct(combine, scanNum=np.array([[2.0]]), mrpytoolsStatistics="matlab")) == ""
    # defaultMergeParams says it, and merges as before
    merged, _ = rc.default_merge_params("G1", p([1], "corrected"), p([2], "corrected", 2))
    assert len(said) == 1 and said[0].startswith("(saveAnalysis) Merging")
    assert merged.mrpytoolsStatistics == "corrected" and merged.mrpytoolsStatisticsVersion == 2.0
    assert np.ravel(merged.scanNum).tolist() == [2.0, 1.0]
    rc.default_merge_params("G1", p([1]), p([2]))
    rc.default_merge_params("G1", _cell(None), _cell(1.0))           # (overlay params: cells)
    assert len(said) == 1
