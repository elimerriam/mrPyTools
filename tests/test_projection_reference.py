"""Compare Concatenate's projectOutMeanVector, mrDispOverlay and projectOutMeanVectorPlot with
MATLAB: validation/projection_check.m (suite 'projection' of tests/_reference.py; the tests skip
while validation/reference_projection.mat is missing). A part MATLAB could not run is skipped
with its error message.

A. eventRelatedDetrend (both forms, a row) and projectOutMeanVector's matrix mode on the inputs
   the reference keeps: every field to 1e-10.
B. The script's session rebuilt here from the series and ROIs it keeps (the same files, mrInit),
   the same concatenations in the same order, compared case by case: the concatenated series (to
   float32 precision: both write float32), concatInfo (runTransition, projection{n}: sourceName
   and sourceMeanVector), the saved params, projectionAnal.mat (overlay names, maps, range, clip,
   colormap, colormapType, interrogator, params.scanNum; d's runs). MATLAB's errors are
   reproduced with ``matlab=True`` -- the warped concatenation (tgt's voxels in scan 4's own
   grid), the concatenations of concatenations -- and the fixed results differ where
   docs/differences.md says. The dialogs: the two lists' titles and entries, the params they
   give, Cancel and OK with nothing ticked. projectOutMeanVector on a concatenation with tgt as
   target and its series passed: MATLAB's write-back is ``matlab=True``'s; read from a Raw scan,
   with and without removeJunk.
C. projectOutMeanVectorPlot's figures: each harvested axes' lines (in the order plotted),
   legend, title, labels and limits against the FigureSpec's panels; MATLAB's errors (mean_r over
   unequal runs, || with a second analysis loaded) with ``matlab=True``."""

import os

import numpy as np
import pytest

from _reference import SUITES, reference
from mrpytools.analysis import projection as P
from mrpytools.analysis.concat import concat_tseries
from mrpytools.analysis.signalproc import event_related_detrend
from mrpytools.core.mlr import mlr, open_session
from mrpytools.core.mrinit import mr_init
from mrpytools.core.validate import isroi
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.io import matfile, nifti
from mrpytools.io.matfile import MatStruct, MatStructArray, is_empty
from mrpytools.io.session import load_analysis_file
from mrpytools.io.tseries import load_tseries
from mrpytools.mlab import cell_items, cell_row
from mrpytools.plot.projectionplot import project_out_mean_vector_plot

pytestmark = pytest.mark.matlab_reference("projection")


@pytest.fixture(scope="module")
def ref():
    if "projection" not in SUITES:
        pytest.skip("suite 'projection' not registered in tests/_reference.py yet")
    return reference("projection")


def _part(part, label):
    if not is_empty(part.get("error")) and str(part.error):
        pytest.skip(f"MATLAB could not run part {label}: {part.error}")
    return part


def _cells(x):
    if x is None or (not isinstance(x, (list, tuple, MatStructArray)) and is_empty(x)):
        return []
    if isinstance(x, MatStructArray):
        return list(x)
    if isinstance(x, (list, tuple)):
        return list(x)
    if isinstance(x, np.ndarray) and x.dtype == object:
        return cell_items(x)
    return [x]


def _text(x):
    """A MATLAB text as one str: a char row as it is; a char matrix (several rows, space padded)
    or a cell of texts a line per row or cell; anything else str()."""
    if x is None or (not isinstance(x, str) and is_empty(x)):
        return ""
    if isinstance(x, str):
        return x
    if isinstance(x, np.ndarray) and x.dtype.kind in "US":
        if x.ndim == 2 and x.dtype.itemsize == np.dtype((x.dtype.kind, 1)).itemsize:
            return "\n".join("".join(row).rstrip(" ") for row in x)
        return "\n".join(str(t) for t in x.ravel(order="F"))
    if isinstance(x, (list, tuple, MatStructArray)) or \
            (isinstance(x, np.ndarray) and x.dtype == object):
        return "\n".join(_text(t) for t in _cells(x))
    return str(x)


def _err(x) -> str:
    return _text(x.get("error")) if isinstance(x, MatStruct) else ""


def _close(got, want, rtol=1e-9, atol=1e-12, err_msg=""):
    np.testing.assert_allclose(np.asarray(got, dtype=float), np.asarray(want, dtype=float),
                               rtol=rtol, atol=atol, err_msg=err_msg)


# ----------------------------------------------------------------------------------------- A
def test_detrend_and_matrix_mode(ref):
    a = _part(ref.matrix, "A")
    x = np.asarray(a.detrendInput, dtype=float)
    _close(event_related_detrend(x), a.detrend0, atol=1e-12)
    _close(event_related_detrend(x, True), a.detrend1, atol=1e-12)
    _close(event_related_detrend(x[:, 0], True), np.ravel(a.detrendRow), atol=1e-12)
    for key, src in (("single", a.noise), ("multi", a.multiSource)):
        want = a[key]
        p, ts = P.project_out_mean_vector(None, np.asarray(src, dtype=float),
                                          np.asarray(a.signal, dtype=float))
        assert ts is None and p.name == want.name and p.sourceName == want.sourceName
        assert p.n == want.n
        for f in ("projectionMagnitude", "r", "reconProjectionMagnitude", "sourceMeanVector",
                  "tSeries"):
            _close(p[f], want[f], rtol=1e-10, atol=1e-10, err_msg=f"{key} {f}")
        if key == "single":
            assert p.notes == want.notes


# ----------------------------------------------------------------------------------------- B
def _build(ref, root, monkeypatch):
    """The script's session: its four series written as it wrote them, mrInit with 2 junk
    frames, the three ROIs in scan 1's voxels. Returns the view (on Raw)."""
    b = ref.session
    ts = os.path.join(root, "Raw", "TSeries")
    os.makedirs(ts)
    raws = _cells(b.raw)
    xform = np.asarray(b.xform, dtype=float)
    shift = np.ravel(np.asarray(b.scan4Shift, dtype=float))
    for s, data in enumerate(raws, 1):
        pd = np.ones((8, 1))
        pd[1:4, 0] = np.diag(xform)[:3]
        pd[4, 0] = 1.5
        sform = xform.copy()
        if s == 4:
            sform[:3, 3] += shift
        h = MatStruct(pixdim=pd, xyzt_units=10.0, qform44=xform, qform_code=1.0, sform44=sform,
                      sform_code=1.0)
        nifti.write_nifti(os.path.join(ts, f"run{s:02d}.nii"), np.asarray(data, np.float32), h,
                          "float32")
    monkeypatch.setattr(mlr, "warn", lambda m: None)
    sp, gp = mr_init(home_dir=root, just_get_params=True, default_params=True)
    junk = float(np.ravel(b.junk)[0])
    totals = [float(t) for t in np.ravel(b.totals)]
    gp.update(junkFrames=[junk] * 4, nFrames=[t - junk for t in totals])
    mr_init(sp, gp, home_dir=root)
    open_session(root)
    v = new_view()
    view_set(v, "curGroup", "Raw")
    for name, coords in zip(_cells(b.roiNames), _cells(b.roiCoords)):
        c = np.asarray(coords, dtype=float)
        roi = isroi(MatStruct(name=str(name), coords=np.vstack([c, np.ones(c.shape[1])]),
                              xform=np.asarray(view_get(v, "scanXform", 1), float),
                              voxelSize=np.asarray(view_get(v, "scanVoxelSize", 1),
                                                   float).reshape(1, 3),
                              sformCode=1.0, color="red"))[1]
        view_set(v, "newROI", roi)
    return v


def _params(v, group, scans, new_group, source, target, **changes):
    """projection_check's defaultConcatParams + setProjection."""
    view_set(v, "curGroup", view_get(v, "groupNum", group))
    p = concat_tseries(v, just_get_params=True, default_params=True, scan_list=scans)
    p.warp = 0
    p.newGroupName = new_group
    p.projectOutMeanVector = 1
    p.projectOutMeanVectorParams = MatStruct(
        sourceROI=None if source is None else cell_row(list(source)),
        targetROI=None if target is None else cell_row(list(target)))
    for k, val in changes.items():
        p[k] = val
    return p


def _record(v, group):
    """What the script's recordConcat records, read from the port's session."""
    g = view_get(v, "groupNum", group)
    out = dict(groupExists=not is_empty(g))
    if is_empty(g):
        return out
    n = int(view_get(v, "nScans", g) or 0)
    out["nScans"] = n
    if n == 0:
        return out
    out["data"] = np.asarray(load_tseries(v, n, None, None, None, None, "double", g))
    mat = os.path.splitext(view_get(v, "tseriesPath", n, g))[0] + ".mat"
    out["hasMat"] = os.path.isfile(mat)
    if out["hasMat"]:
        x = matfile.loadmat(mat)
        out["concatInfo"], out["savedParams"] = x["concatInfo"], x["params"]
    f = os.path.join(mlr.home_dir, group, "projectionAnal", "projectionAnal.mat")
    out["hasProjectionAnal"] = os.path.isfile(f)
    if out["hasProjectionAnal"]:
        out["projectionAnal"] = matfile.loadmat(f)["projectionAnal"]
    return out


def _run(v, p, matlab=False):
    try:
        concat_tseries(v, p, matlab=matlab)
        return ""
    except (ValueError, RuntimeError, IndexError) as e:
        return str(e)


def _run_cases(ref, root, monkeypatch, *, matlab_for=()):
    """The script's section B in its order; ``matlab_for``: the cases run with matlab=True."""
    v = _build(ref, root, monkeypatch)
    got = {}

    def case(label, p):
        err = _run(v, p, matlab=label in matlab_for)
        got[label] = dict(_record(v, p.newGroupName), error=err)

    case("wholeWhole", _params(v, "Raw", [1, 2, 3], "CatWhole", None, None))
    case("roiSource", _params(v, "Raw", [1, 2], "CatSrc", ["src"], None))
    case("roiTarget", _params(v, "Raw", [1, 3], "CatTgt", None, ["tgt"]))
    case("combined", _params(v, "Raw", [2], "CatComb", ["src", "extra"], ["tgt"]))
    p = _params(v, "Raw", [1, 2], "CatSrc2", ["src"], None)
    view_set(v, "curGroup", view_get(v, "groupNum", "CatWhole"))
    view_set(v, "curScan", 1)
    case("otherCurrentScan", p)
    case("warp", _params(v, "Raw", [1, 4], "CatWarp", None, ["tgt"], warp=1, warpBaseScan=1.0,
                         warpInterpMethod="linear"))
    case("noFilter", _params(v, "Raw", [1, 2], "CatRaw", None, None, filterType="None",
                             percentSignal=0))
    cat_tgt = view_get(v, "groupNum", "CatTgt")
    view_set(v, "curGroup", cat_tgt)
    view_set(v, "newAnalysis", load_analysis_file(os.path.join(
        mlr.home_dir, "CatTgt", "projectionAnal", "projectionAnal.mat")))
    view_set(v, "curGroup", view_get(v, "groupNum", "Raw"))
    p = _params(v, "Raw", [2], "CatTgt", ["src"], ["tgt"])
    view_set(v, "curGroup", view_get(v, "groupNum", "Raw"))
    case("merge", p)
    view_set(v, "curGroup", cat_tgt)
    got["merge"]["reloaded"] = view_get(v, "analysis", view_get(v, "analysisNum",
                                                                 "projectionAnal"))
    case("concatEqual", _params(v, "CatTgt", [1], "Twice", None, None))
    case("concatUnequal", _params(v, "CatWhole", [1], "Twice2", None, None))
    case("concatEqualRoi", _params(v, "CatTgt", [1], "Twice3", ["src"], ["tgt"]))
    return v, got


def _compare_concat(want, got, label, *, data_rtol=1e-6):
    assert bool(want.groupExists) == got["groupExists"], label
    if not got["groupExists"]:
        return
    assert int(want.nScans) == got["nScans"], label
    if got["nScans"] == 0:
        return
    _close(got["data"], want.data, rtol=data_rtol, atol=1e-6 * np.nanmax(np.abs(want.data)),
           err_msg=f"{label} data")
    assert bool(want.hasMat) == got["hasMat"], label
    if got["hasMat"]:
        wc, gc = want.concatInfo, got["concatInfo"]
        _close(gc.runTransition, wc.runTransition, err_msg=label)
        assert str(gc.filterType) == str(wc.filterType)
        wp, gp = _cells(wc.get("projection")), _cells(gc.get("projection"))
        assert len(wp) == len(gp), label
        for k, (a, b) in enumerate(zip(wp, gp)):
            assert str(a.sourceName) == str(b.sourceName), (label, k)
            _close(np.ravel(b.sourceMeanVector), np.ravel(a.sourceMeanVector), atol=1e-10,
                   err_msg=f"{label} run {k + 1} sourceMeanVector")
            assert np.shape(b.sourceMeanVector) == np.shape(a.sourceMeanVector)
        for a, b in zip(_cells(wc.get("hipassfilter")), _cells(gc.get("hipassfilter"))):
            _close(np.ravel(b), np.ravel(a), atol=1e-12)
        sp_w, sp_g = want.savedParams, got["savedParams"]
        assert float(sp_g.projectOutMeanVector) == float(sp_w.projectOutMeanVector)
        for f in ("sourceROI", "targetROI"):
            assert [str(x) for x in _cells(sp_g.projectOutMeanVectorParams[f])] == \
                [str(x) for x in _cells(sp_w.projectOutMeanVectorParams[f])], (label, f)
    assert bool(want.hasProjectionAnal) == got["hasProjectionAnal"], label
    if got["hasProjectionAnal"]:
        _compare_analysis(want.projectionAnal, got["projectionAnal"], label)


def _compare_analysis(wa, ga, label, *, same_group=True):
    assert str(ga.name) == str(wa.name) and str(ga.type) == str(wa.type)
    assert str(ga.function) == str(wa.function)
    if same_group:
        assert str(ga.groupName) == str(wa.groupName)
    wo, go = list(wa.overlays), list(ga.overlays)
    assert [str(o.name) for o in go] == [str(o.name) for o in wo], label
    for a, b in zip(wo, go):
        for f in ("range", "clip", "colormap"):
            _close(b[f], a[f], err_msg=f"{label} {a.name} {f}")
        for f in ("colormapType", "interrogator", "reconcileFunction") + \
                (("groupName",) if same_group else ()):
            assert str(b[f]) == str(a[f]), (label, a.name, f)
        _close(np.ravel(b.params.scanNum), np.ravel(a.params.scanNum))
        wd, gd = _cells(a.data), _cells(b.data)
        assert len(wd) == len(gd), (label, a.name)
        for k, (x, y) in enumerate(zip(wd, gd)):
            assert is_empty(x) == is_empty(y), (label, a.name, k)
            if not is_empty(x):
                _close(y, x, rtol=1e-8, atol=1e-10, err_msg=f"{label} {a.name} scan {k + 1}")
    wd, gd = _cells(wa.get("d")), _cells(ga.get("d"))
    assert len(wd) == len(gd), label
    for k, (x, y) in enumerate(zip(wd, gd)):
        wr, gr = _cells(x), _cells(y)
        assert len(wr) == len(gr), (label, k)
        for j, (rw, rg) in enumerate(zip(wr, gr)):
            assert list(rg.fieldnames) == list(rw.fieldnames), (label, k, j)
            assert str(rg.sourceName) == str(rw.sourceName)
            np.testing.assert_array_equal(np.ravel(rg.linearCoords), np.ravel(rw.linearCoords))
            _close(rg.reconProjectionMagnitude, rw.reconProjectionMagnitude, rtol=1e-8,
                   atol=1e-10, err_msg=f"{label} d {k + 1} run {j + 1}")
            _close(np.ravel(rg.sourceMeanVector), np.ravel(rw.sourceMeanVector), atol=1e-10)


SAME = ("wholeWhole", "roiSource", "roiTarget", "combined", "otherCurrentScan", "noFilter",
        "merge")


@pytest.mark.parametrize("label", SAME)
def test_concatenations_as_matlabs(ref, tmp_path, monkeypatch, label):
    cases = _part(ref.session, "B").cases
    want = cases[label]
    if _err(want):
        pytest.skip(f"MATLAB failed case {label}: {_err(want)}")
    _, got = _run_cases(ref, str(tmp_path / "s"), monkeypatch)
    assert got[label]["error"] == ""
    _compare_concat(want, got[label], label)
    if label == "merge":
        titles = [_text(t) for t in _cells(want.dialogTitles)]
        assert "projectionAnal.mat already exists" in titles
        assert str(want.viewGroupAfter) == "Raw"
        assert bool(want.reloaded.loaded)
        _compare_analysis(want.reloaded.analysis, got["merge"]["reloaded"], "reloaded")


def test_the_view_s_current_scan_does_not_matter(ref):
    """concatTSeries.m:230/235 set the view to each scan concatenated: the case started from a
    concatenation's scan gives MATLAB the same as the one started from Raw."""
    cases = _part(ref.session, "B").cases
    a, b = cases.roiSource, cases.otherCurrentScan
    if _err(a) or _err(b):
        pytest.skip("MATLAB failed one of the two cases")
    np.testing.assert_array_equal(a.data, b.data)
    _compare_analysis(a.projectionAnal, b.projectionAnal, "other current scan", same_group=False)


def test_warped_concatenation(ref, tmp_path, monkeypatch):
    """MATLAB takes tgt's voxels in scan 4's own grid (matlab=True gives its numbers); fixed,
    the warp base scan's: run 2's linearCoords differ."""
    cases = _part(ref.session, "B").cases
    want = cases.warp
    if _err(want):
        pytest.skip(f"MATLAB failed the warped case: {_err(want)}")
    _, got = _run_cases(ref, str(tmp_path / "m"), monkeypatch, matlab_for=("warp",))
    _compare_concat(want, got["warp"], "warp (matlab=True)")
    mlr.reset()
    _, fixed = _run_cases(ref, str(tmp_path / "f"), monkeypatch)
    runs_w = _cells(_cells(want.projectionAnal.d)[0])
    runs_f = _cells(_cells(fixed["warp"]["projectionAnal"].d)[0])
    np.testing.assert_array_equal(np.ravel(runs_f[0].linearCoords), np.ravel(runs_w[0].linearCoords))
    assert not np.array_equal(np.ravel(runs_f[1].linearCoords), np.ravel(runs_w[1].linearCoords))
    np.testing.assert_array_equal(np.ravel(runs_f[1].linearCoords), np.ravel(runs_f[0].linearCoords))


def test_concatenations_of_concatenations(ref, tmp_path, monkeypatch):
    """MATLAB fails: two equal runs at the overlays (concatTSeries.m:447: the scan written, no
    concatInfo), unequal runs at projectOutMeanVector.m:199 (no scan); matlab=True fails alike.
    With src out of tgt (concatEqualRoi) the series MATLAB writes before failing has run 1's
    projected frames in run 2's place at tgt's voxels (the write-back, :193-196). Fixed: one run
    per scan."""
    cases = _part(ref.session, "B").cases
    eq, uneq = cases.concatEqual, cases.concatUnequal
    assert "different number of elements" in _err(eq)
    assert "1-by-20" in _err(uneq) and "1-by-24" in _err(uneq)
    labels = ["concatEqual", "concatUnequal"]
    want = {"concatEqual": eq, "concatUnequal": uneq}
    eqr = cases.get("concatEqualRoi")
    if eqr is not None:                       # (a reference made before 2026-11-29's case 10b)
        assert "different number of elements" in _err(eqr)
        labels.append("concatEqualRoi")
        want["concatEqualRoi"] = eqr
        names = [str(n) for n in _cells(ref.session.roiNames)]
        tgt = np.asarray(_cells(ref.session.roiCoords)[names.index("tgt")], dtype=int) - 1
        d = np.asarray(eqr.data, dtype=float)
        np.testing.assert_array_equal(d[tgt[0], tgt[1], tgt[2], 20:],
                                      d[tgt[0], tgt[1], tgt[2], :20])
    _, got = _run_cases(ref, str(tmp_path / "m"), monkeypatch, matlab_for=tuple(labels))
    assert "different number of elements" in got["concatEqual"]["error"]
    assert "1-by-20" in got["concatUnequal"]["error"]
    for label in labels:
        g, w = got[label], want[label]
        if label == "concatEqualRoi":
            assert "different number of elements" in g["error"]
        assert g["groupExists"] == bool(w.groupExists)
        assert g["nScans"] == int(w.nScans), label
        if g["nScans"]:
            assert not g["hasMat"] and not bool(w.hasMat)
            _close(g["data"], w.data, rtol=1e-6, atol=1e-6 * np.nanmax(np.abs(w.data)))
    mlr.reset()
    _, fixed = _run_cases(ref, str(tmp_path / "f"), monkeypatch)
    for label in labels:
        assert fixed[label]["error"] == "" and fixed[label]["hasMat"]
        assert len(_cells(fixed[label]["concatInfo"].projection)) == 1


def test_dialogs(ref, tmp_path, monkeypatch, headless_ui):
    """The checkbox, the scans, then the two buttondlg lists: their titles and entries (nothing
    ticked), the params they give; Cancel, and OK with nothing ticked, end the command."""
    cases = _part(ref.session, "B").cases
    want = cases.dialogs
    if _err(want):
        pytest.skip(f"MATLAB failed the dialogs case: {_err(want)}")
    v = _build(ref, str(tmp_path / "s"), monkeypatch)
    seen = []

    def run(replies, group):
        queue = list(replies)
        monkeypatch.setattr(mlr, "params_dialog", lambda t, i, d=None, **k: dict(
            d, projectOutMeanVector=1, newGroupName=group, warp=0))
        def select(title, items, pre=None, **k):
            if title == "Select Scans":         # the scans' selectInList (MATLAB's stand-in)
                return [1, 2]
            seen.append((title, list(items), list(pre or [])))      # (buttondlg's lists)
            return queue.pop(0)
        monkeypatch.setattr(headless_ui, "select_from_list", select)
        view_set(v, "curGroup", view_get(v, "groupNum", "Raw"))
        return concat_tseries(v)
    assert run([[2], [1]], "CatDlg") is not None
    calls = _cells(want.buttonCalls)
    assert [(_text(c.headerStr), [_text(o) for o in _cells(c.optionStr)],
             [float(x) for x in np.ravel(c.defaultValue)]) for c in calls] == \
        [(t, items, [0.0] * len(items)) for t, items, _ in seen]
    assert all(pre == [] for _, _, pre in seen)
    got = _record(v, "CatDlg")
    _compare_concat(want, got, "dialogs")
    for label, replies, group in (("dialogCancel", [None], "CatCancel"),
                                  ("dialogNothing", [[1], []], "CatNothing")):
        w = cases[label]
        assert run(replies, group) is None
        assert not bool(w.groupExists) and view_get(v, "groupNum", group) is None
        assert len(_cells(w.buttonCalls)) == len(replies)


def test_standalone_write_back_and_reading_from_the_view(ref, tmp_path, monkeypatch):
    """projectOutMeanVector on CatTgt's first scan (two runs), tgt as target, its series passed:
    MATLAB's write-back copies run 1's frames into run 2 at tgt's voxels -- matlab=True; the
    numbers of the projection itself agree either way. Read from Raw's scan 1 (2 junk frames in
    the file): frames 1 to nFrames projected; removeJunk: the frames after the junk ones."""
    s = _part(ref.session, "B").standalone
    if _err(s):
        pytest.skip(f"MATLAB could not run the standalone case: {_err(s)}")
    v, _ = _run_cases(ref, str(tmp_path / "s"), monkeypatch)
    g = view_get(v, "groupNum", "CatTgt")
    data = np.asarray(s.input, dtype=float)
    roi, out = P.project_out_mean_vector(v, ["src"], ["tgt"], data, scan=1, group=g, matlab=True)
    for f in ("projectionMagnitude", "r", "reconProjectionMagnitude", "sourceMeanVector"):
        _close(roi[f], s.two[f], rtol=1e-9, atol=1e-10, err_msg=f)
    np.testing.assert_array_equal(np.ravel(roi.linearCoords), np.ravel(s.two.linearCoords))
    assert roi.tSeries is None and bool(s.twoTSeriesEmpty)
    _close(out, s.out, rtol=1e-10, atol=1e-8)
    fixed_roi, fixed = P.project_out_mean_vector(v, ["src"], ["tgt"], data, scan=1, group=g)
    sc = np.asarray(roi.scanCoords, dtype=int) - 1
    run2 = fixed[sc[0], sc[1], sc[2], 20:]
    assert not np.allclose(run2, np.asarray(s.out)[sc[0], sc[1], sc[2], 20:])
    one, _ = P.project_out_mean_vector(v, ["src"], ["tgt"], data, scan=1, group=g, nargout=1)
    _close(one.tSeries, s.one.tSeries, rtol=1e-10, atol=1e-8)
    _close(run2, np.asarray(s.one.tSeries)[:, 20:], rtol=1e-10, atol=1e-8)
    fv = _part(ref.session, "B").fromView
    if _err(fv):
        pytest.skip(f"MATLAB could not read from the view: {_err(fv)}")
    raw = view_get(v, "groupNum", "Raw")
    for key, junk in (("plain", False), ("removeJunk", True)):
        r, _ = P.project_out_mean_vector(v, "src", "tgt", scan=1, group=raw, nargout=1,
                                         remove_junk=junk)
        _close(r.tSeries, fv[key].tSeries, rtol=1e-10, atol=1e-9, err_msg=key)
        _close(r.r, fv[key].r, rtol=1e-9, err_msg=key)
        _close(r.scanCoords, fv[key].scanCoords)


# ----------------------------------------------------------------------------------------- C
def _figure_axes(case):
    return [a for a in _cells(case.figure.axes)]


def _compare_figure(case, spec, label):
    axes = _figure_axes(case)
    panels = spec.panels
    assert len(axes) == len(panels), label
    for k, (a, p) in enumerate(zip(axes, panels)):
        lines = _cells(a.lines)
        assert len(lines) == len(p.traces), (label, k)
        for ln, tr in zip(lines, p.traces):
            _close(tr.x, np.ravel(ln.x), err_msg=f"{label} panel {k + 1} x")
            _close(tr.y, np.ravel(ln.y), rtol=1e-7, atol=1e-9, err_msg=f"{label} panel {k + 1}")
            _close(tr.color, np.ravel(ln.color))
        assert _text(a.title) == p.title, (label, k)
        assert _text(a.xlabel) == p.xlabel and _text(a.ylabel) == p.ylabel, (label, k)
        # (the legend as the script records it, cellstr of its String, has no trailing blanks;
        # the port's labels keep the one sprintf('tSeries %s',name) leaves for an empty name)
        assert [_text(x) for x in _cells(a.legend)] == \
            ([t.label.rstrip(" ") for t in p.traces] if p.legend else []), (label, k)
        if k == 0:                                              # axis tight
            _close(np.ravel(a.xlim), [p.traces[0].x[0], p.traces[0].x[-1]])
            _close(np.ravel(a.ylim), p.ylim, rtol=1e-7, atol=1e-9)
        else:
            _close(np.ravel(a.xlim), p.xlim)


def test_interrogator_figures(ref, tmp_path, monkeypatch, headless_ui):
    pc = _part(ref.plot, "C")
    v, _ = _run_cases(ref, str(tmp_path / "s"), monkeypatch)
    loaded = set()
    second = None
    for case in _cells(pc.cases):
        group, name, scan = str(case.group), str(case.overlayName), int(case.scan)
        x, y, s = (int(c) for c in np.ravel(case.voxel))
        g = view_get(v, "groupNum", group)
        view_set(v, "curGroup", g)
        if group not in loaded:
            view_set(v, "newAnalysis", load_analysis_file(os.path.join(
                mlr.home_dir, group, "projectionAnal", "projectionAnal.mat")))
            loaded.add(group)
        if float(np.ravel(case.secondAnalysis)[0]) and second is None:
            from mrpytools.edit.objects import new_analysis
            new_analysis(v, "other")
            second = True
        view_set(v, "curAnalysis", view_get(v, "analysisNum", "projectionAnal"))
        view_set(v, "curScan", scan)
        names = view_get(v, "overlayNames")
        o = names.index(name) + 1
        view_set(v, "curOverlay", o)
        label = f"{group} {name} scan {scan} voxel {(x, y, s)}"
        if _err(case):
            with pytest.raises(ValueError):
                project_out_mean_vector_plot(v, o, scan, x, y, s, matlab=True)
            fixed = project_out_mean_vector_plot(v, o, scan, x, y, s)
            if name == "mean_r":                              # unequal runs
                assert fixed is None
            else:                                             # the || (fixed: drawn)
                assert fixed is not None and float(np.ravel(case.secondAnalysis)[0])
            continue
        spec = project_out_mean_vector_plot(v, o, scan, x, y, s, matlab=True)
        _compare_figure(case, spec, label)
        same = project_out_mean_vector_plot(v, o, scan, x, y, s)
        assert [p.title for p in same.panels] == [p.title for p in spec.panels]
