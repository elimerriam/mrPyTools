"""Compare mrpytools' port of pRFv2's application side with MATLAB: validation/prf_check.m (suite
'prf' of tests/_reference.py; the tests skip while validation/reference_prf.mat is missing or the
suite is not registered). A part MATLAB could not run FAILS the test with MATLAB's error -- but
the errors MATLAB is known to make, which the tests check as such: the redraw of the bar
stimfiles (no stimulus.backgroundType: the port's ``matlab=True`` raises the same) and the
restriction to a base that is not loaded (an index error; the port says so and finds no voxels).

A. The stimulus images of Raw scans 1-8: MATLAB's saved pRFStimImage (checksums) against the
   port's reading of the same file -- identical --; the image MATLAB draws again now (mgl 3:
   ``renderer='metal'``, with the mgl parameters MATLAB drew with): t, x, y bit for bit, the
   class (stim.im takes its first image's), every wedge and ring run compared and within 0.1 %
   of its pixels; the bar runs' redraw MATLAB cannot make (no stimulus.backgroundType) raises the
   same in ``matlab=True``. The stim cell of Raw scan 1 and Concatenation scan 1 (pRFFit's first
   call): per run the checksums of the images getStim gives (flipped in y by default), t, x, y;
   concatInfo.
B. pRFGUI's dialogs: the rows of 'Set pRF parameters' (names, defaults, options), the params it
   returns (fields and order, pRFFit's), 'pRFFitParamsOnly', the read-only display's rows, and
   with pRFNext's analysis loaded the 'Continue existing analysis?' dialog listing it.
C. pRF on the ROI of the six voxels MATLAB chose (Raw scan 1, Concatenation scan 1), run here on
   the real session read only (``save=False``, saveStimImage and recomputeStimImage off,
   save_analysis made to raise): linearCoords exactly, d's fields, the overlays' values at the
   voxels, params and r within the fits' tolerance, the canonical model; the view's ROIs after
   the run (the port leaves no block ROI; MATLAB's -- recorded -- only block ROIs if any) and
   saveAnalysis' request.
D. pRFPlot's figure for the first voxel: the titles, the time series and model lines, and -- with
   MATLAB's own fitted parameters for that voxel -- the RF image and the five stimulus images,
   drawn with matlab=True (MATLAB's flipud in axis ij: its axes' YDir 'reverse' recorded, the y
   labels upside down); the default's images, unflipped with ydir 'normal', are the same
   pictures on the screen.
E. getVoxelRestriction's 'Base: ...' restrictions on Raw scan 1: the session's surface base, a
   flat made from it as the script makes it, both ('Base: ALL'), computedVoxels: the voxels
   exactly as MATLAB's transcription of pRF.m found them."""

import os
import re

import numpy as np
import pytest

from _example_data import linked_stimfile
from _reference import active_suites, reference
from mrpytools.analysis.prf import driver as D
from mrpytools.analysis.prf import gui as G
from mrpytools.analysis.prf import stimulus as S
from mrpytools.core.mlr import close_session, open_session
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.io.matfile import MatStruct, is_empty, loadmat
from mrpytools.mlab import as_cell_items

pytestmark = pytest.mark.matlab_reference("prf")

#: the wedge and ring runs, which MATLAB can draw again (their pixels compared): Raw scans 1-4,
#: whose stimfiles the session's mrSession.mat links (:func:`_drawn_runs`)
DRAWN_SCANS = (1, 2, 3, 4)
#: MATLAB's redraw of an image may differ from mgl 3's model in this share of its pixels at most
REDRAW_TOLERANCE = 1e-3
#: an RF centre this far from the screen's centre (deg; the screen is 28.6 x 16.2 deg) meets the
#: stimulus with its tail only: the objective is flat there (moving the RF out and widening it
#: changes the correlation by rounding), so the fit's parameters are where fminsearch's path
#: stopped, not a minimum, and its model is ~1e-14 -- below pinv's tolerance beside the ones
#: column of scaleAndOffset, which then decides by rounding whether r2 is NaN. (Raw voxel
#: [65 25 14]: MATLAB's end at 185 deg eccentricity, its singular value 0.5 % above pinv's
#: tolerance -- r2 0.83 --, the sandbox's at 189 deg, below it -- r2 NaN --, both at -corr
#: -0.91106.) test_prf_fit_reference.py's _far, the same rule.
FAR_DEG = 30.0
#: the overlays and r of a fit at MATLAB's: the fits' tolerance
FIT_RTOL = FIT_ATOL = 1e-3


def _far(params) -> bool:
    p = np.ravel(np.asarray(params, dtype=float))
    return bool(np.hypot(p[0], p[1]) > FAR_DEG)


def _drawn_runs(prf_session_dir) -> set:
    """The names of the wedge and ring runs' stimfiles (:data:`DRAWN_SCANS`), as the session's
    mrSession.mat links them (the session's Etc also holds another date's stimfiles with the
    same numbers)."""
    return {os.path.basename(linked_stimfile(prf_session_dir, scan)) for scan in DRAWN_SCANS}


@pytest.fixture(scope="module")
def ref():
    if "prf" not in active_suites():
        pytest.skip("suite 'prf' not registered in tests/_reference.py yet")
    return reference("prf")


@pytest.fixture(autouse=True)
def _clean():
    S.clear_stim_cache()
    yield
    S.clear_stim_cache()
    close_session()


@pytest.fixture(autouse=True)
def _matlab_stim_grid(monkeypatch):
    """MATLAB's stimulus grid -- x / y from edge to edge, as pRFGetStimImageFromStimfile.m makes
    them -- for every comparison here: since 2026-12-08 the port puts them at the centres of the
    drawn pixels by default (stimulus.MATLAB_STIM_COORDINATES; the user's decision), which moves
    every fitted position and size by (N-1)/N. The module switch, not ``matlab=True``: only the
    grid is MATLAB's, everything else the port's defaults these comparisons were made with
    (the driver's own fixes stay on, as before)."""
    monkeypatch.setattr(S, "MATLAB_STIM_COORDINATES", True)


@pytest.fixture
def no_saving(monkeypatch):
    """The real session is only read: saveAnalysis raises if anything gets that far."""
    from mrpytools.edit import filesave

    def refuse(*args, **kwargs):
        raise AssertionError("save_analysis called on the real session")
    monkeypatch.setattr(filesave, "save_analysis", refuse)


def _cells(x):
    return [] if x is None or (not isinstance(x, (list, np.ndarray)) and is_empty(x)) \
        else list(as_cell_items(x))


def _text(x) -> str:
    """A MATLAB char value (or '' / [] / None) as a str; a cell of them (a title of several
    lines, as pRFPlot's) as its lines joined by newlines."""
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    a = np.asarray(x)
    if a.size == 0:
        return ""
    if a.dtype.kind in "US":
        return "\n".join(str(s).rstrip() for s in a.ravel())
    if a.dtype == object and a.ndim > 0:
        return "\n".join(_text(item).rstrip() for item in a.ravel(order="F"))
    return str(x)


def _fail_on(error, what):
    """A part MATLAB could not run fails the test with MATLAB's error."""
    msg = _text(error)
    if msg:
        pytest.fail(f"MATLAB's {what} failed in prf_check: {msg}", pytrace=False)


def _checksums(im):
    im = np.asarray(im, dtype=float)
    w = np.arange(1, im.size + 1, dtype=float).reshape(im.shape, order="F")
    return (float(im.sum()), float(np.sum(im.ravel(order="F") * np.mod(w.ravel(order="F"),
                                                                          9973))),
            np.squeeze(im.sum(axis=(0, 1))))


def _open(prf_session_dir, group):
    open_session(prf_session_dir)
    v = new_view()
    view_set(v, "curGroup", group)
    return v


def _visual_angle(params):
    """The mgl parameters MATLAB drew with (mglGetParam after the draw), as
    visual_angle_coordinates' keywords; mgl's defaults for those it did not record."""
    if params is None:
        return None
    out = {}
    for key, name in (("calib_proportion", "visualAngleCalibProportion"),
                      ("square_pixels", "visualAngleSquarePixels"),
                      ("scale", "visualAngleScale")):
        val = params.get(name) if isinstance(params, MatStruct) else None
        if val is not None and np.size(val):
            out[key] = np.ravel(np.asarray(val, dtype=float)).tolist() if key == "scale" \
                else float(np.ravel(np.asarray(val, dtype=float))[0])
    return out or None


# ----------------------------------------------------------------------------------------------
# A
# ----------------------------------------------------------------------------------------------
def test_saved_images_read_as_matlab(ref, prf_session_dir):
    _fail_on(ref.stim.error, "part A")
    runs = _cells(ref.stim.runs)
    assert len(runs) == 8
    for r in runs:
        _fail_on(r.error, "part A, Raw scan %s" % np.ravel(r.scan)[0])
        name = os.path.basename(_text(r.stimfile))
        saved = loadmat(os.path.join(prf_session_dir, "Etc", name),
                        variable_names=["pRFStimImage"])["pRFStimImage"]
        total, weighted, frames = _checksums(saved.im)
        assert total == r.saved.imSum and weighted == r.saved.imWeighted, name
        assert np.array_equal(frames, np.ravel(r.saved.frameSums)), name
        assert np.array_equal(saved.t, r.saved.t) and np.array_equal(saved.x, r.saved.x)
        assert _text(r.saved.imClass) == "single" and saved.im.dtype == np.float32


def test_redraw_against_matlab(ref, prf_session_dir):
    """MATLAB's redraw (today's mgl) against the port's 'metal' renderer -- mgl 3's model --
    drawn with the mgl parameters MATLAB drew with: t, x, y bit for bit, the class as MATLAB's,
    at most REDRAW_TOLERANCE of the pixels differing, every wedge and ring run compared; the bar
    runs MATLAB cannot redraw (no stimulus.backgroundType) raise the same with matlab=True. The
    port's 'opengl' renderer (mgl 2, which made the saved images) is reported beside it.
    prf_check draws scan 1's stimfile once before the runs, thrown away (the first mgl window of
    a MATLAB session grabbed frames of another size on 2026-12-02: that run stopped), and draws
    a run that stopped for another reason once more: its first error is reported, the second
    drawing compared."""
    _fail_on(ref.stim.error, "part A")
    runs = _cells(ref.stim.runs)
    drawn_runs = _drawn_runs(prf_session_dir)
    report, compared = [], []
    warm = ref.stim.get("warmUp")
    if warm is not None and _text(warm.get("redrawError")):
        report.append(("mgl warm-up", "MATLAB: " + _text(warm.redrawError)))
    for r in runs:
        name = os.path.basename(_text(r.stimfile))
        path = os.path.join(prf_session_dir, "Etc", name)
        first = _text(r.get("redrawFirstError"))
        if first:
            report.append((name, "MATLAB's first drawing: " + first))
        err = _text(r.redrawError)
        if err:
            if name in drawn_runs or not ("backgroundType" in err or "backgroundColor" in err):
                pytest.fail(f"MATLAB's redraw of {name} failed: {err}", pytrace=False)
            with pytest.raises(S.StimError, match="background"):
                S.pRFGetStimImageFromStimfile(path, recomputeStimImage=1, yFlip=1, verbose=0,
                                              matlab=True, disp=lambda m: None)
            report.append((name, "MATLAB: " + err))
            continue
        mat = np.asarray(r.redraw.im, dtype=np.float32)
        va = _visual_angle(r.get("mglAfter"))
        metal = S.pRFGetStimImageFromStimfile(path, recomputeStimImage=1, yFlip=1, verbose=0,
                                              renderer="metal", visual_angle=va,
                                              disp=lambda m: None)
        gl = S.pRFGetStimImageFromStimfile(path, recomputeStimImage=1, yFlip=1, verbose=0,
                                           visual_angle=va, disp=lambda m: None)
        assert np.array_equal(metal.t, r.redraw.t) and np.array_equal(metal.x, r.redraw.x)
        assert np.array_equal(metal.y, r.redraw.y)
        assert mat.shape == metal.im.shape
        assert str(metal.im.dtype) == {"single": "float32", "double": "float64"}[
            _text(r.redraw.imClass)], name
        d_metal = int((metal.im != mat).sum())
        d_gl = int((gl.im != mat).sum())
        report.append((name, d_metal, d_gl, mat.size))
        compared.append(name)
        assert d_metal <= REDRAW_TOLERANCE * mat.size, (name, d_metal, d_gl, mat.size)
    print("redraw agreement (run, pixels differing metal, opengl, of):", report)
    assert drawn_runs <= set(compared), report


@pytest.mark.parametrize("group", ["Raw", "Concatenation"])
def test_stim_cell(ref, prf_session_dir, group):
    _fail_on(ref.stim.error, "part A")
    case = ref.stim.stimCell.raw if group == "Raw" else ref.stim.stimCell.concat
    _fail_on(case.error, f"stim cell of {group} scan 1")
    v = _open(prf_session_dir, group)
    g = int(view_get(v, "curGroup"))
    fp = MatStruct(xFlipStimulus=0, yFlipStimulus=0, timeShiftStimulus=0, verbose=0)
    fp.concatInfo = D.first_fit_concat_info(v, 1, g)
    stim = S.get_stim(v, 1, fp)
    runs = _cells(case.runs)
    assert len(stim) == len(runs)
    for s, r in zip(stim, runs):
        total, weighted, frames = _checksums(s.im)
        assert total == r.imSum and weighted == r.imWeighted
        assert np.array_equal(s.t, r.t) and np.array_equal(s.x, r.x) and np.array_equal(s.y, r.y)
        assert str(s.im.dtype) == "float32" and _text(r.imClass) == "single"
    ci = case.concatInfo
    assert float(np.ravel(ci.n)[0]) == float(np.ravel(fp.concatInfo.n)[0])
    assert np.array_equal(np.asarray(ci.runTransition, float).reshape(-1, 2),
                          np.asarray(fp.concatInfo.runTransition, float).reshape(-1, 2))
    assert bool(np.ravel(ci.isConcat)[0]) == bool(fp.concatInfo.isConcat)


# ----------------------------------------------------------------------------------------------
# B
# ----------------------------------------------------------------------------------------------
def _row_names(dialog):
    return [str(_cells(row)[0]) for row in _cells(dialog.rows)]


def test_dialog_rows(ref, prf_session_dir):
    _fail_on(ref.gui.error, "part B")
    case = ref.gui.plain
    _fail_on(case.error, "pRFGUI")
    dialogs = _cells(case.dialogs)
    main = [d for d in dialogs if _text(d.title) == G.DIALOG_TITLE]
    assert main, [_text(d.title) for d in dialogs]
    v = _open(prf_session_dir, "Raw")
    rows = G.top_params_info(v, 1) + G.fit_params_info(v)
    # mrPyTools' own rows -- numWorkers (the worker processes) right after restrict, hrfType (the
    # GLMsingle HRF library or the canonical HRF) right before the HDR's timelag -- are checked
    # in their places and left out; the others are MATLAB's, in its order and with its options
    names = [r[0] for r in rows]
    assert [n for n in names if n in G.PORT_ONLY_ROWS] == list(G.PORT_ONLY_ROWS) == ["numWorkers"]
    assert names.index("numWorkers") == names.index("restrict") + 1
    # (and since 2026-12-04 nestedStart -- the nested Gaussian's start -- right after quickPrefit;
    # since 2026-12-16 crossvalFolds and crossvalFullFit -- the cross-validated mode's -- right
    # after crossval, contingent on it)
    assert [n for n in names if n in G.PORT_ONLY_FIT_ROWS] == list(G.PORT_ONLY_FIT_ROWS) == [
        "nestedStart", "hrfType", "crossvalFolds", "crossvalFullFit"]
    assert names.index("nestedStart") == names.index("quickPrefit") + 1
    assert rows[names.index("nestedStart")] == G.nested_start_row()
    assert names.index("hrfType") == names.index("timelag") - 1
    assert names.index("hrfType") == names.index("dispStimScan") + 1
    hrf_row = rows[names.index("hrfType")]
    assert hrf_row == G.hrf_type_row() and hrf_row[1] == ["canonical", "GLMsingle library"]
    assert names[-3:] == ["crossval", "crossvalFolds", "crossvalFullFit"]
    assert rows[-2:] == G.crossval_rows()
    assert all("contingent=crossval" in r for r in rows[-2:])
    rows = [r for r in rows if r[0] not in G.PORT_ONLY_ROWS + G.PORT_ONLY_FIT_ROWS]
    assert _row_names(main[0]) == [r[0] for r in rows]
    for mrow, prow in zip(_cells(main[0].rows), rows):
        m = _cells(mrow)
        opts_m = sorted(str(x) for x in m[2:] if isinstance(x, str) and "=" in x
                        and not x.startswith("@"))
        opts_p = sorted(str(x) for x in prow[2:] if isinstance(x, str) and "=" in x)
        assert opts_m == opts_p, prow[0]
    # the popups' choices are MATLAB's in its order -- the rfType popup's followed by mrPyTools'
    # own (gui.PORT_ONLY_RF_TYPES: 'gaussian-elliptical' and 'divNorm-neural', MATLAB's pRFv2 has
    # no such models)
    by_m = {str(_cells(r)[0]): _cells(r) for r in _cells(main[0].rows)}
    by_p = {r[0]: r for r in rows}
    matlab_rf = [str(x) for x in _cells(by_m["rfType"][1])]
    assert matlab_rf == G.MATLAB_RF_TYPES
    assert by_p["rfType"][1] == matlab_rf + list(G.PORT_ONLY_RF_TYPES)
    assert list(G.PORT_ONLY_RF_TYPES) == ["gaussian-elliptical", "divNorm-neural"]
    assert by_p["algorithm"][1] == [str(x) for x in _cells(by_m["algorithm"][1])]
    p = case.params
    assert list(p.keys()) == ["groupName", "saveName", "restrict", "paramInfo", "scanNum",
                              "pRFFit"]
    # (MATLAB's params: pRFFit's fields without mrPyTools' own rows)
    assert list(p.pRFFit.keys()) == ["rfType", "paramInfo"] + list(G.MATLAB_FIT_PARAM_NAMES[1:])
    assert G.MATLAB_FIT_PARAM_NAMES == tuple(n for n in G.FIT_PARAM_NAMES
                                             if n not in ("nestedStart", "hrfType",
                                                          "crossvalFolds", "crossvalFullFit"))
    assert np.size(p.pRFFit.paramInfo) == 0


def test_dialog_with_analysis_and_fit_only(ref, prf_session_dir):
    _fail_on(ref.gui.error, "part B")
    case = ref.gui.withAnalysis
    _fail_on(case.error, "pRFGUI with pRFNext's analysis")
    dialogs = _cells(case.dialogs)
    assert _text(dialogs[0].title) == G.CONTINUE_TITLE
    assert _row_names(dialogs[0]) == ["continueAnalysis", "continueWhich", "restrict"]
    which = _cells(_cells(_cells(dialogs[0].rows)[1])[1])
    assert which == ["pRFNext"]          # another plugin's analysis, listed (putOnTopOfList)
    fit_only = ref.gui.fitOnly
    _fail_on(fit_only.error, "pRFGUI('pRFFitParamsOnly=1')")
    # (the port's pRFFitParamsOnly dialog has mrPyTools' hrfType too, before timelag: MATLAB's
    # rows are the others, in its order)
    assert _row_names(_cells(fit_only.dialogs)[0]) == list(G.MATLAB_FIT_PARAM_NAMES)
    fit_rows = [r[0] for r in G.fit_params_info(_open(prf_session_dir, "Raw"))]
    assert fit_rows == list(G.FIT_PARAM_NAMES)
    assert fit_rows.index("hrfType") == fit_rows.index("timelag") - 1
    disp = ref.gui.get("display")
    assert disp is not None, "part B made no display case (pRFGUI's params were not a struct)"
    _fail_on(disp.error, "pRFGUI('params',...)")
    names = _row_names(_cells(disp.dialogs)[0])
    p = G.pRFGUI(v=_open(prf_session_dir, "Raw"), defaultParams=1, scanList=[1])
    # (the port's display shows pRFFit's hrfType, which MATLAB's params do not have, in its place)
    shown = [r[0] for r in G.disp_params_info(p)]
    assert shown.index("hrfType") == shown.index("timelag") - 1
    assert names == [n for n in shown if n not in G.PORT_ONLY_FIT_ROWS]


# ----------------------------------------------------------------------------------------------
# C
# ----------------------------------------------------------------------------------------------
def _matlab_params(p):
    """MATLAB's params as the port's driver takes them (the struct as recorded), with
    saveStimImage and recomputeStimImage off: the real session is only read."""
    out = p.copy(deep=False)
    out.scanNum = np.asarray(p.scanNum, dtype=float).reshape(1, -1)
    fit = p.pRFFit.copy(deep=False)
    fit.saveStimImage = 0.0
    fit.recomputeStimImage = 0.0
    out.pRFFit = fit
    return out


def _prfcheck_roi(v, vox):
    roi = MatStruct()
    roi.name = "prfcheck"
    roi.voxelSize = view_get(v, "scanVoxelSize", 1)
    roi.xform = view_get(v, "scanSform", 1)
    roi.coords = np.vstack([vox.T, np.ones((1, vox.shape[0]))])
    roi.color = "yellow"
    view_set(v, "newROI", roi)


@pytest.mark.parametrize("group", ["Raw", "Concatenation"])
def test_driver_against_matlab(ref, prf_session_dir, group, no_saving):
    """pRF on MATLAB's voxels, read only: linearCoords, d's fields, the overlays at the voxels
    and r to the fits' tolerance (FIT_RTOL) -- where both fits ran far off the screen (FAR_DEG:
    their parameters undetermined) r, and r2 where neither is NaN, only --, the colormaps, the
    canonical model, the ROIs after the run and saveAnalysis' request."""
    _fail_on(ref.driver.error, "part C")
    case = ref.driver.raw if group == "Raw" else ref.driver.concat
    _fail_on(case.error, f"pRF on {group} scan 1")
    v = _open(prf_session_dir, group)
    vox = np.asarray(ref.driver.voxels, dtype=float)
    _prfcheck_roi(v, vox)
    d = D.pRF(v, _matlab_params(case.params), n_workers=2, save=False)
    md = case.d
    assert np.array_equal(np.ravel(d.linearCoords), np.ravel(md.linearCoords))
    assert list(d.keys())[:11] == [str(x) for x in _cells(md.fieldNames)][:11]
    a = view_get(v, "analysis")
    lin = np.ravel(md.linearCoords).astype(int) - 1
    pp = np.asarray(d.params, dtype=float)                 # (the voxels in linearCoords' order)
    pm = np.asarray(md.params, dtype=float)
    far = np.array([_far(pp[:, k]) and _far(pm[:, k]) for k in range(pm.shape[1])])
    for k, o in enumerate(a.overlays):
        mo = _cells(case.analysis.overlays)[k]
        got = np.ravel(o.data[0, 0], order="F")[lin]
        want = np.ravel(mo.valuesAtVoxels)
        compared = np.ones(got.size, bool) if o.name == "r2" else ~far
        same_nan = np.isnan(want) == np.isnan(got)
        assert np.all(same_nan[compared] | far[compared]), (o.name, got, want)
        ok = compared & np.isfinite(want) & np.isfinite(got)
        assert np.allclose(got[ok], want[ok], rtol=FIT_RTOL, atol=FIT_ATOL), (o.name, got, want)
        assert np.array_equal(np.asarray(o.colormap), np.asarray(mo.colormap))
    assert np.allclose(np.ravel(d.canonicalModel.hrf), np.ravel(md.canonicalModel.hrf),
                       rtol=1e-12, atol=1e-14)
    assert np.allclose(d.r, np.asarray(md.r, dtype=float).reshape(d.r.shape), atol=FIT_ATOL,
                       equal_nan=True)
    assert bool(np.ravel(md.concatInfo.isConcat)[0]) == bool(d.concatInfo.isConcat)
    # the ROIs after the run: the port's view keeps only the ROI it was given; MATLAB's
    # getROICoordinates installs each block ROI ('ROI<n>', makeEmptyROI's) in its own copy of
    # the view, which pRF.m's next viewSet replaces -- whatever MATLAB kept is such an ROI
    before = [str(x) for x in _cells(case.roiNamesBefore)]
    after = [str(x) for x in _cells(case.roiNamesAfter)]
    assert before == ["prfcheck"]
    assert after[:len(before)] == before
    assert all(re.fullmatch(r"ROI\d+", n) for n in after[len(before):]), after
    assert list(view_get(v, "roiNames")) == before
    saves = _cells(case.saves)
    assert len(saves) == 1 and _text(saves[0].name) == "prfcheck_" + group


# ----------------------------------------------------------------------------------------------
# D
# ----------------------------------------------------------------------------------------------
def _axes_titled(axes, prefix):
    return [a for a in axes if _text(a.title).startswith(prefix)]


_TITLE = re.compile(r"\[(\d+) (\d+) (\d+)\] r\^2=(\S+) polarAngle=(\S+) eccentricity=(\S+) "
                    r"rfHalfWidth=(\S+) (\S+) \[x=(\S+) y=(\S+)\]")


def _title_fields(line):
    """pRFPlot's first title line: ([x y z], r2, [polarAngle eccentricity rfHalfWidth x y],
    rfType)."""
    m = _TITLE.fullmatch(line.strip())
    assert m, line
    g = m.groups()
    return [int(q) for q in g[:3]], float(g[3]), [float(q) for q in g[4:7] + g[8:10]], g[7]


def _undefined_r2(v) -> bool:
    """An r2 of a scaled model that is constant (pinv dropped the model, or its slope was
    clipped at 0): 0/0 up to rounding -- NaN, or a rounding value printed 0.00 -- in MATLAB, 0 in
    the port by default (fit._constant_scaled)."""
    return bool(np.isnan(v) or v == 0)


def _same_title_line(got, want, far):
    """The port's own fit's title line against MATLAB's: the voxel and rfType exactly; r2 and
    the parameters to the fits' tolerance (FIT_RTOL / FIT_ATOL: the overlays' -- polarAngle's
    in radians, printed in degrees; x and y, ecc*cos and ecc*sin of it, take eccentricity's and
    the angle's) plus the printing's rounding (two decimals each side) -- the parameters not
    where both fits ran far off the screen (FAR_DEG: undetermined), nor a NaN r2 there."""
    gv, gr2, gp, gt = _title_fields(got)
    wv, wr2, wp, wt = _title_fields(want)
    assert (gv, gt) == (wv, wt), (got, want)
    rounding = 0.01
    if np.isnan(gr2) or np.isnan(wr2):
        # (a scaled model that is constant: MATLAB's r2 0/0 up to rounding -- NaN, or 0.00
        # printed --, the port's 0: fit._constant_scaled)
        assert far or (_undefined_r2(gr2) and _undefined_r2(wr2)), (got, want)
    elif not (far and _undefined_r2(gr2) != _undefined_r2(wr2)):
        # (far off the screen one fit's scaled model can be constant -- the port's r2 0 -- and
        # the other's not: as with NaN above)
        assert abs(gr2 - wr2) <= rounding + FIT_ATOL + FIT_RTOL * abs(wr2), (got, want)
    if not far:
        ecc = abs(wp[1])
        d_ecc = FIT_ATOL + FIT_RTOL * ecc
        atol = [np.degrees(FIT_ATOL), d_ecc, FIT_ATOL + FIT_RTOL * abs(wp[2]),
                d_ecc + ecc * FIT_ATOL, d_ecc + ecc * FIT_ATOL]
        for g, w, tol, name in zip(gp, wp, atol, ("polarAngle", "eccentricity", "rfHalfWidth",
                                                  "x", "y")):
            assert abs(g - w) <= tol + rounding + FIT_RTOL * abs(w), (name, got, want)


def test_prf_plot_figure(ref, prf_session_dir, no_saving):
    from mrpytools.analysis.prf.fit import pRFFit
    from mrpytools.plot.prfplot import PRFPlot, prf_plot
    _fail_on(ref.plot.error, "part D")
    _fail_on(ref.driver.error, "part C")
    _fail_on(ref.driver.raw.error, "pRF on Raw scan 1")
    v = _open(prf_session_dir, "Raw")
    vox = np.asarray(ref.driver.voxels, dtype=float)
    _prfcheck_roi(v, vox)
    D.pRF(v, _matlab_params(ref.driver.raw.params), n_workers=2, save=False)
    x, y, z = (int(q) for q in np.ravel(ref.plot.voxel))
    spec = prf_plot(v, 1, 1, x, y, z, [], show=False)
    axes = _cells(ref.plot.figure.axes)
    ts_axes = [a for a in axes if "r^2=" in _text(a.title)]
    assert ts_axes, [_text(a.title) for a in axes]
    want_title = _text(ts_axes[0].title)
    # the port's own fit of the voxel (the title's numbers to the fits' tolerance)
    a = view_get(v, "analysis")
    d = a.d[0, 0]
    md = ref.driver.raw.d
    k = int(np.flatnonzero(np.ravel(md.linearCoords) == np.ravel(d.linearCoords)[0])[0])
    params = np.asarray(md.params, dtype=float)[:, k]
    far = _far(params) and _far(np.asarray(d.params, dtype=float)[:, 0])
    _same_title_line(spec.panels[0].title.split("\n")[0], want_title.split("\n")[0], far)
    lines = _cells(ts_axes[0].lines)
    tseries = [ln for ln in lines if _text(ln.marker) == "."]
    model = [ln for ln in lines if _text(ln.marker) == "none" and len(np.ravel(ln.y)) > 10]
    assert np.allclose(spec.panels[0].traces[1].y, np.ravel(tseries[0].y), rtol=1e-6)
    want_model = np.ravel(model[0].y)
    scale = float(np.max(np.abs(want_model)))
    # the port's own fit's model line: to the fits' tolerance of the line's scale (where both
    # fits ran far off the screen, ten times that: the ends differ along the flat valley; and
    # not at all where only one r2 is undefined (NaN, or the port's 0) -- pinv dropped that fit's
    # model, its line is the
    # constant: the line with MATLAB's parameters below is compared all the same)
    g_r2 = _title_fields(spec.panels[0].title.split("\n")[0])[1]
    w_r2 = _title_fields(want_title.split("\n")[0])[1]
    if not (far and _undefined_r2(g_r2) != _undefined_r2(w_r2)):
        assert np.allclose(spec.panels[0].traces[2].y, want_model, rtol=0,
                           atol=(10 if far else 1) * FIT_ATOL * scale)
    assert tuple(spec.panels[0].xlim) == tuple(np.ravel(ts_axes[0].xlim))
    stim_titles = sorted(_text(a.title) for a in axes if _text(a.title).startswith("t="))
    assert stim_titles == sorted(p.title for p in spec.panels[3:])
    # the images, drawn with MATLAB's own fitted parameters for the voxel (the port's fit agrees
    # only to the fits' tolerance): the RF and the five stimulus images -- MATLAB's way
    # (matlab=True: flipud of the transposed images, axis ij) compared with its recorded CData
    m = pRFFit(v, 1, x, y, z, stim=d.stim, getModelResponse=1, params=params.reshape(1, -1),
               concatInfo=d.concatInfo, fitTypeParams=a.params.pRFFit, paramsInfo=d.paramsInfo)
    mo = _cells(ref.driver.raw.analysis.overlays)
    values = tuple(float(np.ravel(o.valuesAtVoxels)[k]) for o in mo)
    exact = PRFPlot(d, m, (x, y, z), values, str(a.params.pRFFit.rfType),
                    np.asarray(md.r, dtype=float)[k, :], matlab=True).spec()
    assert exact.panels[0].title == want_title
    # with MATLAB's parameters the model line as every model time course: single-precision
    # stimulus sums in another order, 1e-4 of its scale (test_prf_fit_reference.py)
    assert np.allclose(exact.panels[0].traces[2].y, want_model, rtol=0, atol=1e-4 * scale)
    rf_axes = [ax for ax in axes if not _text(ax.title) and _cells(ax.images)
               and np.asarray(_cells(ax.images)[0].cdata).ndim == 2]
    assert len(rf_axes) == 1
    assert np.allclose(exact.panels[1].image.data, np.asarray(_cells(rf_axes[0].images)[0].cdata),
                       rtol=1e-9, atol=1e-12)
    stim_axes = []
    for panel in exact.panels[3:]:
        ax = _axes_titled(axes, panel.title)
        assert len(ax) == 1, panel.title
        stim_axes.append(ax[0])
        want = np.asarray(_cells(ax[0].images)[0].cdata, dtype=float)
        assert want.shape == panel.image.data.shape, panel.title
        assert np.allclose(panel.image.data, np.clip(want, 0, 1), rtol=1e-6, atol=1e-7), \
            panel.title
    # MATLAB's RF and stimulus axes are imagesc's / image's axis ij -- YDir 'reverse', which
    # nothing sets back -- with the images' YData rising from stimY(1,1) < 0: row 1 (flipud's
    # highest y) is drawn at the top, so the pictures are right side up, but the top is labelled
    # with the lowest y (the y labels upside down; matlab=True draws them so) ...
    for ax in rf_axes + stim_axes:
        assert _text(ax.ydir) == "reverse", _text(ax.title)
        ydata = np.ravel(np.asarray(_cells(ax.images)[0].ydata, dtype=float))
        assert ydata[0] < 0 < ydata[-1], _text(ax.title)
    assert all(p.ydir == "reverse" for p in [exact.panels[1]] + exact.panels[3:])
    # ... and the port's default draws the same pictures on the screen with the stimulus' y as
    # labels: its images unflipped with ydir 'normal' (row 1, the lowest y, at the bottom), so
    # its rows from the top -- the images flipped -- are MATLAB's CData, the same YData rising
    default = PRFPlot(d, m, (x, y, z), values, str(a.params.pRFFit.rfType),
                      np.asarray(md.r, dtype=float)[k, :]).spec()
    assert all(p.ydir == "normal" for p in [default.panels[1]] + default.panels[3:])
    assert np.allclose(np.flipud(default.panels[1].image.data),
                       np.asarray(_cells(rf_axes[0].images)[0].cdata), rtol=1e-9, atol=1e-12)
    for panel, ax in zip(default.panels[3:], stim_axes):
        want = np.asarray(_cells(ax.images)[0].cdata, dtype=float)
        assert np.allclose(np.flipud(panel.image.data), np.clip(want, 0, 1), rtol=1e-6,
                           atol=1e-7), panel.title
        assert panel.image.ydata == exact.panels[3].image.ydata


# ----------------------------------------------------------------------------------------------
# E
# ----------------------------------------------------------------------------------------------
def _nonempty(x) -> bool:
    """A MATLAB value that is not [] (the MAT reader gives None for an empty array)."""
    return x is not None and np.size(x) > 0


def _xyz(case):
    return tuple(np.ravel(np.asarray(getattr(case, k), dtype=float)) for k in ("x", "y", "z"))


def _restriction(v, restrict, computed=None):
    p = MatStruct(groupName="Raw", restrict=restrict)
    if computed is not None and np.size(computed):
        p.computedVoxels = np.empty((1, 1), dtype=object)
        p.computedVoxels[0, 0] = np.asarray(computed, dtype=float).reshape(1, -1)
    return D.get_voxel_restriction(v, p, 1, disp=lambda m: None)


def test_voxel_restriction_against_matlab(ref, prf_session_dir):
    """getVoxelRestriction's 'Base: ...' restrictions as MATLAB's transcription of pRF.m found
    them on Raw scan 1: the surface base, the flat made from it, 'Base: ALL', computedVoxels --
    the same voxels in the same order; a base that is not loaded: MATLAB's index error, the
    port none."""
    from mrpytools.core.validate import isbase
    from mrpytools.io.anat import load_anat
    E = ref.get("restriction")
    if E is None:
        pytest.fail("reference_prf.mat was made before part E (getVoxelRestriction): run "
                    "prf_check again", pytrace=False)
    _fail_on(E.error, "part E")
    v = _open(prf_session_dir, "Raw")
    name = _text(E.surfaceName)
    load_anat(v, name + ".img", os.path.join(prf_session_dir, "Anatomy"))
    surf_num = int(view_get(v, "baseNum", name))
    assert view_get(v, "baseType", surf_num) == 2 == int(np.ravel(E.surfaceType)[0])
    assert np.allclose(view_get(v, "base2scan", 1, 1, surf_num), E.base2scanSurface,
                       rtol=1e-12, atol=1e-9)
    cases = _cells(E.cases)
    by = {}
    for c in cases:
        by.setdefault((_text(c.restrict), _nonempty(c.get("computed"))), c)
    c = by[("Base: " + name, False)]
    _fail_on(c.error, "the surface restriction")
    for g, w in zip(_restriction(v, "Base: " + name), _xyz(c)):
        assert np.array_equal(g, w)
    missing = by[("Base: nosuchbase", False)]
    assert re.search(r"[Ii]ndex|exceeds", _text(missing.error)), _text(missing.error)
    assert _restriction(v, "Base: nosuchbase")[0].size == 0
    _fail_on(E.flatError, "part E's flat base")
    b = view_get(v, "base", surf_num)
    dims = [int(q) for q in np.ravel(E.flatDims)]
    step = int(np.ravel(E.flatStep)[0])
    idx = np.arange(0, step * dims[0] * dims[1], step)
    f = b.copy(deep=False)
    f.name = "prfcheckFlat"
    f.type = 1.0
    f.data = np.zeros(dims)
    f.range = np.array([[0.0, 1.0]])
    f.clip = np.array([[0.0, 1.0]])
    cm = MatStruct()
    for k in ("path", "dims"):
        cm[k] = b.coordMap[k]
    cm.flatFileName = "prfcheckFlat.off"
    for k in ("innerCoordsFileName", "outerCoordsFileName", "curvFileName", "anatFileName"):
        cm[k] = b.coordMap[k]
    cm.innerCoords = np.reshape(b.coordMap.innerVtcs[idx, :], dims + [1, 3], order="F")
    cm.outerCoords = np.reshape(b.coordMap.outerVtcs[idx, :], dims + [1, 3], order="F")
    f.coordMap = cm
    view_set(v, "newBase", isbase(f)[1])
    flat_num = int(view_get(v, "baseNum", "prfcheckFlat"))
    assert view_get(v, "baseType", flat_num) == 1
    assert np.allclose(view_get(v, "base2scan", 1, 1, flat_num), E.base2scanFlat,
                       rtol=1e-12, atol=1e-9)
    for key in (("Base: prfcheckFlat", False), ("Base: ALL", False), ("Base: prfcheckFlat", True)):
        c = by[key]
        _fail_on(c.error, "the restriction %s" % (key,))
        got = _restriction(v, key[0], c.get("computed") if key[1] else None)
        for g, w in zip(got, _xyz(c)):
            assert np.array_equal(g, w), key


def test_pool_settings_recorded(ref):
    """The check ran its parfor loops without starting a pool (the Parallel Computing Toolbox's
    Pool.AutoCreate off for the run, [] without the toolbox) and records how it found them."""
    assert "poolAutoCreateBefore" in ref and "poolOpen" in ref, \
        "reference made before prf_check recorded the pool settings: run prf_check again"
