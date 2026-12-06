"""GLM_v2's interrogators against MATLAB, using validation/reference_glmv2plots.mat.

Run ``glmv2plots_check`` in MATLAB first (validation/glmv2plots_check.m: the interrogators of
Plugin/GLM_v2/interrogatorFunctions called as mrInterrogator calls them, on the example sessions
and on synthetic analyses it saves, read-only); every test here skips while the reference file is
absent (suite 'glmv2plots' of tests/_reference.py).

The ports run with ``matlab=True`` where they fix a MATLAB data error, so that MATLAB's numbers
are compared; where MATLAB stops with an error, its message is checked and the port is checked to
run (docs/differences.md, "GLM_v2 interrogators").
"""

import os
import re

import numpy as np
import pytest

from _reference import reference
from mrpytools import mlab
from mrpytools.core import prefs
from mrpytools.core.mlr import close_session, mlr, open_session
from mrpytools.core.validate import isanalysis, isoverlay
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.io import matfile
from mrpytools.io.matfile import MatOpaque, MatStruct, as_list, is_empty
from mrpytools.mlab import cell_row
from mrpytools.plot import glmv2_interrogators as G
from mrpytools.plot import hdrsinglevalue as H
from mrpytools.plot import roibaseoverlay as RB
from mrpytools.plot import roiconfidence as RC

pytestmark = pytest.mark.matlab_reference("glmv2plots")

TOL = 1e-10


@pytest.fixture(scope="module")
def ref():
    return reference("glmv2plots")


def _vec(x):
    return np.ravel(np.asarray(x, dtype=float))


def _text(x) -> str:
    """A string MATLAB returned (evalc's text, a title): one Python string; a cell of lines (a
    multi-line title) joined with newlines."""
    if x is None or (isinstance(x, np.ndarray) and x.size == 0):
        return ""
    if isinstance(x, str):
        return x.replace("\r", "")
    return "\n".join(str(e) for e in np.ravel(np.asarray(x, dtype=object))).replace("\r", "")


def _case(ref, *path):
    """A case of the reference; skips when MATLAB stopped with an error there."""
    x = ref
    for p in path:
        x = x[p]
    err = _text(x.get("error")) if isinstance(x, MatStruct) else ""
    if err:
        pytest.skip(f"glmv2plots_check's {'.'.join(path)} failed in MATLAB: {err}")
    return x


def _report(x) -> str:
    """What a printing interrogator itself prints, from MATLAB's command-window text (evalc):
    without the lines loadScan prints while loadScanRois reads the ROIs' box -- '(loadScan) 3D
    sequence. TR is 1.50' and '(loadScan) Loading scan 1 from group: Averages slices=21:50 of 54
    x=84:105 of 168 y=67:94 of 204' (loadScan.m:64,68-94, unconditional). MATLAB's command window
    shows them before the report; the port's text window holds the interrogator's lines only (it
    reads the ROIs' voxels without loadScan: docs/differences.md, GLM_v2 interrogators)."""
    lines = _text(x).splitlines(keepends=True)
    return "".join(s for s in lines if not s.startswith("(loadScan) "))


def _axes(fig):
    return [a for a in as_list(fig)] if not isinstance(fig, MatStruct) else [fig]


def _visible(x):
    """A harvested Visible: True for 'on', False for 'off', None when the file cannot tell --
    glmv2plots_check.m stored get(h, 'Visible') as it came until 2026-11-29, and R2025b returns a
    matlab.lang.OnOffSwitchState object, which the MAT file holds as an opaque MCOS value
    (MatOpaque) that this reader does not decode; the script now stores char(get(h, 'Visible'))."""
    v = x.get("visible", "on") if isinstance(x, MatStruct) else x
    if isinstance(v, MatOpaque):
        return None
    return _text(v) == "on"


def _children(ax, kind=None, visible_only=True):
    """The axes' children (of a type), in the order drawn. visible_only drops the hidden ones;
    where the file cannot tell (an OnOffSwitchState, see _visible) a child is kept: the
    interrogators these tests compare with hide none of their graphics objects."""
    out = []
    for c in as_list(ax.children) if not is_empty(ax.get("children")) else []:
        if kind is not None and str(c.type) != kind:
            continue
        if visible_only and _visible(c) is False:
            continue
        out.append(c)
    return out


def _close(got, want, what, tol=TOL):
    got, want = _vec(got), _vec(want)
    assert got.shape == want.shape, f"{what}: {got.shape} != {want.shape}"
    assert np.array_equal(np.isnan(got), np.isnan(want)), f"{what}: NaNs differ"
    scale = max(1.0, float(np.nanmax(np.abs(want)))) if want.size else 1.0
    err = float(np.nanmax(np.abs(got - want))) if want.size else 0.0
    assert err <= tol * scale, f"{what}: max difference {err:.3e}"


@pytest.fixture
def mview(ref, session_dir, monkeypatch):
    """The view glmv2plots_check builds: Averages scan 1, its corAnal (in memory), lV1 of
    mrLastView.mat, base 5 of mrLastView.mat."""
    from mrpytools.io.session import load_analysis_file
    for name, value in ref.prefs.items():
        if not is_empty(value) and name != "graphWindow":
            prefs.set_pref(name, value)
    monkeypatch.setattr(mlr, "warn", lambda m: None)
    open_session(session_dir)
    monkeypatch.chdir(session_dir)
    v = new_view()
    view_set(v, "curGroup", "Averages")
    view_set(v, "curScan", 1)
    view_set(v, "newAnalysis", load_analysis_file(os.path.join(session_dir, "Averages", "corAnal",
                                                               "corAnal.mat")))
    view_set(v, "curOverlay", 1)
    lv = matfile.loadmat(os.path.join(session_dir, "mrLastView.mat"), variable_names=["view"])
    view_set(v, "newROI", as_list(lv["view"].ROIs)[0])
    view_set(v, "currentROI", 1)
    view_set(v, "showROIs", "all")
    view_set(v, "newBase", as_list(lv["view"].baseVolumes)[4])
    del lv
    assert view_get(v, "baseName") == str(ref.baseName)
    click = [int(c) for c in _vec(ref.click)]
    yield v, click, [view_get(v, "roi", 1)]
    close_session()


# ==============================================================================================
# A. the stored data
# ==============================================================================================
def _hist_counts(ax):
    """hist's bar heights from the figure: a Bar's YData, or the tops of a 'hist' patch."""
    for c in _children(ax):
        if str(c.type) == "bar":
            return _vec(c.YData)
        if str(c.type) == "patch":
            y = np.asarray(c.YData, dtype=float)
            return y.max(axis=0) if y.ndim == 2 else y
    return None


def test_roi_histogram(ref, mview):
    v, click, roi = mview
    for case, rois in (("roiHistogram", roi), ("roiHistogramOutside", [])):
        want = _case(ref, "A", case)
        (fig,) = as_list(want.figures)
        (ax,) = _axes(fig)
        spec = G.roi_histogram(v, 1, 1, *(click if rois else [1, 1, 1]), rois)
        (p,) = spec.panels
        assert p.title == _text(ax.title) and p.xlabel == _text(ax.xlabel)
        counts = _hist_counts(ax)
        assert counts is not None, f"{case}: no histogram bars in MATLAB's figure"
        np.testing.assert_array_equal(p.traces[0].y, counts)


def test_find_max_roi_text(ref, mview):
    v, click, roi = mview
    for case, ov in (("findMaxRoi", 1), ("findMaxRoiTwo", [1, 3])):
        want = _case(ref, "A", case)
        rep = G.find_max_roi(v, ov, 1, *click, roi, matlab=True, show=False)
        assert rep.text == _text(want.text)


def test_compute_temporal_snr_text(ref, mview):
    v, click, roi = mview
    want = _case(ref, "A", "computeTemporalSNR")
    rep = G.compute_temporal_snr(v, 1, 1, *click, roi, roi_list=[1], scan_list=[1], show=False)
    assert rep.text == _report(want.text)


def test_roi_base_overlay_scatter(ref, mview):
    v, click, roi = mview
    want = _case(ref, "A", "roiBaseOverlayPlot")
    (fig,) = as_list(want.figures)
    assert _text(as_list(want.figureNames)[0]) == "ROI anatomy: lV1"
    (spec,) = RB.roi_base_overlay_plot(v, [1, 3], 1, *click, roi, matlab=True, show=False)
    matlab_axes = [a for a in _axes(fig) if _children(a, "scatter")]
    assert len(matlab_axes) == len(spec.panels) == 3
    for ax in matlab_axes:
        title = _text(ax.title)
        panel = next(p for p in spec.panels if p.title == title)     # the same numbers
        (sc,) = _children(ax, "scatter")
        np.testing.assert_allclose(np.sort(_vec(panel.traces[0].x)), np.sort(_vec(sc.XData)),
                                   rtol=1e-10)
        np.testing.assert_allclose(np.sort(_vec(panel.traces[0].y)), np.sort(_vec(sc.YData)),
                                   rtol=1e-10)
        assert panel.xlabel == _text(ax.xlabel) and panel.ylabel == _text(ax.ylabel)
        assert (len(panel.traces) == 2) == bool(_children(ax, "line"))   # the line when p < .05


def test_roi_base_overlay_box_plot_errors_in_matlab(ref, mview):
    """MATLAB stops at meanAndRange (undefined); the port draws the box plot."""
    v, click, roi = mview
    want = ref.A.roiBaseOverlayPlotBox
    assert "meanAndRange" in _text(want.error)
    base = view_get(v, "base", view_get(v, "currentBase")).copy(deep=False)
    data = np.asarray(base.data, dtype=float)
    base.data = (data > np.median(data)).astype(float)
    base.name = str(ref.A.veinBase)
    base.clip = np.array([[0.0, 1.0]])
    base.range = np.array([[0.0, 1.0]])
    view_set(v, "newBase", base)
    (spec,) = RB.roi_base_overlay_plot(v, 1, 1, *click, roi, show=False)
    assert spec.panels[0].tag == "box" and spec.panels[0].xlabel.startswith("Veins: ")


def test_dummy_fraction(ref, mview):
    v, click, roi = mview
    rep = G.dummy(v, 1, 1, *click, roi, matlab=True, show=False)
    assert rep.values["co"] == pytest.approx(float(ref.A.dummyFraction), rel=1e-12)
    assert rep.text.startswith(f"{_text(ref.A.dummyName)}: co: values less than .05: ")


# ==============================================================================================
# A2. the 0.7 mm anatomy as the base: interpolation and Talairach
# ==============================================================================================
def _anatomy_base(v, ref, session_dir):
    """glmv2plots_check's A2 base: anat01_mr_0050 with vol2mag eye(4) and its vol2tal."""
    from mrpytools.io.anat import load_anat
    load_anat(v, "anat01_mr_0050.nii", os.path.join(session_dir, "Anatomy"))
    anat = int(view_get(v, "currentBase"))
    view_set(v, "baseVol2mag", np.eye(4), anat)
    view_set(v, "baseVol2tal", np.asarray(ref.A2.vol2tal, dtype=float), anat)
    assert view_get(v, "baseName", anat) == str(ref.A2.baseName)
    _close(view_get(v, "base2tal", anat), ref.A2.base2tal, "base2tal")
    _close(view_get(v, "base2scan", 1, None, anat), ref.A2.base2scan, "base2scan")
    return anat


def test_find_max_roi_talairach(ref, mview, session_dir):
    """findMaxRoi on a base with a Talairach transform: MATLAB's text, its Talairach
    coordinates included (scan2tal applied to base coordinates: matlab=True)."""
    if "A2" not in ref:
        pytest.skip("reference made before glmv2plots_check had section A2")
    v, click, roi = mview
    want = _case(ref, "A2", "findMaxRoi")
    _anatomy_base(v, ref, session_dir)
    rep = G.find_max_roi(v, [1, 3], 1, *click, roi, matlab=True, show=False)
    assert "Talairach" in rep.text
    assert rep.text == _text(want.text)


def test_roi_base_overlay_interpolated(ref, mview, session_dir):
    """roiBaseOverlayPlot on the 0.7 mm anatomy: the overlays interpolated into the base
    (interp3 with the interpMethod preference) -- MATLAB's samples and titles (matlab=True:
    MATLAB's n); the port's default titles end with the modified test's [n=...]."""
    if "A2" not in ref:
        pytest.skip("reference made before glmv2plots_check had section A2")
    v, click, roi = mview
    want = _case(ref, "A2", "roiBaseOverlayPlot")
    _anatomy_base(v, ref, session_dir)
    (fig,) = as_list(want.figures)
    (spec,) = RB.roi_base_overlay_plot(v, [1, 3], 1, *click, roi, matlab=True, show=False)
    matlab_axes = [a for a in _axes(fig) if _children(a, "scatter")]
    assert len(matlab_axes) == len(spec.panels) == 3
    for ax in matlab_axes:
        panel = next(p for p in spec.panels if p.title == _text(ax.title))
        (sc,) = _children(ax, "scatter")
        np.testing.assert_allclose(np.sort(_vec(panel.traces[0].x)), np.sort(_vec(sc.XData)),
                                   rtol=1e-10)
        np.testing.assert_allclose(np.sort(_vec(panel.traces[0].y)), np.sort(_vec(sc.YData)),
                                   rtol=1e-10)
    (spec,) = RB.roi_base_overlay_plot(v, [1, 3], 1, *click, roi, show=False)
    assert all(p.title.endswith("]") and "[n=" in p.title for p in spec.panels)


# ==============================================================================================
# B. the synthetic analyses
# ==============================================================================================
def _install(v, ref, name, kind, box_ehdr, params, with_scm):
    """The analysis glmv2plots_check made (makeAnalysis), from the arrays it saved."""
    B = ref.B
    box = np.asarray(ref.box, dtype=float).astype(int)
    dims = [int(d) for d in _vec(view_get(v, "scanDims", 1))]
    e = np.asarray(box_ehdr, dtype=float)
    e = e.reshape(e.shape + (1,) * (5 - e.ndim))
    ehdr = np.full(dims + list(e.shape[3:]), np.nan)
    ehdr[box[0, 0] - 1:box[0, 1], box[1, 0] - 1:box[1, 1], box[2, 0] - 1:box[2, 1]] = e
    d = MatStruct(ehdr=ehdr, stimvol=B.stimvol, stimNames=B.stimNames, tr=float(B.tr))
    if with_scm:
        d.scm = np.zeros((int(B.nFrames), 6))
        d.nhdr, d.hdrlen = 2.0, 3.0
    ov = isoverlay(MatStruct(name="r2", groupName="Averages", function="glmv2plots_check",
                             reconcileFunction="defaultReconcileParams",
                             mergeFunction="defaultMergeParams", data=cell_row([np.zeros(dims)]),
                             params=MatStruct(), range=np.array([[0.0, 1.0]]),
                             clip=np.array([[0.0, 1.0]])))[1]
    an = isanalysis(MatStruct(name=name, type=kind, groupName="Averages",
                              function="glmv2plots_check",
                              reconcileFunction="defaultReconcileParams",
                              mergeFunction="defaultMergeParams", guiFunction="glmv2plots_check",
                              params=params, overlays=ov, curOverlay=1.0, d=cell_row([d])))[1]
    view_set(v, "newAnalysis", an)
    return box


def test_get_overlay_from_glm_analysis(ref, mview):
    v, click, roi = mview
    box = _install(v, ref, "glmv2plotsEr", "erAnal", ref.B.erBoxEhdr,
                   MatStruct(applyFiltering=0.0, groupName="Averages"), True)
    cases = np.asarray(ref.B.overlayCases, dtype=object)
    for k in range(cases.shape[0]):
        value_type, sample_range = str(cases[k, 0]), str(cases[k, 1])
        want = _case(ref, "B", f"hdrSingleValue_{value_type}")
        names = H.get_overlay_from_glm_analysis(
            v, params={"valueType": value_type, "sampleRange": sample_range}, scan_list=[1],
            matlab=True)
        mats = as_list(want.overlays)
        assert names == [str(m.name) for m in mats]
        for m in mats:
            o = view_get(v, "overlayNum", str(m.name))
            data = np.asarray(view_get(v, "overlayData", 1, o), dtype=float)
            got = data[box[0, 0] - 1:box[0, 1], box[1, 0] - 1:box[1, 1], box[2, 0] - 1:box[2, 1]]
            _close(got, m.boxData, f"{m.name}", tol=1e-9 if value_type == "er2beta" else 1e-12)
            _close(view_get(v, "overlayRange", o), m.range, f"{m.name} range", tol=1e-9)
            _close(view_get(v, "overlayClip", o), m.clip, f"{m.name} clip", tol=1e-9)


def test_get_max_roi_hrf(ref, mview):
    v, click, roi = mview
    assert "hrfParams" in _text(ref.B.getMaxRoiHrfErAnal.error)          # MATLAB's error
    _install(v, ref, "glmv2plotsEr", "erAnal", ref.B.erBoxEhdr,
             MatStruct(applyFiltering=0.0, groupName="Averages"), True)
    with pytest.raises(KeyError, match="hrfParams"):
        G.get_max_roi_hrf(v, 1, 1, *click, roi, matlab=True, show=False)
    want = _case(ref, "B", "getMaxRoiHrf")
    _install(v, ref, "glmv2plotsGlm", "glmAnalStats", ref.B.glmBoxEhdr,
             MatStruct(hrfModel="hrfDoubleGamma", hrfParams=ref.B.glmHrfParams,
                       groupName="Averages"), False)
    rep = G.get_max_roi_hrf(v, 1, 1, *click, roi, matlab=True, show=False)
    assert rep.text == _text(want.text)
    (fig,) = as_list(want.figures)
    (ax,) = _axes(fig)
    lines = _children(ax, "line")
    assert len(lines) == len(rep.spec.panels[0].traces)
    for ln, tr in zip(lines, rep.spec.panels[0].traces):
        _close(tr.x, ln.XData, "time")
        _close(tr.y, ln.YData, "response", tol=1e-12)
        # plot() without colours: R2025a+'s default colour order (mlab.COLOR_ORDER, 'gem')
        np.testing.assert_allclose(tr.color, _vec(ln.Color), rtol=0, atol=1e-4)


# ==============================================================================================
# C. plotConfidenceIntervals
# ==============================================================================================
def _ci_plot(ref, mode):
    C = ref.C
    labels = [[_text(x) for x in as_list(a)] for a in as_list(C.axesLabels)]
    return RC.ConfidenceIntervalsPlot(C.actualValue, C.bootstrapMean, C.lowerErrorBar,
                                      C.upperErrorBar, None, [str(n) for n in as_list(C.axesNames)],
                                      [_vec(a) for a in as_list(C.axesValues)],
                                      [str(u) for u in as_list(C.axesUnits)], labels,
                                      plot_mode=mode)


def _data_axes(ref, field):
    """The plots of plotConfidenceIntervals' figure (its legend axes are invisible); skips when
    drawPlots failed in MATLAB (an error in a CreateFcn is printed, not raised: R2025b stops at
    plotConfidenceIntervals.m:324, the bars' Children -- patches before R2014b -- being empty,
    docs/differences.md)."""
    out = _case(ref, "C", field)
    printed = _text(out.get("text"))
    if "Error" in printed:
        text = re.sub(r'<a href="[^"]*"[^>]*>|</a>', "", printed)   # (evalc keeps the links)
        errors = dict.fromkeys(" ".join(e.split()) for e in re.findall(r"\{(.*?)\}", text, re.S))
        pytest.skip("plotConfidenceIntervals' drawPlots failed in MATLAB: "
                    + ("; ".join(errors) or " ".join(text.split()))[:400])
    axes = as_list(out.axes)
    if any(_visible(a) is None for a in axes):
        pytest.skip("reference_glmv2plots.mat holds the axes' Visible as OnOffSwitchState objects "
                    "this reader cannot decode (glmv2plots_check.m before 2026-11-29): run "
                    "glmv2plots_check again")
    return [a for a in axes if _visible(a)]


def test_plot_confidence_intervals_curves(ref):
    """'Estimate Curves': each plot's curves (one per component) and their error bars, from
    bootstrapMean - lowerErrorBar to bootstrapMean + upperErrorBar."""
    axes = _data_axes(ref, "EstimateCurves")
    spec = _ci_plot(ref, "Estimate Curves").spec()
    assert len(axes) == len(spec.panels)
    for ax, p in zip(axes, spec.panels):             # both top left first, row by row
        assert p.title == _text(ax.title) and p.ylabel == _text(ax.ylabel)
        assert p.xlabel == _text(ax.xlabel)
        curves = [t for t in p.traces if t.style == "line" and np.isfinite(_vec(t.y)).all()]
        lines = [c for c in _children(ax, "line") if _vec(c.YData).size == _vec(curves[0].y).size]
        assert len(lines) == len(curves)
        for ln, tr in zip(lines, curves):
            _close(tr.y, ln.YData, "estimate curve")
        for eb in _children(ax, "errorbar"):
            y = _vec(eb.YData)
            k = next(i for i, t in enumerate(p.traces)
                     if t.style == "points" and np.allclose(_vec(t.y), y, rtol=1e-12))
            ys = _vec(p.traces[k - 1].y)                 # its line: mean-lower, mean+upper, NaN
            _close(ys[0::3], y - _vec(eb.LData), "error bar bottoms")
            _close(ys[1::3], y + _vec(eb.UData), "error bar tops")


def test_plot_confidence_intervals_histograms(ref):
    axes = _data_axes(ref, "EstimateHistograms")
    spec = _ci_plot(ref, "Estimate Histograms").spec()
    assert len(axes) == len(spec.panels)
    for ax, p in zip(axes, spec.panels):
        bars = _children(ax, "bar")
        ours = [t for t in p.traces if t.style == "bars"]
        assert len(bars) == len(ours)
        for b, t in zip(bars, ours):
            _close(t.y, b.YData, "bar heights")
            if "XEndPoints" in b and not is_empty(b.XEndPoints):
                _close(t.x, b.XEndPoints, "bar positions", tol=1e-6)


def test_plot_confidence_intervals_errors_in_matlab(ref):
    """MATLAB R2025b's drawPlots stops in its first panel at plotConfidenceIntervals.m:324 (the
    error bars' place comes from the bars' Children, the patches of the graphics before R2014b:
    a NaN position, and errorbar returns several objects for one slot), printed as an error of
    the Redraw button's CreateFcn; its curves and bars stay hidden. The port draws every panel
    in both modes (docs/differences.md, GLM_v2 interrogators: MATLAB errors fixed)."""
    for field, mode in (("EstimateCurves", "Estimate Curves"),
                        ("EstimateHistograms", "Estimate Histograms")):
        printed = _text(_case(ref, "C", field).get("text"))
        if "Error" not in printed:
            pytest.skip("MATLAB drew plotConfidenceIntervals' figure: compared in "
                        "test_plot_confidence_intervals_curves / _histograms")
        assert "line 324" in printed and "Unable to perform assignment" in printed
        spec = _ci_plot(ref, mode).spec()
        C = ref.C
        n_plots = np.asarray(C.actualValue).shape[2] * np.asarray(C.actualValue).shape[3]
        drawn = [p for p in spec.panels if p.traces]
        assert len(drawn) == n_plots                 # runs x ROIs panels, each with its data


# ==============================================================================================
# E. roisConfidenceInterval's Deconvolution path
# ==============================================================================================
def _ci_setup(ref, v, monkeypatch):
    """glmv2plots_check's section E in the port: its erAnal-like analysis (preprocess 'tr=2'),
    the getStimvol stand-in's fixed events; returns the 'Bootstrap parameters' answer."""
    E = ref.E
    dims = [int(d) for d in _vec(view_get(v, "scanDims", 1))]
    ov = isoverlay(MatStruct(name="r2", groupName="Averages", function="glmv2plots_check",
                             reconcileFunction="defaultReconcileParams",
                             mergeFunction="defaultMergeParams", data=cell_row([np.zeros(dims)]),
                             params=MatStruct(), range=np.array([[0.0, 1.0]]),
                             clip=np.array([[0.0, 1.0]])))[1]
    an = isanalysis(MatStruct(name="glmv2plotsCI", type="erAnal", groupName="Averages",
                              function="glmv2plots_check",
                              reconcileFunction="defaultReconcileParams",
                              mergeFunction="defaultMergeParams", guiFunction="glmv2plots_check",
                              params=E.analysisParams, overlays=ov, curOverlay=1.0,
                              d=cell_row([MatStruct(ehdr=None)])))[1]
    view_set(v, "newAnalysis", an)

    def fixed_events(d, scan_params, matlab=False):
        d = d.copy(deep=False)
        d.stimvol = [np.asarray(x, dtype=float).reshape(1, -1) for x in as_list(E.stimvol)]
        d.stimNames = [str(n) for n in as_list(E.stimNames)]
        d.stimDurations = [np.ones_like(x) for x in d.stimvol]
        return d
    monkeypatch.setattr(RC, "_get_stimvol", fixed_events)
    return {k: E.bootstrapParams[k] for k in E.bootstrapParams.keys()}


def test_rois_confidence_interval_deconvolution(ref, mview, monkeypatch):
    """MATLAB's Deconvolution path on Averages scan 1 and lV1 (events fixed by
    glmv2plots_check's getStimvol stand-in; preprocess 'tr=2' makes the components' times whole
    seconds, so MATLAB's labels work). With matlab=True every 'combination' of k events is the
    first k events, so the actual values are deterministic: compared, with the numbers of
    combinations and resamples, the axes and the figure's name. The bootstrap intervals are
    random in both (MATLAB's bootstrp, numpy's generator): only checked to be finite. (MATLAB
    R2025b stops this path at roisConfidenceInterval.m:250: the next test.)"""
    if "E" not in ref:
        pytest.skip("reference made before glmv2plots_check had section E")
    _case(ref, "E", "run")
    ci = ref.E.ci
    v, click, roi = mview
    bp = _ci_setup(ref, v, monkeypatch)
    (p,) = RC.rois_confidence_interval(v, bootstrap_params=bp, matlab=True, seed=1)
    _close(p.actual, ci.actualValue, "actual values", tol=1e-9)
    assert np.all(np.isfinite(p.boot_mean)) and np.all(np.isfinite(p.lower + p.upper))
    assert p.axes_names == [str(n) for n in as_list(ci.axesNames)]
    assert [list(_vec(a)) for a in p.axes_values] == [list(_vec(a)) for a in as_list(ci.axesValues)]
    assert p.axes_units == [str(u) for u in as_list(ci.axesUnits)]
    for got, want in zip(p.axes_labels, as_list(ci.axesLabels)):
        assert [str(x) for x in got] == [_text(w) for w in as_list(want)]
    assert p.plot_mode == str(ci.plotMode) and p.name == _text(ci.figureName)
    assert p.info == [_text(t) for t in as_list(ci.text)]


def test_rois_confidence_interval_deconvolution_errors_in_matlab(ref, mview, monkeypatch):
    """MATLAB R2025b stops the Deconvolution path at roisConfidenceInterval.m:250:
    getGlmStatistics.m:165 reads d.emptyEVcomponents, which only glmAnalysis sets
    (glmAnalysis.m:373) -- 'Unrecognized field name "emptyEVcomponents"', before any figure.
    The port computes it (docs/differences.md, GLM_v2 interrogators: MATLAB errors fixed)."""
    if "E" not in ref:
        pytest.skip("reference made before glmv2plots_check had section E")
    err = _text(ref.E.run.get("error"))
    if not err:
        pytest.skip("MATLAB ran roisConfidenceInterval's Deconvolution path: compared in "
                    "test_rois_confidence_interval_deconvolution")
    assert "emptyEVcomponents" in err and _text(ref.E.run.get("errorId")) == \
        "MATLAB:nonExistentField"
    v, click, roi = mview
    bp = _ci_setup(ref, v, monkeypatch)
    for matlab in (True, False):
        (p,) = RC.rois_confidence_interval(v, bootstrap_params=bp, matlab=matlab, seed=1)
        assert np.asarray(p.actual).size and np.all(np.isfinite(p.actual))


# ==============================================================================================
# N. num2str
# ==============================================================================================
def test_num2str_matches_matlab(ref):
    """mlab.num2str -- the text of findMaxRoi's coordinates, glmPlot's contrast names,
    Combine/Transform's names, ... -- against MATLAB's num2str of glmv2plots_check's probes:
    integer vectors with negative numbers, powers of ten, NaN and Inf; other values in
    '%<d+7>.<d>g' fields; matrices (MATLAB's char matrix: its rows)."""
    if "N" not in ref:
        pytest.skip("reference made before glmv2plots_check recorded num2str (section N): run "
                    "glmv2plots_check again")
    wrong = []
    for x, rows in zip(as_list(ref.N.inputs), as_list(ref.N.outputs)):
        want = "\n".join(_text(r) for r in as_list(rows))
        a = np.asarray(x, dtype=float)
        got = mlab.num2str(a)
        if got != want:
            wrong.append(f"num2str({a.tolist()!r}): MATLAB {want!r}, port {got!r}")
    assert not wrong, f"{len(wrong)} of {len(as_list(ref.N.inputs))} probes differ:\n" + \
        "\n".join(wrong)


# ==============================================================================================
# D. the event-related session
# ==============================================================================================
def test_7t_snr_texts(ref, er_session_dir):
    if "computeTemporalSNR" not in ref.D:
        pytest.skip("glmv2plots_check was run without the event-related session")
    from mrpytools.roi.ops import load_roi
    open_session(er_session_dir)
    try:
        v = new_view()
        view_set(v, "curGroup", "Raw")
        view_set(v, "curScan", 1)
        for f in ("lMT", "rMT_oriActivation"):
            load_roi(v, [os.path.join(er_session_dir, "ROIs", f + ".mat")])
        want = _case(ref, "D", "computeTemporalSNR")
        rep = G.compute_temporal_snr(v, [], 1, 1, 1, 1, [], roi_list=[1, 2], scan_list=[1, 2],
                                     show=False)
        assert rep.text == _report(want.text)
        want = _case(ref, "D", "computeImageSNR")
        rep = G.compute_image_snr(v, [], 1, 1, 1, 1, [], white=2, grey=1, scan_list=[1, 2],
                                  show=False)
        assert rep.text == _report(want.text)
    finally:
        close_session()
