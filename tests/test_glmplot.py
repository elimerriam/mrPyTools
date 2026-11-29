"""Tests for GLM_v2's glmPlot (plot/glmplot.py): synthetic sessions whose GLM analysis is made
with the core's functions (make_design_matrix, get_glm_statistics) on data of known betas, every
number the figure shows computed again here independently (least squares, the standard errors'
formulas, the percent conversion, the FFT), MATLAB's colours and layout, the controls' callbacks,
the fixes of MATLAB's errors (each with its switch), and the derivation of the ROI standard
errors checked by simulation."""

import math

import numpy as np
import pytest

from _session_factory import make_session
from mrpytools import mlab
from mrpytools.analysis.glmv2 import (get_glm_statistics, hrf_deconvolution, hrf_double_gamma,
                                      make_contrast_names, make_design_matrix)
from mrpytools.core.mlr import mlr
from mrpytools.core.validate import isanalysis, isoverlay, isroi
from mrpytools.core.view import view_get, view_set
from mrpytools.io.matfile import MatStruct, MatStructArray
from mrpytools.mlab import cell_row
from mrpytools.plot import glmplot as GP

DIMS = (6, 5, 3)
JUNK, NFR, TR = 2, 120, 1.5
EVNAMES = ["a", "b", "c"]
CONTRASTS = np.array([[1.0, -1.0, 0.0], [0.0, 0.0, 1.0]])
ORANGE, GREEN, BLUE = (1.0, 165 / 255, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)


def _stimvol(n=NFR):
    return [np.arange(3, n - 15, 9.0), np.arange(6, n - 15, 11.0), np.arange(10, n - 15, 13.0)]


def _design(hrf, n_ev=3):
    sv = _stimvol()[:n_ev]
    d = MatStruct(hrf=hrf, tr=TR, stimvol=sv, stimNames=EVNAMES[:n_ev],
                  stimDurations=[np.ones(len(s)) for s in sv], designSupersampling=1.0,
                  dim=np.array([[*DIMS, NFR]], dtype=float))
    return make_design_matrix(d, MatStruct(scanParams=[MatStruct(acquisitionDelay=TR / 2)]), 0, 1)


def _scan_roi(v, voxels, name, color="red"):
    """An ROI in the scan's own voxels: getROICoordinates gives ``voxels``."""
    c = np.array([[float(p[i]) for p in voxels] for i in range(3)] + [[1.0] * len(voxels)])
    return isroi(MatStruct(name=name, voxelSize=np.asarray(view_get(v, "scanVoxelSize"),
                                                             float).reshape(1, 3),
                           xform=np.asarray(view_get(v, "scanXform"), float), coords=c,
                           color=color, sformCode=1.0))[1]


def _analysis(v, dm, data, params, name="GLM", kind="glmAnalStats", nan_voxels=(), extra=None):
    """The analysis glmAnalysis installs (its layout, glmAnalysis.m:619-716) for the design ``dm``
    fitted by get_glm_statistics to ``data`` (the scan's analysed frames)."""
    d = dm.copy(deep=False)
    d.data = data
    d.volumes = np.arange(1, NFR + 1, dtype=float).reshape(1, -1)
    d.emptyEVcomponents = None
    dd, out = get_glm_statistics(d, params, 0, "double", 1, warn=print)
    ehdr = np.array(dd.ehdr)
    s2 = np.array(dd.s2)
    r2 = np.array(out.r2, dtype=float)
    for p in nan_voxels:                  # voxels outside the analysed box: NaN, as MATLAB's
        ehdr[tuple(np.array(p) - 1)] = np.nan
        s2[tuple(np.array(p) - 1)] = np.nan
        r2[tuple(np.array(p) - 1)] = np.nan
    d1 = dm.copy(deep=False)
    for k in ("rdf", "mdf", "noiseModel"):
        if k in dd:
            d1[k] = dd[k]
    d1.ehdr, d1.s2 = ehdr, s2
    d1.EVnames = cell_row(GP._names(params.get("EVnames", EVNAMES)))
    d1.acquisitionDelay = TR / 2
    d1.actualhrf = dm.hrf
    d1.estimationSupersampling = 1.0
    d1.emptyEVcomponents = None
    if "contrasts" in params and np.size(params.contrasts):
        d1.contrasts = np.atleast_2d(np.asarray(params.contrasts, dtype=float))
    for k, val in (extra or {}).items():
        d1[k] = val
    ov = isoverlay(MatStruct(name="r2", groupName="Raw", function="glmAnalysis", params=MatStruct(),
                             range=np.array([[0.0, 1.0]]), clip=np.array([[0.0, 1.0]]),
                             data=cell_row([r2]), interrogator="glmPlot",
                             colormapType="setRangeToMax"))[1]
    an = isanalysis(MatStruct(name=name, type=kind, groupName="Raw", function="glmAnalysis",
                              reconcileFunction="defaultReconcileParams",
                              mergeFunction="defaultMergeParams", guiFunction="glmAnalysisGUI",
                              params=params, overlays=MatStructArray([ov]), curOverlay=1.0,
                              d=cell_row([d1])))[1]
    view_set(v, "newAnalysis", an)
    return d1, r2


def _params(**kw):
    p = MatStruct(saveName="GLM", contrasts=CONTRASTS, componentsToTest=np.ones((1, 1)),
                  componentsCombination="Add", tTestSide="Both", computeTtests=1.0,
                  numberContrasts=float(CONTRASTS.shape[0]), EVnames=cell_row(EVNAMES),
                  hrfModel="hrfDoubleGamma")
    for k, val in kw.items():
        p[k] = val
    return p


@pytest.fixture
def ses(tmp_path, monkeypatch):
    """A scan of 6 x 5 x 3 voxels, 2 junk frames (500 above the baseline) then 120 frames of a
    voxel-dependent baseline times (1 + (X b + noise)/100), X the canonical design of three EVs;
    its GLM analysis (two contrasts) and three ROIs."""
    rng = np.random.default_rng(7)
    _, hrf = hrf_double_gamma(None, TR, TR / 2, True)
    dm = _design(hrf)
    x = np.asarray(dm.scm)
    betas = rng.uniform(-2, 3, DIMS + (3,))
    baseline = 100 + 40 * rng.random(DIMS)
    y = np.einsum("tk,xyzk->xyzt", x, betas) + 0.6 * rng.standard_normal(DIMS + (NFR,))
    raw = baseline[..., None] * (1 + y / 100)
    junk = baseline[..., None] + 500 + rng.random(DIMS + (JUNK,))
    series = np.concatenate([junk, raw], axis=3).astype(np.float32)
    v = make_session(str(tmp_path / "s"), [series], junk=JUNK, tr=TR, monkeypatch=monkeypatch)
    del mlr.warn
    data = np.asarray(series[..., JUNK:], dtype=float)
    d1, r2 = _analysis(v, dm, data, _params(), nan_voxels=[(6, 5, 3)])
    view_set(v, "newROI", _scan_roi(v, [(2, 2, 2), (3, 2, 2), (2, 3, 2), (3, 3, 2), (2, 2, 3),
                                        (3, 3, 3), (4, 3, 3)], "ball"))
    view_set(v, "newROI", _scan_roi(v, [(5, 4, 3), (6, 5, 3), (6, 4, 3)], "edge", "green"))
    view_set(v, "newROI", _scan_roi(v, [(1, 1, 1)], "single", "blue"))
    yield dict(v=v, dm=dm, x=x, hrf=np.asarray(hrf, dtype=float), data=data, series=series,
               d=d1, r2=r2, betas=betas)
    mlr.reset()


# ----------------------------------------------------------------------------- independent
def _ols(ts, x):
    """The textbook OLS of percent-signal-change series (frames x voxels), independently."""
    mu = ts.mean(axis=0)
    p = 100 * (ts - mu) / mu
    b = np.linalg.lstsq(x, p, rcond=None)[0]
    res = p - x @ b
    rdf = x.shape[0] - x.shape[1] - 1
    s2 = (res ** 2).sum(axis=0) / rdf
    cov = np.linalg.inv(x.T @ x)
    return b, s2, cov, res, p


def _voxel(ses, x, y, z):
    ts = ses["data"][x - 1, y - 1, z - 1][:, None]
    b, s2, cov, res, p = _ols(ts, ses["x"])
    return b[:, 0], float(s2[0]), cov, res[:, 0], p[:, 0]


def _roi(v, name):
    return view_get(v, "roi", view_get(v, "roiNum", name))


def _time(n):
    return TR / 2 + TR * np.arange(n)


def _limits(values, ste):
    """makeScaleEditButton's YLim, glmPlot.m:375 and 772-775 transcribed: the second line's diff
    sees the minimum the first line lowered."""
    min_max = [np.nanmin(np.nanmin(values - ste)), np.nanmax(np.nanmax(values + ste))]
    min_max[0] = min_max[0] - .02 * np.diff(min_max)[0]
    min_max[1] = min_max[1] + .02 * np.diff(min_max)[0]
    min_max[0] = min(min_max[0], 0)
    return tuple(min_max)


# ==============================================================================================
# the voxel column
# ==============================================================================================
def test_voxel_column_numbers_colours_and_labels(ses):
    v = ses["v"]
    gp = GP.glm_plot(v, 1, 1, 2, 3, 2, [], show=False)
    b, s2, cov, _, _ = _voxel(ses, 2, 3, 2)
    se = np.sqrt(s2 * np.diag(cov))
    col = gp.columns[0]
    assert gp.name == "glmPlot: GLM"
    assert col.title == ["Voxel (2,3,2)", "r2=%.3f" % ses["r2"][1, 2, 1]]
    assert col.options == [GP.VOXEL_STE, GP.NO_ERROR_BARS]
    assert col.button == "Plot the time series for Voxel (2,3,2)"
    # the beta weights: a bar per EV in its colour, one black error bar object, the baseline
    a = col.axes["betas"]
    bars = [o for o in a.objects if o.kind == "bar"]
    assert [tuple(o.x) for o in bars] == [(1.0,), (2.0,), (3.0,)]
    np.testing.assert_allclose([o.y[0] for o in bars], b, rtol=1e-10)
    assert [o.color for o in bars] == [ORANGE, GREEN, BLUE]
    (eb,) = [o for o in a.objects if o.kind == "errorbar"]
    np.testing.assert_allclose(eb.err, se, rtol=1e-10)
    assert eb.color == (0, 0, 0) and a.xticks == []
    # the baseline across the bars' extent (get(XLim) after plotBetas), then MATLAB's automatic
    # limits, rounded out to its ticks -- 1 apart in a figure of one column (section F)
    (base,) = [o for o in a.objects if o.reference]
    assert tuple(base.x) == pytest.approx((-0.2, 4.2)) and a.xlim == (-1.0, 5.0)
    assert a.title == "Voxel (2,3,2)\nr2=%.3f" % ses["r2"][1, 2, 1]
    assert a.ylabel == "Beta\nEstimates"
    assert a.ylim == pytest.approx(_limits(b, se))
    assert col.scale_text[("betas", "max")] == mlab.num2str(a.ylim[1])
    # the contrasts
    a = col.axes["contrasts"]
    cb = CONTRASTS @ b
    cse = np.sqrt(s2 * np.einsum("ij,jk,ik->i", CONTRASTS, cov, CONTRASTS))
    bars = [o for o in a.objects if o.kind == "bar"]
    np.testing.assert_allclose([o.y[0] for o in bars], cb, rtol=1e-10)
    (eb,) = [o for o in a.objects if o.kind == "errorbar"]
    np.testing.assert_allclose(eb.err, cse, rtol=1e-10)
    assert a.ylabel == "Contrast\nEstimates"
    # the scaled HRFs: hrf * beta at rem(acquisitionDelay, tr) + tr*(0:n-1), exact zeros NaN
    a = col.axes["hdr"]
    hrf = ses["hrf"][:, 0]
    lines = [o for o in a.objects if o.kind == "line" and not o.reference]
    for k, line in enumerate(lines):
        want = hrf * b[k]
        want[want == 0] = np.nan
        np.testing.assert_allclose(line.y, want, rtol=1e-10)
        np.testing.assert_allclose(line.x, _time(hrf.size), rtol=1e-14)
        assert line.marker == "ov^"[k] and line.marker_edge == (0, 0, 0)
    # MATLAB's colours: the dashed baseline took SeriesIndex 1, so the lines are one colour on;
    # their markers keep the EV's colour
    assert [o.color for o in lines] == [GREEN, BLUE, ORANGE]
    assert [o.marker_face for o in lines] == [ORANGE, GREEN, BLUE]
    ebs = [o for o in a.objects if o.kind == "errorbar"]
    assert [o.color for o in ebs] == [GREEN, BLUE, ORANGE]          # SeriesIndex 5, 6, 7
    for k, o in enumerate(ebs):
        want = np.abs(hrf) * se[k]
        want[want == 0] = np.nan
        np.testing.assert_allclose(o.err, want, rtol=1e-10)
    ref = [o for o in a.objects if o.reference]
    assert len(ref) == 1 and ref[0].line_style == "--" and ref[0].series_index == 1
    assert a.xlim == pytest.approx((0.0, _time(hrf.size)[-1] + TR / 2))
    assert a.ylabel == "Scaled HRF\n% Signal change" and a.xlabel == ""
    # the contrasts' HRFs: two lines (SeriesIndex 2, 3), their error bars 4, 5 -- other colours
    a = col.axes["contrastHdr"]
    lines = [o for o in a.objects if o.kind == "line" and not o.reference]
    assert [o.color for o in lines] == [GREEN, BLUE]
    assert [o.color for o in a.objects if o.kind == "errorbar"] == [ORANGE, GREEN]
    for k, line in enumerate(lines):
        want = hrf * cb[k]
        want[want == 0] = np.nan
        np.testing.assert_allclose(line.y, want, rtol=1e-10)
    assert a.xlabel == "Time (sec)" and a.ylabel == "Scaled Contrast HRF\n% Signal change"
    # consistent colours: each line and error bar its EV's
    gp2 = GP.glm_plot(v, 1, 1, 2, 3, 2, [], show=False, consistent_colors=True)
    a = gp2.columns[0].axes["hdr"]
    assert [o.color for o in a.objects if o.kind == "line" and not o.reference] == \
        [ORANGE, GREEN, BLUE]
    assert [o.color for o in a.objects if o.kind == "errorbar"] == [ORANGE, GREEN, BLUE]


def test_figure_layout_and_legends(ses):
    """getSubplotPosition's grid: the voxel column 1.1 wide, each ROI 1, a gap of .1, the legends
    .4; the rows .8 (betas), .6 (contrasts), 1, 1 (the responses) -- in tenths and fifths."""
    v = ses["v"]
    gp = GP.glm_plot(v, 1, 1, 2, 2, 2, [_roi(v, "ball"), _roi(v, "single")], show=False)
    spec = gp.spec()
    assert (spec.nrows, spec.ncols) == (17, 11 + 10 + 10 + 1 + 4)
    where = {p.tag: (p.row, p.col, p.rowspan, p.colspan) for p in spec.panels}
    assert where["betas:0"] == (0, 0, 4, 11) and where["contrasts:0"] == (4, 0, 3, 11)
    assert where["hdr:1"] == (7, 11, 5, 10) and where["contrastHdr:2"] == (12, 21, 5, 10)
    assert where["legend:betas"] == (0, 32, 4, 4) and where["legend:contrastHdr"] == (12, 32, 5, 4)
    leg = {p.tag: p for p in spec.panels if p.tag.startswith("legend")}
    assert [t.label for t in leg["legend:betas"].traces] == EVNAMES
    assert [t.style for t in leg["legend:betas"].traces] == ["fill"] * 3
    names = make_contrast_names(CONTRASTS, EVNAMES)
    assert names == ["a VS b", "c"]
    assert [t.label for t in leg["legend:contrastHdr"].traces] == names
    assert all(p.axis_off for p in leg.values())
    assert spec.font_size == GP.FONT_SIZE
    # each entry shows its object as the voxel column draws it (MATLAB's legend(hHdr, EVnames)):
    # the line's colour and width, its marker with the EV's colour as face and a black edge
    for kind in ("hdr", "contrastHdr"):
        drawn = [t for t in spec.panel(kind + ":0").traces if t.style == "linepoints"]
        entries = leg["legend:" + kind].traces
        assert len(entries) == len(drawn) == (3 if kind == "hdr" else 2)
        for e, t in zip(entries, drawn):
            assert (e.style, e.color, e.width, e.symbol, e.markerfacecolor, e.edgecolor,
                    e.linestyle) == ("linepoints", t.color, t.width, t.symbol, t.markerfacecolor,
                                     t.edgecolor, t.linestyle)
    entries = leg["legend:hdr"].traces
    assert [e.color for e in entries] == [GREEN, BLUE, ORANGE]          # the lines' colours
    assert [e.markerfacecolor for e in entries] == [ORANGE, GREEN, BLUE]   # the EVs' (markers)
    assert all(e.edgecolor == (0, 0, 0) and e.width == GP.LINE_WIDTH for e in entries)
    assert [e.symbol for e in entries] == ["o", "v", "^"]
    bars = [t for t in spec.panel("betas:0").traces if t.style == "bars"]
    assert [e.color for e in leg["legend:betas"].traces] == [t.color for t in bars]


def test_figure_panels_show_the_objects(ses):
    v = ses["v"]
    gp = GP.glm_plot(v, 1, 1, 2, 3, 2, [], show=False)
    spec = gp.spec()
    p = spec.panel("hdr:0")
    assert p.hlines == [(0.0, (0, 0, 0), "--")]
    # three lines with their markers (one trace each, as MATLAB's line objects: the line's
    # colour and width, the marker's face in the EV's colour, a black edge) and three error bars
    # (segments with caps)
    styles = [t.style for t in p.traces]
    assert styles.count("linepoints") == 3 and styles.count("line") == 3
    lines = [o for o in gp.columns[0].axes["hdr"].objects if o.kind == "line" and not o.reference]
    drawn = [t for t in p.traces if t.style == "linepoints"]
    for o, t in zip(lines, drawn):
        assert (t.color, t.width, t.symbol, t.markerfacecolor, t.edgecolor) == \
            (o.color, GP.LINE_WIDTH, o.marker, o.marker_face, (0, 0, 0))
        np.testing.assert_array_equal(t.y, o.y)
    assert [t.markerfacecolor for t in drawn] == [ORANGE, GREEN, BLUE]
    bars = spec.panel("betas:0")
    assert [t.style for t in bars.traces] == ["bars"] * 3 + ["line"]
    assert bars.ylim == gp.columns[0].axes["betas"].ylim and bars.xticks == []
    # a second spec reuses every panel
    spec2 = gp.spec()
    assert all(a is b for a, b in zip(spec.panels, spec2.panels))


def test_scale_limits_widen_in_sequence():
    """glmPlot.m:772-773 lower the minimum by 2% of the range, then raise the maximum by 2% of
    the range from that lowered minimum; :775 keeps the minimum at most 0."""
    # [1, 3]: 1 - .02*2 = 0.96, then 3 + .02*(3 - 0.96) = 3.0408 (not 3.04); the minimum 0
    assert GP.scale_limits(np.array([1.0, 3.0]), np.zeros(2)) == pytest.approx((0.0, 3.0408),
                                                                               rel=1e-14)
    # [-2, 1] (errors 0.5 and 0): -2.5 - .02*3.5 = -2.57, then 1 + .02*(1 + 2.57) = 1.0714
    assert GP.scale_limits(np.array([-2.0, 1.0]), np.array([0.5, 0.0])) == \
        pytest.approx((-2.57, 1.0714), rel=1e-14)
    vals = np.array([[0.3, np.nan], [-1.2, 2.0]])
    ste = np.array([[0.1, 0.2], [np.nan, 0.4]])
    assert GP.scale_limits(vals, ste) == pytest.approx(_limits(vals, ste), rel=1e-14)
    assert GP.scale_limits(np.full(2, np.nan), np.zeros(2)) is None    # (MATLAB's YLim errors)
    # all error bars NaN on a contrast axes: maxSte = 0
    assert GP.scale_limits(np.array([1.0, 2.0]), np.full(2, np.nan), zero_if_all_nan=True) == \
        pytest.approx((0.0, 2.0 + .02 * (2.0 - 0.98)), rel=1e-14)


def test_matlab_automatic_limits_as_section_f_recorded():
    """MATLAB's automatic limits and ticks, modelled (GP.matlab_tick_step: the '%g' labels and a
    character's gap each must fit, GP.TICK_CHARS per figure width), give every automatic limit
    and tick list of the figures section F recorded (glmv2_check.m, R2025b): the bars' baseline
    across [-0.2, n+1.2], their x limits rounded out to ticks 1, 2 or 5 apart in figures of one,
    two and three columns; the HDR axes' ticks (limits [0 48]: 10 apart, 20 with three columns;
    [0 25.5]: 10 apart); an empty column's HDR axes around its baseline [0 49.5]: [0 60]."""
    assert GP.bar_extent(4) == pytest.approx((-0.2, 5.2))
    assert GP.axes_width(0, 0) == pytest.approx(1.05 / 1.6)       # getSubplotPosition, xMargin
    assert GP.axes_width(1, 2) == pytest.approx(0.95 / 3.6)
    # (ROI columns, column, bars, MATLAB's XLim)
    for n_rois, col, n, want in [(0, 0, 4, (-1, 6)), (0, 0, 5, (-1, 7)), (1, 0, 4, (-2, 6)),
                                 (1, 0, 5, (-2, 8)), (1, 1, 4, (-2, 6)), (1, 1, 5, (-2, 8)),
                                 (2, 0, 4, (-2, 6)), (2, 0, 5, (-5, 10)), (2, 1, 4, (-5, 10)),
                                 (2, 2, 5, (-5, 10))]:
        lo, hi = GP.bar_extent(n)
        assert GP.matlab_auto_limits(lo, hi, GP.axes_width(col, n_rois)) == want, (n_rois, col)
    # (ROI columns, column, the XLim set [0 hi], MATLAB's XTick)
    for n_rois, col, hi, want in [(0, 0, 48.0, [0, 10, 20, 30, 40]),
                                  (1, 0, 48.0, [0, 10, 20, 30, 40]),
                                  (1, 1, 48.0, [0, 10, 20, 30, 40]), (2, 0, 48.0, [0, 20, 40]),
                                  (2, 1, 48.0, [0, 20, 40]), (1, 0, 25.5, [0, 10, 20]),
                                  (1, 1, 25.5, [0, 10, 20])]:
        _step, ticks = GP.matlab_tick_step(0.0, hi, GP.axes_width(col, n_rois),
                                           tick_aligned=False)
        assert ticks == pytest.approx(want), (n_rois, col, hi)
    assert GP.matlab_auto_limits(0.0, 49.5, GP.axes_width(1, 1)) == (0.0, 60.0)
    assert GP.matlab_auto_limits(0.0, 0.0, 0.3) == (-1.0, 1.0)     # a flat line at 0


def test_legends_show_the_voxel_columns_objects(ses):
    """Four EVs worth of names on five contrasts: the contrasts take five colours; each legend
    entry is its voxel-column object as drawn -- with MATLAB's colours (each line one colour on
    from its markers) and with consistent colours; no legends when the voxel has no estimate
    (MATLAB makes them while finalizing the voxel column, which it skips then), even with an ROI
    column drawn."""
    v = ses["v"]
    contrasts = np.array([[1.0, 0, 0], [0, 2, 0], [1, -1, 0], [1, 1, 0], [1, -1, 1]])
    _analysis(v, ses["dm"], ses["data"], _params(contrasts=contrasts, numberContrasts=5.0),
              name="five", nan_voxels=[(6, 5, 3)])
    co = GP.figure_color_order(5)
    for consistent in (False, True):
        gp = GP.glm_plot(v, 1, 1, 2, 3, 2, [], show=False, consistent_colors=consistent)
        spec = gp.spec()
        for kind, n in (("hdr", 3), ("contrastHdr", 5)):
            lines = [o for o in gp.columns[0].axes[kind].objects
                     if o.kind == "line" and not o.reference]
            entries = spec.panel("legend:" + kind).traces
            assert len(entries) == len(lines) == n
            want = [tuple(co[k]) for k in range(n)] if consistent else \
                [tuple(co[(k + 1) % 5]) for k in range(n)]
            assert [e.color for e in entries] == [o.color for o in lines] == want
            assert [e.markerfacecolor for e in entries] == [tuple(co[k]) for k in range(n)]
            assert all(e.edgecolor == (0, 0, 0) and e.style == "linepoints" for e in entries)
        assert [t.label for t in spec.panel("legend:contrasts").traces] == gp.contrast_names
        assert [t.color for t in spec.panel("legend:contrasts").traces] == \
            [tuple(co[k]) for k in range(5)]
    for matlab in (False, True):
        gp = GP.glm_plot(v, 1, 1, 6, 5, 3, [_roi(v, "ball")], show=False, matlab=matlab)
        assert gp.columns[1].n_voxels and not gp.legends_made
        assert not [p for p in gp.spec().panels if p.tag.startswith("legend")]


# ==============================================================================================
# an ROI column and its standard errors
# ==============================================================================================
def test_roi_column_estimates_and_standard_errors(ses):
    v = ses["v"]
    roi = _roi(v, "ball")
    # the r2 clip is strict: the voxel whose r2 is the minimum is out at clip(1) = that value
    vox = [(2, 2, 2), (3, 2, 2), (2, 3, 2), (3, 3, 2), (2, 2, 3), (3, 3, 3), (4, 3, 3)]
    r2s = [ses["r2"][x - 1, y - 1, z - 1] for x, y, z in vox]
    lo = float(min(r2s))
    view_set(v, "overlayMin", lo, 1)
    gp = GP.glm_plot(v, 1, 1, 2, 2, 2, [roi], show=False)
    kept = [p for p, r in zip(vox, r2s) if r > lo]
    col = gp.columns[1]
    assert col.n_voxels == len(kept) == 6 and col.n_total == 7
    assert col.title == ["ROI ball (n=6/7)", "%f<r2<%f" % (lo, 1.0)]
    assert col.options == list(GP.ROI_STES) + [GP.NO_ERROR_BARS]
    assert col.button == "Plot the time series for ROI ball (n=6/7)"
    ts = np.stack([ses["data"][x - 1, y - 1, z - 1] for x, y, z in kept], axis=1)
    b, s2, cov, _, _ = _ols(ts, ses["x"])
    se = np.sqrt(np.outer(np.diag(cov), s2))                      # EVs x voxels
    n = len(kept)
    bars = [o for o in col.axes["betas"].objects if o.kind == "bar"]
    np.testing.assert_allclose([o.y[0] for o in bars[:3]], b.mean(axis=1), rtol=1e-10)
    ebs = col.ste_objects
    np.testing.assert_allclose(ebs[1][0].err, se.mean(axis=1), rtol=1e-10)
    np.testing.assert_allclose(ebs[2][0].err, b.std(axis=1, ddof=1) / math.sqrt(n), rtol=1e-10)
    np.testing.assert_allclose(ebs[3][0].err, np.sqrt((se ** 2).mean(axis=1) / n), rtol=1e-10)
    # MATLAB leaves out the 1/n of the third
    gpm = GP.glm_plot(v, 1, 1, 2, 2, 2, [roi], show=False, fix_roi_ste=False)
    np.testing.assert_allclose(gpm.columns[1].ste_objects[3][0].err,
                               np.sqrt((se ** 2).mean(axis=1)), rtol=1e-10)
    # the contrasts' and the responses' too
    cse = np.sqrt(np.outer(np.einsum("ij,jk,ik->i", CONTRASTS, cov, CONTRASTS), s2))
    np.testing.assert_allclose(ebs[3][1].err, np.sqrt((cse ** 2).mean(axis=1) / n), rtol=1e-10)
    hrf = ses["hrf"][:, 0]
    hdr_eb = {k: [o for o in ebs[k] if o in col.axes["hdr"].objects] for k in (1, 2, 3)}
    # the voxels' responses hrf * b and their standard errors |hrf| * se, exact zeros NaN
    resp = hrf[:, None, None] * b[None, :, :]                       # samples x EVs x voxels
    resp_se = np.abs(hrf)[:, None, None] * se[None, :, :]
    resp[resp == 0] = np.nan
    resp_se[resp_se == 0] = np.nan
    for k in range(3):                                              # every EV, every choice
        np.testing.assert_allclose(hdr_eb[1][k].err, resp_se[:, k].mean(axis=1), rtol=1e-10)
        np.testing.assert_allclose(hdr_eb[2][k].err, resp[:, k].std(axis=1, ddof=1) / math.sqrt(n),
                                   rtol=1e-10)
        np.testing.assert_allclose(hdr_eb[3][k].err,
                                   np.sqrt((resp_se[:, k] ** 2).mean(axis=1) / n), rtol=1e-10)
    # only the first choice is shown at first
    assert all(o.visible for o in ebs[1]) and not any(o.visible for o in ebs[2] + ebs[3])
    # the voxels' titles and labels: only the voxel column has y labels
    assert col.axes["betas"].ylabel == "" and col.axes["contrastHdr"].xlabel == "Time (sec)"


def test_roi_without_voxel_in_the_clip_or_outside(ses):
    """An ROI with no voxel in the clip: MATLAB's loop draws nothing, keeps the previous column's
    title (the voxel's) and error-bar names (section F, without an error); the port titles it
    'ROI name (n=0/N)'. Its axes keep MATLAB's automatic limits: [0 1] for an empty axes, around
    the baseline for an HDR axes. An ROI whose voxels have no estimate is the same; one whose
    voxels all lie outside the scan too (3 x 0 coordinates, no error in MATLAB); an ROI without
    voxels -- getROICoordinates' [] -- makes MATLAB's glmPlot.m:173 fail (matlab=True raises).
    A voxel outside the analysis leaves its column empty, as MATLAB's (its loop over the
    error-bar choices runs no time)."""
    v = ses["v"]
    view_set(v, "overlayMin", 0.999, 1)
    gp = GP.glm_plot(v, 1, 1, 2, 2, 2, [_roi(v, "single")], show=False)
    col = gp.columns[1]
    assert col.n_voxels == 0 and col.n_total == 1
    assert col.title[0] == "ROI single (n=0/1)" and col.options == [GP.NO_ERROR_BARS]
    assert not [o for a in col.axes.values() for o in a.objects if not o.reference]
    assert col.axes["betas"].xlim == col.axes["betas"].ylim == (0.0, 1.0)
    (base,) = col.axes["hdr"].objects                               # the baseline alone
    base_end = float(base.x[1])
    assert col.axes["hdr"].xlim == GP.matlab_auto_limits(0.0, base_end, col.axes["hdr"].width)
    assert col.axes["hdr"].ylim == (-1.0, 1.0) and col.axes["hdr"].xlim[1] >= base_end
    gpm = GP.glm_plot(v, 1, 1, 2, 2, 2, [_roi(v, "single")], show=False, matlab=True)
    assert gpm.columns[1].title == gpm.columns[0].title            # MATLAB's stale title
    assert gpm.columns[1].button == "Plot the time series for Voxel (2,2,2)"
    assert gpm.columns[1].options == [GP.VOXEL_STE, GP.NO_ERROR_BARS]
    with pytest.raises(GP.MatlabError, match="Root"):            # makeVisible: all zeros
        gpm.make_visible(1, 1)
    view_set(v, "overlayMin", 0.0, 1)
    view_set(v, "newROI", _scan_roi(v, [(9, 9, 9)], "outside"))
    for matlab in (False, True):
        gpo = GP.glm_plot(v, 1, 1, 2, 2, 2, [_roi(v, "outside")], show=False, matlab=matlab)
        assert gpo.columns[1].n_voxels == gpo.columns[1].n_total == 0
    view_set(v, "newROI", _scan_roi(v, [], "nothing"))
    gpn = GP.glm_plot(v, 1, 1, 2, 2, 2, [_roi(v, "nothing")], show=False)
    assert gpn.columns[1].title[0] == "ROI nothing (n=0/0)"
    with pytest.raises(GP.MatlabError, match="Index in position 1"):
        GP.glm_plot(v, 1, 1, 2, 2, 2, [_roi(v, "nothing")], show=False, matlab=True)
    gp = GP.glm_plot(v, 1, 1, 6, 5, 3, [], show=False)              # NaN s2: no estimate
    col = gp.columns[0]
    assert col.options == [GP.NO_ERROR_BARS] and col.title[1] == "r2=NaN"
    assert not [o for a in col.axes.values() for o in a.objects if not o.reference]
    gpm = GP.glm_plot(v, 1, 1, 6, 5, 3, [], show=False, matlab=True)
    assert gpm.columns[0].options == [GP.VOXEL_STE, GP.NO_ERROR_BARS]   # (choosing it fails)
    gp.spec()                                                      # still draws


# ==============================================================================================
# the controls
# ==============================================================================================
def test_error_bar_popup_scale_edits_and_dialog(ses, headless_ui):
    v = ses["v"]
    gp = GP.glm_plot(v, 1, 1, 2, 2, 2, [_roi(v, "ball")], show=False)
    col = gp.columns[1]
    gp.make_visible(col, 2)
    assert not any(o.visible for o in col.ste_objects[1] + col.ste_objects[3])
    assert all(o.visible for o in col.ste_objects[2])
    gp.make_visible(col, 4)                                        # 'No error bars'
    assert not any(o.visible for objs in col.ste_objects.values() for o in objs)
    # the voxel's popup works (MATLAB's errors on the zeros of its handle array)
    gp.make_visible(0, 2)
    assert not any(o.visible for o in gp.columns[0].ste_objects[1])
    gp.make_visible(0, 1)
    assert all(o.visible for o in gp.columns[0].ste_objects[1])
    # matlab=True: makeVisible walks hEhdrSte, hiding the voxel's error bars, and errors on its
    # first 0 (the root) before showing any -- they cannot come back (section F); an ROI's
    # array is full: its popup works
    gpm = GP.glm_plot(v, 1, 1, 2, 2, 2, [_roi(v, "ball")], show=False, matlab=True)
    assert gpm.columns[0].handles.shape == (5, 2, 3)               # EVs + contrasts, 2, 3
    for value in (2, 1):
        with pytest.raises(GP.MatlabError, match="for class Root"):
            gpm.make_visible(0, value)
        assert not any(o.visible for o in gpm.columns[0].ste_objects[1])
    gpm.make_visible(1, 3)
    roi_ebs = gpm.columns[1].ste_objects
    assert all(o.visible for o in roi_ebs[3])
    assert not any(o.visible for o in roi_ebs[1] + roi_ebs[2])
    gp.make_visible(0, 2)
    # changeScale
    a = gp.columns[0].axes["hdr"]
    lo = a.ylim[0]
    assert gp.change_scale(0, "hdr", "max", "2.5")
    assert a.ylim == (lo, 2.5)
    with pytest.warns(UserWarning, match="minimum must be below"):
        assert not gp.change_scale(0, "hdr", "min", "3")           # min above max: no change
    with pytest.warns(UserWarning, match="is not a number"):
        assert not gp.change_scale(0, "hdr", "min", "abc")
    assert a.ylim == (lo, 2.5)
    # the dialog's rows and its callback
    info = gp.params_info()
    names = [r[0] for r in info]
    assert names[:2] == ["Error bars (voxel)", "Beta max (voxel)"]
    assert "Contrast HDR min (ROI ball)" in names and "tseries1" in names
    gp2 = GP.glm_plot(v, 1, 1, 2, 2, 2, [_roi(v, "ball")], show=False)
    gp2.show()
    fig = headless_ui.figures[-1]
    assert fig.spec.name == "glmPlot: GLM"
    vals = gp2.defaults()
    before = gp2.spec()
    vals["Error bars (ROI ball)"] = GP.ROI_STES[1]
    gp2.dialog_callback(vals)
    assert gp2.columns[1].value == 2
    after = fig.spec
    # only the ROI column's panels were redrawn
    for p, q in zip(before.panels, after.panels):
        assert (p is q) == (not p.tag.endswith(":1"))
    vals["HDR max (voxel)"] = "3"
    gp2.dialog_callback(vals)
    assert gp2.columns[0].axes["hdr"].ylim[1] == 3.0
    gp2.close()
    assert fig.closed


def test_time_series_figure_of_a_voxel(ses, headless_ui):
    v = ses["v"]
    gp = GP.glm_plot(v, 1, 1, 2, 3, 2, [], show=False)
    tp = gp.plot_time_series(0)
    assert headless_ui.figures[-1].spec.name == "Voxel 2,3,2 Time Series"
    b, _, _, res, p = _voxel(ses, 2, 3, 2)
    x = ses["x"]
    np.testing.assert_allclose(tp.actual, p, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(tp.model, x @ np.asarray(ses["d"].ehdr)[1, 2, 1, :, 0], rtol=1e-9)
    np.testing.assert_allclose(tp.time, _time(NFR), rtol=1e-14)
    np.testing.assert_allclose(tp.frequencies, np.arange(NFR // 2) / NFR / TR, rtol=1e-14)
    np.testing.assert_allclose(tp.fft_half(tp.actual), np.abs(np.fft.fft(p))[:NFR // 2],
                               rtol=1e-9, atol=1e-9)
    assert tp.legend_strings == EVNAMES + ["Actual Time Series", "Model Time Series"]
    spec = tp.spec()
    ts = spec.panel("tseries")
    assert ts.xlim == (0.0, float(math.ceil(_time(NFR)[-1] + 1)))
    lo, hi = p.min(), p.max()
    # plotStims.m:46-47: the bottom lowered by a fifth of the range, then the top raised by a
    # fifth of the range from that bottom (section F's figures: +24% of the series' range)
    assert ts.ylim == pytest.approx((lo - .2 * (hi - lo), hi + .24 * (hi - lo)))
    assert [t.style for t in ts.traces][:3] == ["fill"] * 3
    assert spec.panel("fft").xlim == (0.0, 1 / TR / 2)
    # an EV unchecked: the model without it, the actual series without its model
    vals = {"a": 0, "b": 1, "c": 1, GP.SUBTRACT: 1}
    tp.callback(vals)
    np.testing.assert_allclose(tp.model, x[:, 1:] @ b[1:], rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(tp.actual, p - x[:, 0] * b[0], rtol=1e-6, atol=1e-8)
    tp.callback({"a": 0, "b": 0, "c": 0, GP.SUBTRACT: 1})
    np.testing.assert_allclose(tp.actual, res, rtol=1e-6, atol=1e-8)   # the residuals
    np.testing.assert_allclose(tp.model, 0, atol=1e-12)
    tp.callback({"a": 0, "b": 0, "c": 0, GP.SUBTRACT: 0})
    np.testing.assert_allclose(tp.actual, p, rtol=1e-9, atol=1e-9)
    assert [r[0] for r in tp.params_info()] == EVNAMES + [GP.SUBTRACT]
    from mrpytools.core.paramsinfo import defaults_of, parse_params_info
    assert defaults_of(parse_params_info(tp.params_info()))[GP.SUBTRACT] == 0   # as left
    rows = parse_params_info(gp.params_info())
    push = next(p for p in rows if p.kind == "pushbutton")
    assert push.button_string == "Plot the time series for Voxel (2,3,2)" and callable(push.callback)
    n_before = len(headless_ui.figures)
    push.callback()                                     # the button: a new time-series window
    assert len(headless_ui.figures) == n_before + 1


def test_time_series_matlab_percent_and_fft_frequencies(ses):
    """MATLAB converts with the mean of every frame, the bright junk frames included, then drops
    them; and pairs FFT component k with frequency k/(n tr)."""
    v = ses["v"]
    gp = GP.glm_plot(v, 1, 1, 2, 3, 2, [], show=False, matlab=True)
    tp = gp.plot_time_series(0, show=False)
    allf = np.asarray(ses["series"][1, 2, 1], dtype=float)
    want = (allf - allf.mean()) / allf.mean() * 100
    np.testing.assert_allclose(tp.actual, want[JUNK:], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(tp.frequencies, np.arange(1, NFR // 2 + 1) / NFR / TR)
    # the shift against the model: the series' mean over the analysed frames is not 0
    assert abs(tp.actual.mean()) > 1.0


def test_time_series_of_an_roi(ses):
    """The fixed series is the mean of the voxels' own percent series over the voxels that have
    an estimate: the model averages their estimates, so actual - model is exactly the mean of
    their residuals. MATLAB takes the percent of the mean raw series over every voxel with a
    time series (here one without an estimate, (6,5,3), is in the ROI)."""
    v = ses["v"]
    roi = _roi(v, "edge")
    gp = GP.glm_plot(v, 1, 1, 5, 4, 3, [roi], show=False)
    tp = gp.plot_time_series(1, show=False)
    # the title says how many voxels are averaged (MATLAB's says none)
    assert tp.title == "ROI edge Time Series (n=2)" and tp.n_voxels == 2
    vox = [(5, 4, 3), (6, 4, 3)]
    ts = np.stack([ses["data"][x - 1, y - 1, z - 1] for x, y, z in vox], axis=1)
    b, _, _, res, p = _ols(ts, ses["x"])
    np.testing.assert_allclose(tp.actual, p.mean(axis=1), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(tp.actual0 - tp.model0, res.mean(axis=1), atol=1e-6)
    gpm = GP.glm_plot(v, 1, 1, 5, 4, 3, [roi], show=False, fix_tseries=False)
    tpm = gpm.plot_time_series(1, show=False)
    assert tpm.title == "ROI edge Time Series"                     # MATLAB's
    allv = np.stack([np.asarray(ses["series"][x - 1, y - 1, z - 1], dtype=float)
                     for x, y, z in [(5, 4, 3), (6, 4, 3), (6, 5, 3)]], axis=0).mean(axis=0)
    want = (allv - allv.mean()) / allv.mean() * 100
    np.testing.assert_allclose(tpm.actual, want[JUNK:], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(tpm.ehdr, tp.ehdr, rtol=1e-12)     # nanmean: the same voxels


def test_time_series_checkboxes_go_with_the_evs_drawn_and_legend_styles():
    """An EV without events has no patch, so no legend entry and no checkbox: the checkboxes are
    those of the EVs drawn, the k-th checkbox the k-th EV drawn (MATLAB's plotModelTSeries pairs
    the k-th checkbox with the k-th EV, drawn or not: unchecking 'c' would take EV b out); the
    EV without a checkbox stays in the model. The legend's samples carry the lines' styles:
    'k.-', '--r' and plotStims' ':k' run transitions."""
    n, tr = 60, 2.0
    rng = np.random.default_rng(5)
    scm = np.zeros((n, 3))
    for k, onsets in ((0, (6, 20)), (2, (31, 45))):
        for o in onsets:
            scm[o - 1:o + 3, k] = [0.2, 1.0, 0.6, 0.2]
    scm[10:14, 1] = 0.5               # (EV b's column: not from its events -- it has none)
    ehdr = np.array([[2.0], [5.0], [-1.0]])
    d = MatStruct(tr=tr, nhdr=3.0, stimvol=[np.array([6.0, 20.0]), np.zeros(0),
                                            np.array([31.0, 45.0])],
                  stimNames=["a", "b", "c"], scm=scm, runTransitions=np.array([[1, 30], [31, 60]]))
    actual = scm @ ehdr[:, 0] + rng.standard_normal(n)
    tp = GP.TSeriesPlot(dict(title="t", n_voxels=1, actual=actual, ehdr=ehdr), d)
    assert tp.drawn == [0, 2] and tp.ev_labels == ["a", "c"]
    assert [r[0] for r in tp.params_info()] == ["a", "c", GP.SUBTRACT]
    assert tp.legend_strings == ["a", "c", "Actual Time Series", "Model Time Series",
                                 "Run transitions"]
    tp.callback({"a": 1, "c": 0, GP.SUBTRACT: 1})                   # 'c' unchecked
    assert list(tp.which_evs()) == [True, True, False]               # b: no checkbox, kept
    np.testing.assert_allclose(tp.model, scm[:, :2] @ ehdr[:2, 0], rtol=1e-12)
    np.testing.assert_allclose(tp.actual, actual - scm[:, 2] * ehdr[2, 0], rtol=1e-12)
    tp.callback({"a": 0, "c": 1, GP.SUBTRACT: 0})
    np.testing.assert_allclose(tp.model, scm[:, 1:] @ ehdr[1:, 0], rtol=1e-12)
    np.testing.assert_allclose(tp.actual, actual, rtol=1e-12)
    legend = tp.spec().panel("legend")
    look = {t.label: (t.style, t.color, t.linestyle) for t in legend.traces}
    assert look["Actual Time Series"] == ("linepoints", (0, 0, 0), "-")
    assert look["Model Time Series"] == ("line", (1, 0, 0), "--")
    assert look["Run transitions"] == ("line", (0, 0, 0), ":")
    assert [look[k][0] for k in ("a", "c")] == ["fill", "fill"]
    model = [t for t in tp.spec().panel("tseries").traces if t.style == "line"]
    assert model and model[-1].linestyle == "--"                    # drawn '--r' too


def test_time_series_matlab_legend_and_no_checkbox():
    """matlab=True: legendString(h>0) (glmPlot.m:560) on plotStims' hStims picks no EV when they
    are graphics objects -- its first pattern drawn holding one EV (section F: no error, no EV
    in the legend) -- and the EVs drawn when it holds several (a double array of handles), the
    callback then failing where it places the EV checkboxes (:619-620). No EV checkbox either
    way, so 'Subtract' takes the whole model (whichEVs = []). Fixed: every EV drawn in the
    legend, with its checkbox."""
    n, tr = 60, 2.0
    rng = np.random.default_rng(3)
    scm = rng.standard_normal((n, 3))
    ehdr = np.array([[2.0], [5.0], [-1.0]])
    actual = scm @ ehdr[:, 0] + rng.standard_normal(n)
    data = dict(title="t", n_voxels=1, actual=actual, ehdr=ehdr)
    d = MatStruct(tr=tr, nhdr=3.0, stimvol=[np.array([6.0, 20.0]), np.zeros(0),
                                            np.array([31.0, 45.0])],
                  stimNames=["a", "b", "c"], scm=scm, runTransitions=np.array([[1, 30], [31, 60]]))
    tp = GP.TSeriesPlot(data, d, matlab=True)            # patterns [0 0 1] (c alone), [1 0 0]
    assert tp.drawn == [0, 2] and tp.ev_labels == [] and tp.matlab_error is None
    assert tp.legend_strings == ["Actual Time Series", "Model Time Series", "Run transitions"]
    assert [t.label for t in tp.spec().panel("legend").traces] == tp.legend_strings
    assert [r[0] for r in tp.params_info()] == [GP.SUBTRACT]
    tp.callback({GP.SUBTRACT: 0})
    np.testing.assert_allclose(tp.actual, actual, rtol=1e-12)
    np.testing.assert_allclose(tp.model, scm @ ehdr[:, 0], rtol=1e-12)
    tp.callback({GP.SUBTRACT: 1})
    np.testing.assert_allclose(tp.actual, actual - scm @ ehdr[:, 0], rtol=1e-12, atol=1e-12)
    d2 = d.copy(deep=False)                               # b with c first: [0 1 1], [1 0 0]
    d2.stimvol = [np.array([6.0, 20.0]), np.array([31.0, 45.0]), np.array([31.0, 45.0])]
    tp2 = GP.TSeriesPlot(data, d2, matlab=True)
    assert tp2.legend_strings[:3] == ["a", "b", "c"] and tp2.ev_labels == []
    assert tp2.matlab_error.startswith("Index exceeds")
    fixed = GP.TSeriesPlot(data, d2)
    assert fixed.ev_labels == ["a", "b", "c"] and fixed.matlab_error is None
    assert GP.TSeriesPlot(data, d).legend_strings[:2] == ["a", "c"]


# ==============================================================================================
# the deconvolution under the responses
# ==============================================================================================
def _install_deconvolution(ses, name="deconv", evnames=EVNAMES):
    v = ses["v"]
    hp, hrf = hrf_deconvolution(MatStruct(hdrlenS=9.0), TR, TR / 2, True)
    dm = _design(hrf)
    params = _params(saveName=name, hrfModel="hrfDeconvolution", contrasts=np.zeros((0, 3)),
                     numberContrasts=0.0, computeTtests=0.0,
                     componentsToTest=np.ones((1, np.asarray(hrf).shape[1])),
                     EVnames=cell_row(evnames))
    params.rmfield("contrasts")
    return _analysis(v, dm, ses["data"], params, name=name, kind="deconvAnal")


def test_deconvolution_drawn_hidden_and_the_toggles(ses):
    v = ses["v"]
    dd, _ = _install_deconvolution(ses)
    view_set(v, "curAnalysis", 1)
    gp = GP.glm_plot(v, 1, 1, 2, 3, 2, [_roi(v, "ball")], show=False)
    assert gp.plot_deconvolution and gp.has_toggles
    assert len(gp.deconv_lines) == 2 * (3 + 2)        # the voxel's and the ROI's, EVs and contrasts
    assert not any(o.visible for o in gp.deconv_lines)
    assert all(o.marker_face is None and o.marker_edge is None for o in gp.deconv_lines)
    a = gp.columns[0].axes["hdr"]
    dlines = [o for o in a.objects if o in gp.deconv_lines]
    n = np.asarray(dd.ehdr).shape[4]
    np.testing.assert_allclose(dlines[0].y, np.asarray(dd.ehdr)[1, 2, 1, 0, :], rtol=1e-10)
    assert a.xlim[1] == pytest.approx(max(_time(n)[-1], _time(ses["hrf"].shape[0])[-1]) + TR / 2)
    # (the contrasts' deconvolution: the deconvolution's params get the GLM's contrasts)
    c = gp.columns[0].axes["contrastHdr"]
    assert len([o for o in c.objects if o in gp.deconv_lines]) == 2
    gp.toggle_deconvolution(True)
    assert all(o.visible for o in gp.deconv_lines)
    gp.toggle_estimated(False)
    assert not any(o.visible for o in gp.ehdr_lines)
    assert all(o.visible for o in gp.columns[0].ste_objects[1])   # the error bars stay
    rows = [r[0] for r in gp.params_info()]
    assert rows[-2:] == ["Show deconvoluted HDR", "Show estimated HDR"]
    # other EV names: a warning, no deconvolution
    _install_deconvolution(ses, "other", ["x", "y", "z"])
    view_set(v, "curAnalysis", 1)


def test_several_deconvolutions_ask_and_mismatched_names(ses, headless_ui, monkeypatch):
    v = ses["v"]
    _install_deconvolution(ses, "deconvA")
    _install_deconvolution(ses, "deconvB", ["x", "y", "z"])
    view_set(v, "curAnalysis", 1)
    gp = GP.glm_plot(v, 1, 1, 2, 3, 2, [], show=False)              # headless: none chosen
    assert not gp.plot_deconvolution
    calls = []

    def pick(title, items, pre=None, **kw):
        calls.append(list(items))
        return [2]
    monkeypatch.setattr(mlr.ui, "select_from_list", pick)
    with pytest.warns(UserWarning, match="incompatible"):
        gp = GP.glm_plot(v, 1, 1, 2, 3, 2, [], show=False)
    assert calls == [["deconvA", "deconvB"]] and not gp.plot_deconvolution
    assert "(glmPlot) Name of EVs in deconvolution and GLM analyses are incompatible." in \
        headless_ui.warnings
    monkeypatch.setattr(mlr.ui, "select_from_list", lambda *a, **k: None)
    assert GP.glm_plot(v, 1, 1, 2, 3, 2, [], show=False) is None    # cancelled: MATLAB returns


# ==============================================================================================
# several HRF components, bootstrap intervals, old analyses
# ==============================================================================================
def test_two_components_error_bars_at_the_bars(ses):
    v = ses["v"]
    hp, hrf = hrf_double_gamma(MatStruct(includeDerivative=1), TR, TR / 2, True)
    dm = _design(hrf)
    params = _params(componentsToTest=np.ones((1, 2)), componentsCombination="Or")
    _analysis(v, dm, ses["data"], params, name="deriv")
    gp = GP.glm_plot(v, 1, 1, 2, 3, 2, [], show=False)
    a = gp.columns[0].axes["betas"]
    bars = [o for o in a.objects if o.kind == "bar" and o.visible]
    assert len(bars) == 3 and a.xticks == [1, 2] and a.xlim == (-1.0, 4.0)
    gw = min(0.8, 3 / 4.5)
    for k, o in enumerate(bars):
        np.testing.assert_allclose(o.x_end, np.array([1.0, 2.0]) + (k + 1 - 2) * gw / 3)
    ebs = [o for o in a.objects if o.kind == "errorbar"][:3]
    for o, bar in zip(ebs, bars):
        np.testing.assert_allclose(o.x, bar.x_end)
        np.testing.assert_allclose(o.y, bar.y)
    # MATLAB stores two error bar objects into three slots: an error
    with pytest.raises(GP.MatlabError):
        GP.glm_plot(v, 1, 1, 2, 3, 2, [], show=False, matlab=True)
    # 'Or' contrasts are per component as well
    c = gp.columns[0].axes["contrasts"]
    assert len([o for o in c.objects if o.kind == "bar" and o.visible]) == 2


def test_one_ev_with_two_components_is_one_series(ses):
    """One EV with an HRF and its derivative: plotBetas' ``bar(econt')`` of a vector draws one
    ungrouped series -- a bar of width 0.8 at each component, 1 and 2 -- not grouped bars; the
    error bars sit on the bars (MATLAB stores the two error bar objects into one slot: an
    error)."""
    v = ses["v"]
    _, hrf = hrf_double_gamma(MatStruct(includeDerivative=1), TR, TR / 2, True)
    dm = _design(hrf, n_ev=1)
    params = _params(componentsToTest=np.ones((1, 2)), componentsCombination="Or",
                     contrasts=np.array([[1.0]]), numberContrasts=1.0,
                     EVnames=cell_row(["a"]))
    _analysis(v, dm, ses["data"], params, name="oneEV")
    gp = GP.glm_plot(v, 1, 1, 2, 3, 2, [], show=False)
    a = gp.columns[0].axes["betas"]
    (bar,) = [o for o in a.objects if o.kind == "bar" and o.visible]
    np.testing.assert_array_equal(bar.x_end, [1.0, 2.0])
    assert bar.bar_draw_width == 0.8 and a.xticks == [1, 2]
    b, _, _, _, _ = _voxel_design(ses, np.asarray(dm.scm), 2, 3, 2)
    np.testing.assert_allclose(bar.y, b, rtol=1e-10)
    (eb,) = [o for o in a.objects if o.kind == "errorbar" and o.visible]
    np.testing.assert_array_equal(eb.x, [1.0, 2.0])
    (t,) = [t for t in gp.spec().panel("betas:0").traces if t.style == "bars"]
    assert t.width == 0.8
    with pytest.raises(GP.MatlabError):
        GP.glm_plot(v, 1, 1, 2, 3, 2, [], show=False, matlab=True)


def _voxel_design(ses, x, vx, vy, vz):
    ts = ses["data"][vx - 1, vy - 1, vz - 1][:, None]
    b, s2, cov, res, p = _ols(ts, x)
    return b[:, 0], float(s2[0]), cov, res[:, 0], p[:, 0]


def test_old_analyses_without_components_combination(ses):
    """Params without componentsCombination (convertOldGlmParams never adds one) on an analysis
    with an HRF and its derivative: MATLAB's getEstimates reshapes nhdr x 2 betas into nhdr
    values (an error); the port takes the components as GLM_v2's, combined 'Or' with each
    tested -- the statistics dialog's default, and eventRelatedGlm's contrast at each component
    -- so a contrast is estimated at each component, not as the sum of the canonical and the
    derivative betas ('Add'). eventRelatedGlm's text contrasts ('All') are dropped."""
    v = ses["v"]
    _, hrf = hrf_double_gamma(MatStruct(includeDerivative=1), TR, TR / 2, True)
    dm = _design(hrf)
    _analysis(v, dm, ses["data"], _params(componentsToTest=np.ones((1, 2)),
                                          componentsCombination="Or"), name="deriv")
    an = view_get(v, "analysis").copy(deep=False)
    old = an.params.copy(deep=False)
    old.rmfield("componentsCombination")
    old.rmfield("componentsToTest")
    an.params, an.name = old, "oldDeriv"
    view_set(v, "newAnalysis", isanalysis(an)[1])
    gp = GP.glm_plot(v, 1, 1, 2, 3, 2, [], show=False)
    assert gp.est_params.componentsCombination == "Or"
    np.testing.assert_array_equal(gp.est_params.componentsToTest, [[1.0, 1.0]])
    b, _, _, _, _ = _voxel_design(ses, np.asarray(dm.scm), 2, 3, 2)
    can, der = b[0::2], b[1::2]                       # (the design's columns: EV-major)
    hrf = np.asarray(hrf, dtype=float)
    lines = [o for o in gp.columns[0].axes["hdr"].objects if o.kind == "line" and not o.reference]
    for k, line in enumerate(lines):
        want = hrf @ np.array([can[k], der[k]])
        want[want == 0] = np.nan
        np.testing.assert_allclose(line.y, want, rtol=1e-9)
    bars = [o for o in gp.columns[0].axes["contrasts"].objects if o.kind == "bar"]
    assert len(bars) == 2                             # a series per contrast, a group per component
    for i, bar in enumerate(bars):
        np.testing.assert_allclose(bar.y, [CONTRASTS[i] @ can, CONTRASTS[i] @ der], rtol=1e-9)
    with pytest.raises(ValueError):                   # MATLAB's reshape error
        GP.glm_plot(v, 1, 1, 2, 3, 2, [], show=False, matlab=True)
    # eventRelatedGlm's params: contrast 'All' (a popup's text), no d.contrasts
    an = view_get(v, "analysis").copy(deep=False)
    old = an.params.copy(deep=False)
    old.rmfield("contrasts")
    old.contrast = "All"
    d = an.d[0].copy(deep=False) if isinstance(an.d, list) else \
        np.ravel(an.d)[0].copy(deep=False)
    d.rmfield("contrasts")
    an.params, an.name, an.d = old, "eventRelatedGlm", cell_row([d])
    view_set(v, "newAnalysis", isanalysis(an)[1])
    for matlab in (False, True):
        try:
            gp = GP.glm_plot(v, 1, 1, 2, 3, 2, [], show=False, matlab=matlab)
        except ValueError:
            assert matlab                             # (the reshape of two components)
            continue
        assert gp.number_contrasts == 0 and "contrasts" not in gp.est_params
        assert "contrasts" not in gp.columns[0].axes


def test_get_estimates_of_no_voxel_with_contrasts(ses):
    """getEstimates of no voxel with contrasts ('Add', and 'Or' with two components tested):
    empty estimates of the right shapes (the reshapes' [] cannot be inferred from a size of 0)."""
    from mrpytools.analysis.glmv2 import get_estimates
    d = ses["d"]
    e, idx = get_estimates(d, _params(), np.zeros(0))
    assert idx.size == 0 and e.betas.shape == (3, 1, 0)
    assert e.contrastBetas.shape == e.contrastBetaSte.shape == (2, 1, 0)
    assert e.contrastHdr.shape[1:] == (2, 0)
    _, hrf = hrf_double_gamma(MatStruct(includeDerivative=1), TR, TR / 2, True)
    dm = _design(hrf)
    params = _params(componentsToTest=np.ones((1, 2)), componentsCombination="Or")
    d2, _ = _analysis(ses["v"], dm, ses["data"], params, name="deriv0")
    for fix in (True, False):
        e, idx = get_estimates(d2, params, np.zeros(0), fix_contrast_ste_order=fix)
        assert e.betas.shape == (3, 2, 0)
        assert e.contrastBetas.shape == e.contrastBetaSte.shape == (2, 2, 0)
    e1, _ = get_estimates(d2, params, np.array([2 + 6 * 2 + 30 * 1]))   # (2, 3, 2): one voxel
    assert e1.contrastBetas.shape == e1.contrastBetaSte.shape == (2, 2, 1)


def test_bootstrap_intervals_half_width(ses):
    """A MATLAB-made analysis with bootstrap intervals (their full width, getGlmStatistics.m:890):
    MATLAB draws +- the width; the port +- half of it."""
    v = ses["v"]
    rng = np.random.default_rng(3)
    cis = rng.uniform(0.5, 1.5, DIMS + (3, 1))
    ccis = rng.uniform(0.5, 1.5, DIMS + (2, 1))
    _analysis(v, ses["dm"], ses["data"], _params(alphaConfidenceIntervals=0.1), name="boot",
              extra={"ehdrBootstrapCIs": cis, "contrastBootstrapCIs": ccis})
    gp = GP.glm_plot(v, 1, 1, 2, 3, 2, [_roi(v, "ball")], show=False)
    col = gp.columns[0]
    assert col.options == [GP.VOXEL_STE, GP.BOOTSTRAP_STE % "0.1", GP.NO_ERROR_BARS]
    beta_eb = col.ste_objects[2][0]
    np.testing.assert_allclose(beta_eb.err, cis[1, 2, 1, :, 0] / 2)
    hdr_eb = [o for o in col.ste_objects[2] if o in col.axes["hdr"].objects]
    assert all(np.all(np.isnan(o.err)) for o in hdr_eb)
    roi_col = gp.columns[1]
    assert roi_col.options[3] == GP.ROI_BOOTSTRAP_STE % "0.1"
    gpm = GP.glm_plot(v, 1, 1, 2, 3, 2, [], show=False, fix_bootstrap_ci=False)
    np.testing.assert_allclose(gpm.columns[0].ste_objects[2][0].err, cis[1, 2, 1, :, 0])


def test_old_analysis_without_ev_names(ses):
    v = ses["v"]
    d1, _ = _analysis(v, ses["dm"], ses["data"], _params(), name="old")
    an = view_get(v, "analysis").copy(deep=False)
    d = d1.copy(deep=False)
    d.rmfield("EVnames")
    an.d = cell_row([d])
    an.name = "old2"
    view_set(v, "newAnalysis", isanalysis(an)[1])
    gp = GP.glm_plot(v, 1, 1, 2, 3, 2, [], show=False)
    assert gp.ev_names == ["1: a", "2: b", "3: c"]
    # num2str of each row (glmPlot.m:48): int2str's fields of floor(log10(max))+3 characters
    assert gp.contrast_names == ["1 -1  0", "0  0  1"]


def test_returns_where_matlab_returns(ses, headless_ui):
    v = ses["v"]
    an = view_get(v, "analysis").copy(deep=False)
    an.type, an.name = "corAnal", "wrong"
    view_set(v, "newAnalysis", isanalysis(an)[1])
    assert GP.glm_plot(v, 1, 1, 2, 3, 2, []) is None
    assert "(glmPlot) Wrong type of analysis (corAnal)" in headless_ui.messages
    view_set(v, "deleteAnalysis", view_get(v, "curAnalysis"))
    an = view_get(v, "analysis").copy(deep=False)
    an.d, an.name = cell_row([None]), "noD"
    view_set(v, "newAnalysis", isanalysis(an)[1])
    assert GP.glm_plot(v, 1, 1, 2, 3, 2, []) is None
    assert "(glmPlot) No GLM analysis for scanNum 1" in headless_ui.messages


def test_interrogator_registered_and_shown(ses, headless_ui):
    from mrpytools.plot.interrogators import find_interrogator, run_interrogator
    v = ses["v"]
    assert find_interrogator("glmPlot") is GP.glm_plot
    view_set(v, "showROIs", "all")
    out = run_interrogator(v, "glmPlot", [2, 2, 2], None)
    assert out is None
    spec = headless_ui.figures[-1].spec
    assert spec.name == "glmPlot: GLM" and spec.panel("betas:0") is not None


# ==============================================================================================
# the ROI standard errors: derivation checked by simulation
# ==============================================================================================
@pytest.mark.parametrize("rho", [0.0, 0.3])
def test_roi_standard_errors_simulated(rho):
    """For n voxels of equal true betas whose noise has correlation rho between every pair, the
    ROI mean's variance is sigma^2 c (1 + (n-1) rho)/n (c = (X'X)^-1_kk). The popup's choices,
    relative to it: (1) mean(se) -- sqrt(n/(1+(n-1)rho)), exact under perfect correlation, an
    upper bound always; (2) std(b)/sqrt(n) -- sqrt((1-rho)/(1+(n-1)rho)); (3) sqrt(mean(se^2)/n)
    -- 1/sqrt(1+(n-1)rho), exact without correlation (MATLAB's, without the 1/n: sqrt(n) times
    that). Checked on 400 replications of 30 voxels (the empirical SD within ~4%)."""
    from mrpytools.analysis.glmv2 import get_estimates
    rng = np.random.default_rng(11 if rho else 12)
    _, hrf = hrf_double_gamma(None, TR, TR / 2, True)
    dm = _design(hrf)
    x = np.asarray(dm.scm)
    n_vox, reps = 30, 400
    true = np.array([1.0, -0.5, 2.0])
    common = rng.standard_normal((1, reps, NFR))
    own = rng.standard_normal((n_vox, reps, NFR))
    noise = math.sqrt(rho) * common + math.sqrt(1 - rho) * own
    y = (x @ true)[None, None, :] + noise
    data = 1000 * (1 + y / 100)
    d = dm.copy(deep=False)
    d.data = data[:, :, None, :]
    d.dim = np.array([[n_vox, reps, 1, NFR]], dtype=float)
    d.volumes = np.arange(1, NFR + 1, dtype=float).reshape(1, -1)
    d.emptyEVcomponents = None
    dd, _ = get_glm_statistics(d, MatStruct(), 0, "double", 1)
    dd.dim = d.dim
    means, ste = [], {1: [], 2: [], 3: [], "matlab": []}
    for r in range(reps):
        lin = np.arange(1, n_vox + 1) + n_vox * r
        f, idx = get_estimates(dd, MatStruct(componentsCombination="Add",
                                             componentsToTest=np.ones((1, 1))), lin)
        e = GP.roi_estimates(f, n_vox)
        em = GP.roi_estimates(f, n_vox, fix_roi_ste=False)
        means.append(e.betas[:, 0])
        for k in (1, 2, 3):
            ste[k].append(e.betaSte[:, 0, k - 1])
        ste["matlab"].append(em.betaSte[:, 0, 2])
    sd = np.std(np.array(means), axis=0, ddof=1)
    infl = 1 + (n_vox - 1) * rho
    want = {1: math.sqrt(n_vox / infl), 2: math.sqrt((1 - rho) / infl), 3: 1 / math.sqrt(infl),
            "matlab": math.sqrt(n_vox / infl)}
    for k, ratio in want.items():
        got = np.sqrt(np.mean(np.array(ste[k]) ** 2, axis=0)) / sd
        np.testing.assert_allclose(got, ratio, rtol=0.15, err_msg=f"choice {k}, rho {rho}")


# ==============================================================================================
# the 7T session (read only: the analysis is installed without saving)
# ==============================================================================================
@pytest.fixture
def er_glm(er_session_dir):
    """A canonical GLM_v2 analysis of the 7T session's Concatenation on glmv2_check's box (the
    driver, ``save=False``: nothing is written), and glmv2_check's two ROIs."""
    from mrpytools.analysis.glmv2 import analysis as GA
    from mrpytools.core.mlr import close_session, open_session
    from mrpytools.core.view import new_view
    open_session(er_session_dir)
    try:
        mlr.disp = lambda m: None
        mlr.warn = lambda m: None
        v = new_view()
        view_set(v, "curGroup", view_get(v, "groupNum", "Concatenation"))
        view_set(v, "curScan", 1)
        gx, gy, gz = np.meshgrid(np.arange(80, 85), np.arange(32, 37), np.arange(20, 25),
                                 indexing="ij")
        ball = np.vstack([gx.ravel(), gy.ravel(), gz.ravel()])
        near = ball[:, ((ball - np.array([[82], [34], [22]])) ** 2).sum(axis=0) <= 2]
        view_set(v, "newROI", _scan_roi(v, [tuple(c) for c in near.T], "glmv2RoiA"))
        preset = MatStruct(groupName="Concatenation", analysisVolume="Subset box",
                           hrfModel="hrfDoubleGamma",
                           scanParams=cell_row([MatStruct(subsetBox="[61 90;1 40;22 24]",
                                                          varname="location_x_orientation")]),
                           contrasts=np.array([[1.0, -1, 0, 0], [0, 0, 1, -1]]))
        params = GA.glm_analysis(v, preset, just_get_params=True, default_params=True)
        GA.glm_analysis(v, params, save=False)
        yield v
    finally:
        close_session()


def test_7t_session_voxel_roi_and_time_series(er_glm):
    """glmPlot on real data: a voxel and an ROI that reaches outside the analysed box (z 21),
    the time series of both with the concatenation's ten runs (nine run transitions) and its
    four stimulus types; the fixed ROI series is the mean of the voxels' own percent series over
    those with an estimate, so actual - model is their mean residual."""
    v = er_glm
    roi = _roi(v, "glmv2RoiA")
    gp = GP.glm_plot(v, 1, 1, 82, 34, 22, [roi], show=False)
    assert gp.columns[0].title[0] == "Voxel (82,34,22)"
    col = gp.columns[1]
    assert col.n_total == 19 and 0 < col.n_voxels < 19      # z = 21 is outside the box
    assert len(gp.ev_names) == 4 and gp.contrast_names[0].endswith("orientation=135")
    spec = gp.spec()
    assert spec.panel("hdr:1") is not None and spec.panel("legend:hdr") is not None
    tp = gp.plot_time_series(0, show=False)
    assert tp.actual.size == 1680 and tp.has_model
    assert len(tp.stims.transitions) == 9 and len(tp.drawn) == 4
    assert abs(tp.actual.mean()) < 1e-9                       # the analysed frames' percent
    tr = gp.plot_time_series(1, show=False)
    assert tr.n_voxels == col.n_voxels                      # those with an estimate
    d = view_get(v, "d")
    x = np.asarray(d.scm, dtype=float)
    resid = tr.actual0 - tr.model0
    # the residual is orthogonal to the design (least squares of the mean series)
    assert np.abs(x.T @ resid).max() < 1e-6 * np.abs(x.T @ tr.actual0).max() + 1e-8


def test_eventrelated_analysis_lags_as_components(ses):
    """An erAnal (eventRelated's deconvolution: no componentsCombination in its params, its lags
    as d.ehdr's components, ehdrste instead of s2): MATLAB's getEstimates reshapes nhdr x hdrlen
    estimates into nhdr values and errors; the port takes the lags as components -- the
    responses are the estimates at tr/2 + tr*(0:hdrlen-1), their error bars ehdrste."""
    v = ses["v"]
    _, hrf = hrf_deconvolution(MatStruct(hdrlenS=9.0), TR, TR / 2, True)
    dm = _design(hrf)
    x = np.asarray(dm.scm)
    n_lag = np.asarray(hrf).shape[1]
    ts = ses["data"].reshape(-1, NFR).T                     # voxels in C order
    b, s2, cov, _, _ = _ols(ts, x)
    # d.ehdr(x,y,z,EV,lag) = the column EV*nLag + lag of the voxel's estimates (EV-major)
    ehdr = b.T.reshape(DIMS + (3, n_lag))
    ehdrste = np.sqrt(np.outer(np.diag(cov), s2)).T.reshape(DIMS + (3, n_lag))
    # (scm's columns are EV-major: EV k's lags are columns k*n_lag .. k*n_lag + n_lag - 1)
    d = MatStruct(ehdr=ehdr, ehdrste=ehdrste, scm=x, stimvol=dm.stimvol, stimNames=dm.stimNames,
                  nhdr=3.0, hdrlen=float(n_lag), tr=TR, dim=np.array([[*DIMS, NFR]], float))
    r2 = np.full(DIMS, 0.5)
    ov = isoverlay(MatStruct(name="r2", groupName="Raw", function="eventRelated",
                             params=MatStruct(), range=np.array([[0.0, 1.0]]),
                             clip=np.array([[0.0, 1.0]]), data=cell_row([r2])))[1]
    an = isanalysis(MatStruct(name="erAnal", type="erAnal", groupName="Raw",
                              function="eventRelated", reconcileFunction="defaultReconcileParams",
                              mergeFunction="defaultMergeParams", guiFunction="eventRelatedGUI",
                              params=MatStruct(saveName="erAnal", applyFiltering=1.0,
                                               hdrlen=float(n_lag)),
                              overlays=MatStructArray([ov]), curOverlay=1.0,
                              d=cell_row([d])))[1]
    view_set(v, "newAnalysis", an)
    gp = GP.glm_plot(v, 1, 1, 2, 3, 2, [], show=False)
    assert not gp.plot_beta_weights and gp.ev_names == ["1: a", "2: b", "3: c"]
    a = gp.columns[0].axes["hdr"]
    lines = [o for o in a.objects if o.kind == "line" and not o.reference]
    bv, s2v, covv, _, _ = _ols(ses["data"][1, 2, 1][:, None], x)
    bv, s2v = bv[:, 0], float(s2v[0])
    for k in range(3):
        np.testing.assert_allclose(lines[k].y, bv[k * n_lag:(k + 1) * n_lag], rtol=1e-9)
        np.testing.assert_allclose(lines[k].x, _time(n_lag), rtol=1e-14)
    ebs = [o for o in a.objects if o.kind == "errorbar"]
    for k in range(3):
        np.testing.assert_allclose(ebs[k].err, np.sqrt(np.diag(covv) * s2v)[k * n_lag:
                                                                           (k + 1) * n_lag],
                                   rtol=1e-9)
    tp = gp.plot_time_series(0, show=False)
    np.testing.assert_allclose(tp.model, x @ bv, rtol=1e-9, atol=1e-9)
    with pytest.raises(ValueError):                             # MATLAB's reshape error
        GP.glm_plot(v, 1, 1, 2, 3, 2, [], show=False, matlab=True)
