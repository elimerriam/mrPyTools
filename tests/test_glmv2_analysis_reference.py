"""GLM_v2's driver -- analysis/glmv2/analysis.py glm_analysis, the port of glmAnalysis -- against
MATLAB's: validation/reference_glmv2.mat, written by validation/glmv2_check.m running glmAnalysis
end to end on the 7T event-related session (suite 'glmv2' of tests/_reference.py; every test here
skips while the file is missing).

For each recorded run (``ref.runs``) the driver runs headless on the same session (read only:
``save=False``, nothing is written) with the run's params (``ref.runs(k).params``, what MATLAB's
glmAnalysis was given) -- for the ROI runs with the run's ROIs installed as MATLAB had them
(``ref.rois``) -- and the analysis it installs is compared with MATLAB's
(``ref.runs(k).analysis``, cropped to the run's box by the script): the analysis' fields and
params, its clipAcrossOverlays (isanalysis'); d's fields (MATLAB's ``dicom`` aside: load_scan
does not set it) -- the design, HRFs, stimulus volumes and durations, the estimates and
residual variance in the box and their class, rdf, mdf, the tests' definitions --; every overlay
in MATLAB's order with its name, data in the box, range and clip (and their classes), colormap,
colormapType, alpha overlay and exponent, interrogator, its per-scan params and the other
fields; glmAnalysis' second output; MATLAB's saveAnalysis call (the stand-in's record: one, with
the analysis' name); and getEstimates on the driver's own d against MATLAB's
(``ref.runs(k).estimates``).

MATLAB's runs each fit in one block (its maxBlocksize is at least 250e6) and the ROI runs in one
batch of loads: test_blocks_and_batches_match_matlab runs a box case and an ROI case again with a
maxBlocksize that makes three of them, against the same record.

``matlab=True`` reproduces MATLAB's statistics (test_driver_matches_matlab). The port's default
statistics (``matlab=False``: the effective degrees of freedom of the concatenation, the 'Or'
T-equivalent, the adjusted 'Multiple-stage Step-up' p, events kept in their own run) must agree
with MATLAB where they do not touch the numbers: the estimates, r2 and the contrast estimates --
for every run whose design the run-spill fix leaves unchanged, with the design's detrend
switched off for that comparison (test_default_statistics_agree...); the port's default design,
detrended like the data (docs/differences.md "The model detrended like the data"), differs from
MATLAB's wherever highpassDesign applies the filtering of this detrended concatenation, and so
do the estimates (asserted there).

Tolerances by the class MATLAB stored (``ref.prefs.defaultPrecision``), as in
tests/test_glmv2_reference.py (whose helpers this module uses): double ~1e-9 relative (p values
also a few 1e-16 absolutely, adjusted p 1e-12; T and F 1e-8), single 1e-5 relative plus 1e-5 of
the array's largest value (p maps 2e-3 relative); Z and -log10(P) compared through the p they
stand for; an overlay's range and clip with its values' tolerance (the p maps' constants 1e-12).
"""

import numpy as np
import pytest

from _reference import reference
from test_glmv2_params_reference import compare
from test_glmv2_reference import (RUNS, _as_p, _atol, _box, _cell1, _close, _items, _num,
                                  _or_mode, _p_tols, _precision, _rtol, _run, _scalar, _text,
                                  _usable)
from mrpytools.analysis.glmv2 import analysis as GA
from mrpytools.analysis.glmv2 import convert_old_glm_params, get_estimates
from mrpytools.core.mlr import close_session, mlr, open_session
from mrpytools.core.prefs import set_pref
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.io.matfile import MatStruct, as_list, is_empty

pytestmark = pytest.mark.matlab_reference("glmv2")

#: d's fields MATLAB keeps that the port does not make: loadScan's dicom (load_scan does not set
#: it); the port's noiseModel is made only with its default statistics (not here)
D_ONLY_IN_MATLAB = {"dicom"}
#: d's fields compared by value (the others by presence)
D_NUMBERS = ("scm", "hrf", "actualhrf", "EVmatrix", "runTransitions", "nhdr", "hdrlen",
             "nHrfComponents", "rdf", "mdf", "designSupersampling", "estimationSupersampling",
             "acquisitionDelay", "tr", "volumes", "dim", "contrasts", "emptyEVcomponents")
OVERLAY_FIELDS = ("colormapType", "interrogator", "groupName", "function", "reconcileFunction",
                  "mergeFunction")


@pytest.fixture(scope="module")
def ref():
    return reference("glmv2")


@pytest.fixture
def session(ref, er_session_dir):
    """The 7T session, read only, with MATLAB's preferences of the run in memory: the
    defaultPrecision the analysis computed and stored in, the maxBlocksize in force."""
    prefs = ref.get("prefs") if isinstance(ref.get("prefs"), MatStruct) else MatStruct()
    for name, key in (("defaultPrecision", "defaultPrecision"),
                      ("maxBlocksize", "maxBlocksizeUsed")):
        if key in prefs and not is_empty(prefs[key]):
            set_pref(name, prefs[key])
    open_session(er_session_dir)
    mlr.disp = lambda m: None
    mlr.warn = lambda m: None
    yield new_view()
    close_session()


def _install_rois(v, ref, r):
    """The ROI runs' ROIs, as glmv2_check.m made them in memory (viewSet newROI); 'Visible
    ROI(s)': showROIs 'selected' with the run's ROI list current."""
    volume = _text(r.params.get("analysisVolume"))
    if volume not in ("Loaded ROI(s)", "Visible ROI(s)"):
        return
    for roi in _items(ref.rois):
        view_set(v, "newROI", roi.roi)
    if volume == "Visible ROI(s)":
        view_set(v, "showROIs", "selected")
        roi_list = [int(x) for x in np.ravel(_num(r.roiList))] if not is_empty(r.get("roiList")) \
            else [1]
        view_set(v, "currentROI", roi_list if len(roi_list) > 1 else roi_list[0])


def _run_driver(v, ref, r, matlab):
    _install_rois(v, ref, r)
    params = r.params.copy(deep=False)
    out = GA.glm_analysis(v, params, save=False, matlab=matlab)
    assert out is not None, f"run {_text(r.name)}: the driver gave up"
    return out, view_get(v, "analysis")


def _crop(x, box):
    """A scan-sized array's values in the box (the script's crop), trailing dimensions kept."""
    b = box - 1
    return np.asarray(x)[b[0, 0]:b[0, 1] + 1, b[1, 0]:b[1, 1] + 1, b[2, 0]:b[2, 1] + 1]


def _is_p_overlay(name):
    return name.startswith(("P [", "Z [", "-log10(", "FDR-adjusted ", "FWE-adjusted "))


def _p_kind(name):
    if name.startswith("-log10("):
        return "-log10(P) value"
    if " Z [" in f" {name}" or name.startswith(("Z [", "FDR-adjusted Z", "FWE-adjusted Z")):
        return "Z value"
    return "P value"


def _overlay_tols(name, want):
    """(rtol, atol) of a statistic or estimate overlay's values -- also of its range and clip,
    which are made from them (the T and F overlays' +-max and [min max], the estimates'
    percentile and extremes)."""
    if name.startswith(("T (", "F (")):
        return max(_rtol(want), 1e-8), _atol(want, 1e-10)
    return _rtol(want), _atol(want, 1e-12)


def _overlay_values(got, want, name, what):
    """An overlay's data in the box: p overlays through the p they stand for, statistics and
    estimates with the tolerance of their class."""
    if _is_p_overlay(name):
        kind = _p_kind(name)
        adjusted = name.startswith(("FDR-", "FWE-")) or "-adjusted" in name
        rtol, atol = _p_tols(want, 1e-12 if adjusted else 3e-16)
        _close(_as_p(got, kind), _as_p(want, kind), what, rtol=rtol, atol=atol)
    else:
        rtol, atol = _overlay_tols(name, want)
        _close(got, want, what, rtol=rtol, atol=atol)


def _numbers(got, want, what, rtol=1e-12, atol=1e-14):
    if is_empty(want):
        assert got is None or np.size(got) == 0, f"{what}: MATLAB's is empty"
        return
    _close(_num(got).reshape(_num(want).shape) if np.size(got) == np.size(want) else got,
           want, what, rtol=rtol, atol=atol)


# ------------------------------------------------------------------------------- MATLAB mode
def _matches_matlab(ref, v, name, what):
    """Run ``name`` with MATLAB's statistics and compare everything the reference records about
    it with what the driver installs (module docstring)."""
    r = _run(ref, name)
    _usable(r)
    out, a = _run_driver(v, ref, r, matlab=True)
    theirs = r.analysis
    box = _box(r)
    for f in ("name", "type", "groupName", "function", "reconcileFunction", "mergeFunction",
              "guiFunction"):
        assert a[f] == _text(theirs[f]), f"{what}: analysis.{f} {a[f]!r}, MATLAB {theirs[f]!r}"
    if "curOverlay" in theirs and not is_empty(theirs.curOverlay):
        assert _scalar(a.curOverlay) == _scalar(theirs.curOverlay), f"{what}: curOverlay"
    # isanalysis' clipAcrossOverlays: 0 for glmAnal and glmAnalStats, 1 for the others -- a
    # deconvAnal too (the quirk docs/differences.md keeps)
    if "clipAcrossOverlays" in theirs and not is_empty(theirs.clipAcrossOverlays):
        assert _scalar(a.clipAcrossOverlays) == _scalar(theirs.clipAcrossOverlays), \
            f"{what}: clipAcrossOverlays {a.clipAcrossOverlays}, MATLAB {theirs.clipAcrossOverlays}"
    if a.type == "deconvAnal":
        assert _scalar(a.clipAcrossOverlays) == 1.0, f"{what}: a deconvAnal's clipAcrossOverlays"
    # saveAnalysis: MATLAB's stand-in recorded one call, with the analysis' name -- the call the
    # port's install makes (checked on a session in tmp by test_glmv2_analysis.py; nothing is
    # saved here)
    calls = r.get("saveCalls")
    calls = [calls] if isinstance(calls, str) else [_text(x) for x in _items(calls)]
    assert calls == [a.name], f"{what}: saveAnalysis calls {calls}, the analysis {a.name!r}"
    # the params stored, and glmAnalysis' second output (the port's record aside)
    assert a.params.mrpytoolsStatistics == "matlab" and out.mrpytoolsStatistics == "matlab"
    for label, mine, matlab in (("analysis.params", a.params, theirs.params),
                                ("paramsReturned", out, r.get("paramsReturned"))):
        if matlab is None or is_empty(matlab):
            continue
        mine = mine.copy(deep=False)
        mine.rmfield(GA.STATISTICS_FIELD)
        if GA.STATISTICS_VERSION_FIELD in mine:          # (the record's version, 2026-12-06)
            mine.rmfield(GA.STATISTICS_VERSION_FIELD)
        problems = []
        compare(mine, matlab, label, problems)
        assert not problems, f"{what}: " + "; ".join(problems[:8])

    # d{1}
    d, dm = a.d[0, 0], _cell1(theirs.d)
    missing = sorted(set(dm.keys()) - D_ONLY_IN_MATLAB - set(d.keys()))
    extra = sorted(set(d.keys()) - set(dm.keys()))
    assert not missing and not extra, f"{what}: d's fields missing {missing}, extra {extra}"
    for f in D_NUMBERS:
        if f in dm:
            _numbers(d.get(f), dm[f], f"{what}: d.{f}")
    for f in ("stimvol", "stimDurations"):
        got, want = _items(d.get(f)), _items(dm.get(f))
        assert len(got) == len(want), f"{what}: d.{f} has {len(got)} cells, MATLAB {len(want)}"
        for k, (x, y) in enumerate(zip(got, want)):
            assert np.array_equal(np.ravel(_num(x)), np.ravel(_num(y))), f"{what}: d.{f}{{{k}}}"
    for f in ("stimNames", "EVnames", "fTestNames"):
        if f in dm:
            assert [_text(x) for x in _items(d.get(f))] == [_text(x) for x in _items(dm[f])], \
                f"{what}: d.{f}"
    if "restrictions" in dm:
        got, want = _items(d.restrictions), _items(dm.restrictions)
        assert len(got) == len(want), f"{what}: d.restrictions"
        for x, y in zip(got, want):
            _numbers(x, y, f"{what}: d.restrictions", rtol=0, atol=0)
    roi_mask = None
    if "roiBoxMask" in r and not is_empty(r.roiBoxMask):
        roi_mask = np.asarray(r.roiBoxMask, dtype=bool)
    ehdr = _crop(d.ehdr, box)
    _close(ehdr, dm.ehdr, f"{what}: d.ehdr", rtol=_rtol(dm.ehdr), atol=_atol(dm.ehdr, 1e-12))
    _close(_crop(d.s2, box), dm.s2, f"{what}: d.s2", rtol=_rtol(dm.s2), atol=_atol(dm.s2, 0.0))
    assert np.asarray(d.ehdr).dtype == np.asarray(dm.ehdr).dtype, f"{what}: d.ehdr's class"
    assert np.asarray(d.s2).dtype == np.asarray(dm.s2).dtype, f"{what}: d.s2's class"
    if roi_mask is not None:
        assert np.isnan(_crop(d.s2, box)[~roi_mask.reshape(_crop(d.s2, box).shape)]).all()

    # the overlays, in MATLAB's order
    mine, matlab = as_list(a.overlays), _items(theirs.overlays)
    assert [o.name for o in mine] == [_text(o.name) for o in matlab], f"{what}: overlay names"
    for o, om in zip(mine, matlab):
        ow = f"{what}: overlay '{o.name}'"
        want = _cell1(om.data)
        _overlay_values(_crop(o.data[0, 0], box), want, o.name, ow)
        assert np.asarray(o.data[0, 0]).dtype == np.asarray(want).dtype, f"{ow}: class"
        # range and clip: the tolerance of the values they are made from (constants for p maps)
        rtol, atol = (max(_rtol(want), 1e-12), 1e-15) if _is_p_overlay(o.name) else \
            _overlay_tols(o.name, want)
        for f in ("range", "clip"):
            _numbers(o[f], om[f], f"{ow}: {f}", rtol=rtol, atol=atol)
            assert np.asarray(o[f]).dtype == np.asarray(om[f]).dtype, \
                f"{ow}: {f}'s class {np.asarray(o[f]).dtype}, MATLAB {np.asarray(om[f]).dtype}"
        _numbers(o.colormap, om.colormap, f"{ow}: colormap", rtol=1e-15, atol=1e-15)
        for f in OVERLAY_FIELDS:
            assert o[f] == _text(om[f]), f"{ow}: {f} {o[f]!r}, MATLAB {om[f]!r}"
        assert _text(o.alphaOverlay) == _text(om.alphaOverlay), f"{ow}: alphaOverlay"
        assert _scalar(o.alphaOverlayExponent) == _scalar(om.alphaOverlayExponent), \
            f"{ow}: alphaOverlayExponent"
        assert _scalar(o.alpha) == _scalar(om.alpha), f"{ow}: alpha"
        # the overlay's params: the scan's params (scanParams{iScan}), as installed
        if "params" in om:
            problems = []
            compare(o.params[0, 0], _cell1(om.params), f"{ow}: params{{1}}", problems)
            assert not problems, "; ".join(problems[:8])

    # getEstimates on the driver's d, as glmPlot calls it, against MATLAB's on its own
    if not _text(r.get("estimatesError")) and "estimates" in r and not is_empty(r.estimates):
        params = convert_old_glm_params(a.params)
        voxels = np.atleast_2d(_num(r.estimatesVoxels)).astype(int)
        scramble = _or_mode(params) and "contrasts" in params and not is_empty(params.contrasts) \
            and np.atleast_2d(_num(params.contrasts)).shape[0] > 1
        est, idx = get_estimates(d, params, voxels, warn=lambda m: None,
                                 fix_contrast_ste_order=not scramble)
        assert np.array_equal(np.ravel(np.asarray(idx)).astype(int),
                              np.ravel(_num(r.estimatesIndices)).astype(int)), \
            f"{what}: estimatesIndices"
        for k in ("betas", "betaSte", "hdr", "hdrSte", "contrastBetas", "contrastBetaSte",
                  "contrastHdr", "contrastHdrSte", "time"):
            w, g = r.estimates.get(k), est.get(k)
            if is_empty(w):
                assert g is None or np.size(g) == 0, f"{what}: estimates.{k} should be empty"
                continue
            _close(np.asarray(g, dtype=float).reshape(np.shape(w)) if np.size(g) == np.size(w)
                   else g, w, f"{what}: estimates.{k}", rtol=_rtol(w), atol=_atol(w, 1e-12))


@pytest.mark.parametrize("name", RUNS)
def test_driver_matches_matlab(ref, session, name):
    _matches_matlab(ref, session, name, f"run {name}")


#: the runs made again in three blocks (a box case) and three batches of loads (an ROI case)
BLOCK_RUNS = ("doubleGamma", "roiVisible")


def _three_block_size(ref, r):
    """A maxBlocksize that makes the run's box three blocks of one slice each and, for an ROI
    run, its loads three batches (MATLAB's runs, at maxBlocksize 250e6 or more, are one block
    and one batch): room for one slice of the box -- 1.5 slices of a box, half a voxel more than
    a slice of an ROI box, whose loads then go one to a batch when two of them hold more voxels
    than that (as counted by glmAnalysis.m:220-236, from the batch's first slice)."""
    box = _box(r)
    area = int((box[0, 1] - box[0, 0] + 1) * (box[1, 1] - box[1, 0] + 1))
    voxels = area + 0.5 if "roiBoxMask" in r and not is_empty(r.roiBoxMask) else 1.5 * area
    nbytes = 4 if _precision(ref) == "single" else 8
    return voxels * nbytes * int(_scalar(ref.session.nFrames))


@pytest.mark.parametrize("name", BLOCK_RUNS)
def test_blocks_and_batches_match_matlab(ref, session, name, monkeypatch):
    """The block loop and the ROI batches against MATLAB: a box case and an ROI case run again
    with a maxBlocksize (the preference getNumSlicesAtATime and glmAnalysis' batching read) that
    makes three blocks of one slice -- for the ROI case three batches of one load -- must install
    the analysis MATLAB made in one (the voxels' computations are independent); the memory
    question this raises is answered Yes (headless)."""
    from mrpytools.core.prefs import get_pref
    r = _run(ref, name)
    _usable(r)
    jobs = []
    real_compute = GA.compute_glm_analysis
    monkeypatch.setattr(GA, "compute_glm_analysis",
                        lambda job, *a, **k: jobs.append(job) or real_compute(job, *a, **k))
    old = get_pref("maxBlocksize")
    set_pref("maxBlocksize", _three_block_size(ref, r))
    try:
        _matches_matlab(ref, session, name, f"run {name} in three blocks")
    finally:
        set_pref("maxBlocksize", old)
    s = jobs[-1].scans[0]
    assert len(s.loads) == 3 and all(f == last for f, last in s.loads), \
        f"run {name}: loads {s.loads}, not three of one slice"
    assert len(s.batches) == 3, f"run {name}: batches {s.batches}, not three"


# ------------------------------------------------------------------- the port's statistics
@pytest.mark.parametrize("name", RUNS)
def test_default_statistics_agree_with_matlab_where_they_must(ref, session, name, monkeypatch):
    """The port's default statistics change the degrees of freedom, the variances, the tests'
    values and the 'Or' T -- not the estimates: r2, d.ehdr and the contrast estimates are
    MATLAB's whenever the design is (the run-spill fix changes it only when an event of
    several samples reaches the next run; the design's detrend is switched off for this). The
    record says 'corrected'; on this concatenation the noise model is there and rdf is the
    effective one. With the detrend -- the real default -- the design and the estimates differ
    from MATLAB's exactly where it applies (highpassDesign on a detrended concatenation)."""
    from mrpytools.analysis.eventrelated import concat_detrended
    r = _run(ref, name)
    _usable(r)
    v = session
    theirs = r.analysis
    box = _box(r)
    what = f"run {name} (default statistics)"
    out, a = _run_driver(v, ref, r, matlab=False)                # the real default
    d, dm = a.d[0, 0], _cell1(theirs.d)
    sp = _cell1(a.params.scanParams)
    hp = isinstance(sp, MatStruct) and "highpassDesign" in sp and \
        not is_empty(sp.highpassDesign) and bool(_scalar(sp.highpassDesign))
    detrends = hp and concat_detrended(d.get("concatInfo"))
    if detrends:
        assert np.shape(d.scm) == np.shape(dm.scm), f"{what}: design's shape"
        assert np.abs(np.asarray(d.scm, dtype=float) - _num(dm.scm)).max() > 1e-6, \
            f"{what}: the default design is MATLAB's"
        got, want = _crop(d.ehdr, box).astype(float), _num(dm.ehdr)
        if got.shape != want.shape and got.size == want.size:
            got = got.reshape(want.shape)            # (MATLAB drops trailing singleton axes)
        err = np.nanmax(np.abs(got - want))
        assert err > 10 * _atol(dm.ehdr, 1e-12), f"{what}: the estimates are MATLAB's"
    real = GA.statistics_switches
    monkeypatch.setattr(GA, "statistics_switches",
                        lambda matlab=False: dict(real(matlab), fix_detrend=False))
    out, a = _run_driver(v, ref, r, matlab=False)
    assert out.mrpytoolsStatistics == "corrected" and not GA.is_matlab_statistics(a.params)
    d, dm = a.d[0, 0], _cell1(theirs.d)
    assert "noiseModel" in d and _scalar(d.noiseModel.rdfMatlab) == _scalar(dm.rdf), what
    assert _scalar(d.rdf) != _scalar(dm.rdf), f"{what}: rdf is MATLAB's"
    if np.shape(d.scm) != np.shape(dm.scm) or not np.allclose(np.asarray(d.scm, dtype=float),
                                                              np.asarray(dm.scm, dtype=float),
                                                              rtol=1e-12, atol=1e-14):
        pytest.skip(f"{what}: the run-spill fix changes the design (checked in "
                    "test_glmv2_design.py)")
    _close(_crop(d.ehdr, box), dm.ehdr, f"{what}: d.ehdr", rtol=_rtol(dm.ehdr),
           atol=_atol(dm.ehdr, 1e-12))
    matlab = {_text(o.name): o for o in _items(theirs.overlays)}
    compared = 0
    for o in as_list(a.overlays):
        if o.name in matlab and not _is_p_overlay(o.name) and not o.name.startswith(("T (", "F (")):
            _overlay_values(_crop(o.data[0, 0], box), _cell1(matlab[o.name].data), o.name,
                            f"{what}: overlay '{o.name}'")
            compared += 1
    assert compared >= 1, f"{what}: no estimate overlay compared"
