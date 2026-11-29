"""GLM_v2's driver -- analysis/glmv2/analysis.py glm_analysis, the port of glmAnalysis -- against
MATLAB's: validation/reference_glmv2.mat, written by validation/glmv2_check.m running glmAnalysis
end to end on the 7T event-related session (suite 'glmv2' of tests/_reference.py; every test here
skips while the file is missing).

For each recorded run (``ref.runs``) the driver runs headless on the same session (read only:
``save=False``, nothing is written) with the run's params (``ref.runs(k).params``, what MATLAB's
glmAnalysis was given) -- for the ROI runs with the run's ROIs installed as MATLAB had them
(``ref.rois``) -- and the analysis it installs is compared with MATLAB's
(``ref.runs(k).analysis``, cropped to the run's box by the script): the analysis' fields and
params; d's fields (MATLAB's ``dicom`` aside: viewGet 'dicom' is not ported) -- the design,
HRFs, stimulus volumes and durations, the estimates and residual variance in the box, rdf, mdf,
the tests' definitions --; every overlay in MATLAB's order with its name, data in the box, range,
clip, colormap, colormapType, alpha overlay and exponent, interrogator and the other fields;
glmAnalysis' second output; and getEstimates on the driver's own d against MATLAB's
(``ref.runs(k).estimates``).

``matlab=True`` reproduces MATLAB's statistics (test_driver_matches_matlab). The port's default
statistics (``matlab=False``: the effective degrees of freedom of the concatenation, the 'Or'
T-equivalent, the adjusted 'Multiple-stage Step-up' p, events kept in their own run) must agree
with MATLAB where they do not touch the numbers: the estimates, r2 and the contrast estimates --
for every run whose design the run-spill fix leaves unchanged (test_default_statistics_agree...).

Tolerances by the class MATLAB stored (``ref.prefs.defaultPrecision``), as in
tests/test_glmv2_reference.py (whose helpers this module uses): double ~1e-9 relative (p values
also a few 1e-16 absolutely, adjusted p 1e-12), single 1e-5 relative plus 1e-5 of the array's
largest value (p maps 2e-3 relative); Z and -log10(P) compared through the p they stand for.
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

#: d's fields MATLAB keeps that the port does not make: loadScan's dicom (viewGet 'dicom' is not
#: ported); the port's noiseModel is made only with its default statistics (not here)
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


def _overlay_values(got, want, name, what):
    """An overlay's data in the box: p overlays through the p they stand for, statistics and
    estimates with the tolerance of their class."""
    if _is_p_overlay(name):
        kind = _p_kind(name)
        adjusted = name.startswith(("FDR-", "FWE-")) or "-adjusted" in name
        rtol, atol = _p_tols(want, 1e-12 if adjusted else 3e-16)
        _close(_as_p(got, kind), _as_p(want, kind), what, rtol=rtol, atol=atol)
    elif name.startswith(("T (", "F (")):
        _close(got, want, what, rtol=max(_rtol(want), 1e-8), atol=_atol(want, 1e-10))
    else:
        _close(got, want, what, rtol=_rtol(want), atol=_atol(want, 1e-12))


def _numbers(got, want, what, rtol=1e-12, atol=1e-14):
    if is_empty(want):
        assert got is None or np.size(got) == 0, f"{what}: MATLAB's is empty"
        return
    _close(_num(got).reshape(_num(want).shape) if np.size(got) == np.size(want) else got,
           want, what, rtol=rtol, atol=atol)


# ------------------------------------------------------------------------------- MATLAB mode
@pytest.mark.parametrize("name", RUNS)
def test_driver_matches_matlab(ref, session, name):
    r = _run(ref, name)
    _usable(r)
    v = session
    out, a = _run_driver(v, ref, r, matlab=True)
    theirs = r.analysis
    box = _box(r)
    what = f"run {name}"
    for f in ("name", "type", "groupName", "function", "reconcileFunction", "mergeFunction",
              "guiFunction"):
        assert a[f] == _text(theirs[f]), f"{what}: analysis.{f} {a[f]!r}, MATLAB {theirs[f]!r}"
    if "curOverlay" in theirs and not is_empty(theirs.curOverlay):
        assert _scalar(a.curOverlay) == _scalar(theirs.curOverlay), f"{what}: curOverlay"
    # the params stored, and glmAnalysis' second output (the port's record aside)
    assert a.params.mrpytoolsStatistics == "matlab" and out.mrpytoolsStatistics == "matlab"
    for label, mine, matlab in (("analysis.params", a.params, theirs.params),
                                ("paramsReturned", out, r.get("paramsReturned"))):
        if matlab is None or is_empty(matlab):
            continue
        mine = mine.copy(deep=False)
        mine.rmfield(GA.STATISTICS_FIELD)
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
        for f in ("range", "clip"):
            _numbers(o[f], om[f], f"{ow}: {f}", rtol=max(_rtol(want), 1e-12), atol=1e-15)
        _numbers(o.colormap, om.colormap, f"{ow}: colormap", rtol=1e-15, atol=1e-15)
        for f in OVERLAY_FIELDS:
            assert o[f] == _text(om[f]), f"{ow}: {f} {o[f]!r}, MATLAB {om[f]!r}"
        assert _text(o.alphaOverlay) == _text(om.alphaOverlay), f"{ow}: alphaOverlay"
        assert _scalar(o.alphaOverlayExponent) == _scalar(om.alphaOverlayExponent), \
            f"{ow}: alphaOverlayExponent"
        assert _scalar(o.alpha) == _scalar(om.alpha), f"{ow}: alpha"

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


# ------------------------------------------------------------------- the port's statistics
@pytest.mark.parametrize("name", RUNS)
def test_default_statistics_agree_with_matlab_where_they_must(ref, session, name):
    """The port's default statistics change the degrees of freedom, the variances, the tests'
    values and the 'Or' T -- not the estimates: r2, d.ehdr and the contrast estimates are
    MATLAB's whenever the design is (the run-spill fix changes it only when an event of
    several samples reaches the next run). The record says 'corrected'; on this concatenation
    the noise model is there and rdf is the effective one."""
    r = _run(ref, name)
    _usable(r)
    v = session
    out, a = _run_driver(v, ref, r, matlab=False)
    theirs = r.analysis
    box = _box(r)
    what = f"run {name} (default statistics)"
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
