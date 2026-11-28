"""GLM_v2's computational core against MATLAB: validation/reference_glmv2.mat, written by
validation/glmv2_check.m running glmAnalysis end to end on the 7T event-related session (suite
'glmv2' of tests/_reference.py; every test here skips while the file is missing).

From each run's params (``ref.runs(k).params``, what glmAnalysis was given) the port recomputes,
on the same box of the Concatenation scan read with its own loadScan/loadTSeries: the HRF
(feval of the model with defaultParams, as glmAnalysis calls it), the stimulus volumes (getStimvol
with the scan's GLM_v2 parameters), the design matrix (makeDesignMatrix, testDesignMatrix), the
statistics (getGlmStatistics) and the overlays' values (transformStatistic), and compares them with
the installed analysis (``ref.runs(k).analysis``: its d{1} and overlays, cropped to the box by the
script); getEstimates on MATLAB's own d{1} against ``ref.runs(k).estimates``; the HRF models alone
(``ref.hrf``) and every FDR / FWE method on one run's raw p (``ref.adjust``).

Tolerances: ~1e-9 relative where MATLAB's arithmetic is reproduced (the BLAS and FFT libraries
differ in the last bits); p values also within a few 1e-16 absolutely (1 - cdf rounds to the
doubles near 1); Z and -log10(P) compared through the p they stand for (a p near 1e-16 moves Z
by up to 0.02 per ulp of 1 - p); adjusted p within 1e-12 (p*m/i amplifies a 1e-16 difference).

Two documented differences are checked as such: in 'Or' mode with several components MATLAB's
"T" statistic is sqrt(F) (the port's default is the T with the same p: the comparison uses
``or_t_statistic='sqrtF'``), and getEstimates' 'Or' contrast standard errors, which MATLAB
interleaves (compared with ``fix_contrast_ste_order=False``)."""

import math

import numpy as np
import pytest

from _reference import reference
from mrpytools import specfun
from mrpytools.analysis.glmv2 import (convert_old_glm_params, estimate_number_true_h0,
                                      feval_hrf, get_estimates, get_glm_statistics,
                                      make_contrast_names, make_design_matrix, mr_downsample,
                                      mrem, test_design_matrix as null_columns,
                                      transform_statistic)
from mrpytools.io.matfile import MatStruct, MatStructArray, is_empty
from mrpytools.mlab import as_cell_items

pytestmark = pytest.mark.matlab_reference("glmv2")

RUNS = ("doubleGamma", "derivOr", "derivAddRight", "derivOneComponentLeft", "boxcar",
        "deconvolution", "zValue", "log10P", "pValueMethods", "designBlock", "designSetValue",
        "designEV", "roiLoaded", "roiVisible")


# ----------------------------------------------------------------------------------- helpers
@pytest.fixture(scope="module")
def ref():
    return reference("glmv2")


def _items(x) -> list:
    if x is None:
        return []
    if isinstance(x, MatStructArray):
        return list(x)
    if isinstance(x, MatStruct):
        return [x]
    return list(as_cell_items(x))


def _text(x) -> str:
    if x is None or (isinstance(x, np.ndarray) and x.size == 0):
        return ""
    return str(x)


def _num(x):
    return np.asarray(x, dtype=float)


def _scalar(x) -> float:
    return float(np.asarray(x, dtype=float).ravel()[0])


def _run(ref, name):
    for r in _items(ref.runs):
        if _text(r.name) == name:
            return r
    pytest.skip(f"no run '{name}' in the reference")


def _usable(r):
    err = _text(r.get("error"))
    if err:
        pytest.skip(f"MATLAB run '{_text(r.name)}' did not complete: {err[:200]}")
    if r.get("analysis") is None or is_empty(r.analysis):
        pytest.skip(f"MATLAB run '{_text(r.name)}' installed no analysis")


def _cell1(x):
    """The first element of a 1 x 1 cell (d{1}, data{1}, scanParams{1}), or x itself."""
    items = _items(x) if isinstance(x, (list, tuple, np.ndarray)) and \
        getattr(x, "dtype", object) == object else [x]
    return items[0] if items else None


def _close(got, want, what, rtol=1e-9, atol=0.0):
    got = np.asarray(got, dtype=float)
    want = np.asarray(want, dtype=float)
    if got.shape != want.shape and got.size == want.size:
        got = got.reshape(want.shape)
    assert got.shape == want.shape, f"{what}: shape {got.shape} vs MATLAB {want.shape}"
    gn, wn = np.isnan(got), np.isnan(want)
    assert np.array_equal(gn, wn), f"{what}: NaN at {int((gn != wn).sum())} other places"
    ok = ~gn
    if not ok.any():
        return
    err = np.abs(got[ok] - want[ok])
    tol = atol + rtol * np.abs(want[ok])
    worst = int(np.argmax(err - tol))
    assert np.all(err <= tol), (f"{what}: max |difference| {err.max():.3g} (worst "
                                f"{got[ok][worst]!r} vs MATLAB {want[ok][worst]!r})")


def _rtol(want):
    """Relative tolerance by the class MATLAB stored: double ~1e-9, single ~1e-5 (single sums of
    1680 frames)."""
    return 1e-5 if np.asarray(want).dtype == np.float32 else 1e-9


def _box(r):
    return np.asarray(r.box, dtype=float).astype(int).reshape(3, 2)


# ---------------------------------------------------------------------- the session's scan
@pytest.fixture(scope="module")
def scan(er_session_dir):
    """loadScan(view, 1, Concatenation, 0) and where its time series is: plain data."""
    from mrpytools.analysis.eventrelated import load_scan
    from mrpytools.core.mlr import close_session, mlr, open_session
    from mrpytools.core.view import new_view, view_get
    open_session(er_session_dir)
    try:
        mlr.disp = lambda m: None
        v = new_view()
        g = view_get(v, "groupNum", "Concatenation")
        base = load_scan(v, 1, g, 0)
        info = dict(path=view_get(v, "tseriesPathStr", 1, g),
                    nslices=view_get(v, "nslices", 1, g),
                    junk=int(view_get(v, "junkframes", 1, g)))
    finally:
        close_session()
    return base, info, {}


def _box_data(scan, box, precision):
    """The box's time series (loadScan's x/y/slice ranges, junk frames removed), cached."""
    from mrpytools.io.tseries import read_tseries
    base, info, cache = scan
    key = (tuple(box.ravel()), precision)
    if key not in cache:
        data = read_tseries(info["path"], [int(box[2, 0]), int(box[2, 1])], None,
                            [int(box[0, 0]), int(box[0, 1])], [int(box[1, 0]), int(box[1, 1])],
                            precision, nslices=info["nslices"])
        cache.clear()
        cache[key] = data[:, :, :, info["junk"]:info["junk"] + int(_scalar(base.nFrames))]
    return cache[key]


def _glm_stimvol(d, sp):
    """getStimvol(d, scanParams) for this session's mgl stimfiles, GLM_v2's fields included
    (supersamplingMode, stimDurationMode, stimDuration): getStimvol.m:133-342 for mgl files --
    supersampling 1 ('Automatic' finds no sub-frame times in mgl files; 'Set value' takes the
    fields), the durations max(1,round(stimDuration/tr)) or, for 'Block', each event lasting
    until the next event of any type in its run. The ported get_stimvol does the rest."""
    from mrpytools.analysis.stimvol import get_stimvol
    from mrpytools.core.mlrutil import str2num
    var = MatStruct()
    for k in ("varname", "taskNum", "phaseNum", "segmentNum"):
        if k in sp and not is_empty(sp[k]):
            var[k] = sp[k]
    tr = _scalar(d.tr)
    mode = _text(sp.get("supersamplingMode"))
    dur_mode = _text(sp.get("stimDurationMode"))
    stim_duration = sp.get("stimDuration") if "stimDuration" in sp else None
    if is_empty(stim_duration):
        stim_duration = None
    if mode == "Automatic":
        if "stimDuration" in sp and "stimDurationMode" in sp:
            if dur_mode == "From file":
                stim_duration = tr
            else:
                if isinstance(stim_duration, str):
                    stim_duration = str2num(stim_duration)
                if stim_duration is not None and mrem(_scalar(stim_duration), tr):
                    stim_duration = tr * mrem(_scalar(stim_duration), tr)   # (getStimvol.m:181)
        else:
            stim_duration = tr
        design = estimation = 1.0
    elif mode == "Set value":
        estimation = _scalar(sp.estimationSupersampling)
        design = _scalar(sp.designSupersampling) if "designSupersampling" in sp else 1.0
    else:
        design = estimation = 1.0
    assert design == 1.0, "getStimvol refuses design supersampling for mgl stimfiles"
    if stim_duration is not None:
        var.stimDuration = _scalar(stim_duration)
    d = get_stimvol(d.copy(deep=False), var)
    if dur_mode == "Block":
        rt = np.atleast_2d(_num(d.concatInfo.runTransition)).astype(int)
        vols = [np.asarray(v, dtype=float) for v in d.stimvol]
        durations = [[] for _ in vols]
        for i in range(rt.shape[0]):
            run_length = (rt[i, 1] - rt[i, 0]) * int(design) + 1
            stim = np.zeros((run_length, len(vols)), dtype=bool)
            local = [v[(v >= rt[i, 0]) & (v <= rt[i, 1])] - (rt[i, 0] - 1) for v in vols]
            for k, lv in enumerate(local):
                stim[lv.astype(int) - 1, k] = True
            onsets = np.flatnonzero(stim.any(axis=1))
            all_dur = np.zeros(run_length)
            all_dur[onsets] = np.diff(np.append(onsets, run_length))
            for k in range(len(vols)):
                durations[k].extend(all_dur[stim[:, k]])
        d.stimDurations = [np.asarray(x, dtype=float) for x in durations]
    d.estimationSupersampling = estimation
    d.designSupersampling = design
    return d


def _run_design(scan, params):
    """What glmAnalysis does before getGlmStatistics (glmAnalysis.m:286-378), on loadScan's d."""
    base, _, _ = scan
    sp = _cell1(params.scanParams)
    d = _glm_stimvol(base, sp)
    hrf_params, hrf = feval_hrf(_text(params.hrfModel), params.hrfParams,
                                _scalar(d.tr) / d.designSupersampling,
                                _scalar(sp.acquisitionDelay), True)
    d.hrf = hrf
    d.volumes = np.arange(1, int(_scalar(d.dim[0, 3])) + 1, dtype=float).reshape(1, -1)
    dm = make_design_matrix(d, params, 0, 1)
    dm.emptyEVcomponents = null_columns(dm.scm, dm.nhdr, dm.nHrfComponents, params.EVnames,
                                        disp=lambda m: None)
    return dm, hrf_params


def _precision(ref):
    p = _text(ref.prefs.get("defaultPrecision")) if "prefs" in ref else ""
    return p or "double"


def _or_mode(params):
    return _text(params.get("componentsCombination")) == "Or" and \
        np.count_nonzero(_num(params.componentsToTest)) > 1


# ------------------------------------------------------------------------------- HRF models
def test_hrf_models_match_matlab(ref):
    entries = _items(ref.hrf)
    assert entries, "ref.hrf is empty"
    for e in entries:
        what = f"hrf '{_text(e.name)}'"
        delay = None if is_empty(e.get("sampleDelay")) else _scalar(e.sampleDelay)
        if _text(e.get("error")):
            with pytest.raises(Exception):
                feval_hrf(_text(e.model), e.params, _scalar(e.sampleDuration), delay, True)
            continue
        params, hrf = feval_hrf(_text(e.model), e.params, _scalar(e.sampleDuration), delay, True)
        want = _num(e.hrf)
        _close(hrf, want.reshape(hrf.shape) if want.size == hrf.size else want, what,
               rtol=1e-12, atol=1e-15)
        out = e.paramsOut
        for k in out.keys():
            if k == "paramInfo":
                continue
            assert k in params, f"{what}: field {k} missing"
            if isinstance(out[k], str):
                assert params[k] == out[k], f"{what}.{k}"
            else:
                _close(params[k], out[k], f"{what}.{k}", rtol=1e-12, atol=1e-15)
        extra = [k for k in params.keys() if k not in out.keys()]
        assert not extra, f"{what}: fields MATLAB does not return: {extra}"


# ----------------------------------------------------------------------------- design matrix
@pytest.mark.parametrize("name", RUNS)
def test_design_matches_matlab(ref, scan, name):
    r = _run(ref, name)
    _usable(r)
    params = r.params
    d1 = _cell1(r.analysis.d)
    dm, hrf_params = _run_design(scan, params)
    what = f"run {name}"
    # the stimulus volumes and durations getStimvol gave (glmAnalysis keeps
    # unique(ceil(stimvol/designSupersampling)) and the durations as they were)
    for k, (got, want) in enumerate(zip(dm.stimvol, _items(d1.stimvol))):
        assert np.array_equal(np.unique(np.ceil(np.asarray(got) / dm.designSupersampling)),
                              _num(want).ravel()), f"{what}: stimvol {k}"
    for k, (got, want) in enumerate(zip(dm.stimDurations, _items(d1.stimDurations))):
        assert np.array_equal(np.asarray(got, dtype=float), _num(want).ravel()), \
            f"{what}: stimDurations {k}"
    _close(dm.scm, d1.scm, f"{what}: scm", rtol=1e-12, atol=1e-14)
    _close(dm.EVmatrix, d1.EVmatrix, f"{what}: EVmatrix", rtol=0, atol=0)
    _close(dm.runTransitions, d1.runTransitions, f"{what}: runTransitions", rtol=0)
    for k in ("nhdr", "hdrlen", "nHrfComponents"):
        assert _scalar(dm[k]) == _scalar(d1[k]), f"{what}: {k}"
    want_empty = d1.get("emptyEVcomponents")
    assert (dm.emptyEVcomponents is None) == is_empty(want_empty), f"{what}: emptyEVcomponents"
    if dm.emptyEVcomponents is not None:
        assert np.array_equal(_num(dm.emptyEVcomponents).ravel(), _num(want_empty).ravel())
    # d.actualhrf is the model at the design sampling, d.hrf its downsampled version
    # (glmAnalysis.m:626-627)
    _close(dm.hrf, d1.actualhrf, f"{what}: actualhrf", rtol=1e-12, atol=1e-15)
    sp = _cell1(params.scanParams)
    ds = mr_downsample(dm.hrf, dm.designSupersampling / dm.estimationSupersampling,
                       math.floor(mrem(_scalar(sp.acquisitionDelay),
                                       _scalar(dm.tr) / dm.estimationSupersampling)
                                  * dm.designSupersampling / dm.estimationSupersampling
                                  / _scalar(dm.tr)) + 1)
    _close(ds, d1.hrf, f"{what}: hrf", rtol=1e-12, atol=1e-15)
    # the HRF parameters glmAnalysis stored (feval with defaultParams: maxModelHrf added)
    stored = r.analysis.params.hrfParams
    for k in stored.keys():
        if k != "paramInfo" and not isinstance(stored[k], str):
            _close(hrf_params[k], stored[k], f"{what}: hrfParams.{k}", rtol=1e-12, atol=1e-15)


# ---------------------------------------------------------------------------------- statistics
def _overlay_map(r):
    return {_text(o.name): o for o in _items(r.analysis.overlays)}


def _test_names(params):
    contrasts = params.get("contrasts")
    names = make_contrast_names(contrasts, [str(x) for x in _items(params.EVnames)],
                                _text(params.get("tTestSide")) or "Both") \
        if not is_empty(contrasts) else []
    return names, [f"T ({n})" for n in names] + [f"F ({_text(n)})" for n in
                                                  _items(params.get("fTestNames"))]


def _output_name(test_output, prefix, test_name):
    if test_output == "Z value":
        return f"{prefix}Z [{test_name}]"
    if test_output == "-log10(P) value":
        return f"-log10({prefix}P) [{test_name}]"
    return f"{prefix}P [{test_name}]"


def _as_p(values, test_output):
    """The p a converted overlay stands for (to compare without the tails' amplification)."""
    v = np.asarray(values, dtype=float)
    with np.errstate(invalid="ignore", over="ignore"):
        if test_output == "Z value":
            return np.where(v > 0, np.asarray(specfun.normcdf(v, 0.0, 1.0, "upper"),
                                              dtype=float), np.where(np.isnan(v), np.nan, 0.5))
        if test_output == "-log10(P) value":
            return 10.0 ** (-v)
    return v


@pytest.mark.parametrize("name", RUNS)
def test_statistics_match_matlab(ref, scan, name):
    r = _run(ref, name)
    _usable(r)
    params = r.params
    d1 = _cell1(r.analysis.d)
    precision = _precision(ref)
    box = _box(r)
    what = f"run {name}"
    dm, _ = _run_design(scan, params)
    dm.data = _box_data(scan, box, precision)
    roi_mask = None
    if "roiBoxMask" in r and not is_empty(r.roiBoxMask):
        roi_mask = np.asarray(r.roiBoxMask, dtype=bool).reshape(dm.data.shape[:3], order="F") \
            if np.asarray(r.roiBoxMask).ndim < 3 else np.asarray(r.roiBoxMask, dtype=bool)
    or_mode = _or_mode(params)
    dd, out = get_glm_statistics(dm, params, 1, precision, 1, warn=lambda m: None,
                                 or_t_statistic="sqrtF" if or_mode else "equivalent")

    def masked(a):
        a = np.array(a, dtype=float)
        if roi_mask is not None:
            a[~roi_mask] = np.nan
        return a

    assert _scalar(dd.rdf) == _scalar(d1.rdf), f"{what}: rdf"
    if "mdf" in d1 and not is_empty(d1.mdf):
        assert np.array_equal(_num(dd.mdf).ravel(), _num(d1.mdf).ravel()), f"{what}: mdf"
    ehdr = np.array(dd.ehdr, dtype=float)
    if roi_mask is not None:
        ehdr[~roi_mask] = np.nan
    _close(ehdr, d1.ehdr, f"{what}: ehdr", rtol=_rtol(d1.ehdr), atol=1e-12)
    _close(masked(dd.s2), d1.s2, f"{what}: s2", rtol=_rtol(d1.s2))
    overlays = _overlay_map(r)
    _close(masked(out.r2), _cell1(overlays["r2"].data), f"{what}: r2 overlay",
           rtol=_rtol(_cell1(overlays["r2"].data)), atol=1e-13)
    contrast_names, test_names = _test_names(params)
    compared = 1
    if "contrast" in out:
        for k, cname in enumerate(contrast_names):
            if cname in overlays:
                want = _cell1(overlays[cname].data)
                _close(masked(out.contrast[..., k]), want, f"{what}: overlay '{cname}'",
                       rtol=_rtol(want), atol=1e-12)
                compared += 1
    if "statistic" in out:
        for k, tname in enumerate(test_names):
            if tname in overlays:
                want = _cell1(overlays[tname].data)
                _close(masked(out.statistic[..., k]), want, f"{what}: overlay '{tname}'",
                       rtol=max(_rtol(want), 1e-8), atol=1e-10)
                compared += 1
    if "parametricP" in out and _scalar(params.get("parametricTests", 1)):
        p_raw = masked(out.parametricP) if roi_mask is None else \
            np.where(roi_mask[..., None], out.parametricP, np.nan)
        test_output = _text(params.get("testOutput")) or "P value"
        conv, fdr, fwe = transform_statistic(p_raw, precision, params)
        for prefix, values, atol in (("", conv, 3e-16), ("FDR-adjusted ", fdr, 1e-12),
                                     ("FWE-adjusted ", fwe, 1e-12)):
            if values is None:
                continue
            for k, tname in enumerate(test_names):
                oname = _output_name(test_output, prefix, tname)
                if oname not in overlays:
                    continue
                want = _cell1(overlays[oname].data)
                _close(_as_p(values[..., k], test_output), _as_p(want, test_output),
                       f"{what}: overlay '{oname}'", rtol=1e-8, atol=atol)
                compared += 1
    assert compared > 1, f"{what}: no overlay besides r2 was identified"


@pytest.mark.parametrize("name", ["derivOr"])
def test_or_t_statistic_is_the_documented_difference(ref, scan, name):
    """MATLAB's 'Or' "T" overlays are sqrt(F); the port's default T has the F-test's two-sided
    p, which is MATLAB's own P overlay."""
    r = _run(ref, name)
    _usable(r)
    params = r.params
    if not _or_mode(params) or not _scalar(params.get("outputStatistic", 0)):
        pytest.skip("not an 'Or' run with the statistic output")
    precision = _precision(ref)
    dm, _ = _run_design(scan, params)
    dm.data = _box_data(scan, _box(r), precision)
    dd, out = get_glm_statistics(dm, params, 1, precision, 1, warn=lambda m: None)
    rdf = _scalar(dd.rdf)
    n_c = np.atleast_2d(_num(params.contrasts)).shape[0]
    t = np.asarray(out.statistic[..., :n_c], dtype=float)
    p_two = 2 * np.asarray(specfun.t_upper_tail(t, rdf), dtype=float)
    p_matlab = np.asarray(out.parametricP[..., :n_c], dtype=float)
    ok = ~np.isnan(t) & (p_matlab > 1e-12)
    assert np.allclose(p_two[ok], p_matlab[ok], rtol=1e-6)


# ----------------------------------------------------------------------------------- estimates
@pytest.mark.parametrize("name", RUNS)
def test_estimates_match_matlab(ref, name):
    r = _run(ref, name)
    _usable(r)
    if _text(r.get("estimatesError")):
        pytest.skip(f"MATLAB's getEstimates failed: {_text(r.estimatesError)[:200]}")
    d1 = _cell1(r.analysis.d).copy(deep=False)
    box = _box(r)
    dims = (box[:, 1] - box[:, 0] + 1).astype(int)
    d1.dim = np.array([[*dims, _scalar(np.ravel(_num(d1.dim))[3])]], dtype=float)
    voxels = np.atleast_2d(_num(r.estimatesVoxels)).astype(int)
    rel = voxels - box[:, 0][None, :] + 1
    params = convert_old_glm_params(r.analysis.params)
    or_scramble = _or_mode(params) and np.atleast_2d(_num(params.contrasts)).shape[0] > 1 \
        if "contrasts" in params and not is_empty(params.contrasts) else False
    est, idx = get_estimates(d1, params, rel, warn=lambda m: None,
                             fix_contrast_ste_order=not or_scramble)
    what = f"run {name}"
    # back to linear scan indices
    sub = np.stack(np.unravel_index(np.asarray(idx) - 1, tuple(dims), order="F"), 1) + box[:, 0]
    scan_dims = (120, 120, 52)
    lin = sub[:, 0] + scan_dims[0] * (sub[:, 1] - 1) + scan_dims[0] * scan_dims[1] * \
        (sub[:, 2] - 1)
    assert np.array_equal(lin, _num(r.estimatesIndices).ravel().astype(int)), \
        f"{what}: estimatesIndices"
    want = r.estimates
    for k in ("betas", "betaSte", "hdr", "hdrSte", "contrastBetas", "contrastBetaSte",
              "contrastHdr", "contrastHdrSte", "time"):
        w = want.get(k)
        g = est.get(k)
        if is_empty(w):
            assert g is None or np.size(g) == 0, f"{what}: {k} should be empty"
            continue
        _close(np.asarray(g, dtype=float).reshape(np.shape(w)) if np.size(g) == np.size(w)
               else g, w, f"{what}: estimates.{k}", rtol=1e-9, atol=1e-12)


# ------------------------------------------------------------------- FDR / FWE, all methods
def test_adjustments_match_matlab(ref):
    if "adjust" not in ref or is_empty(ref.adjust):
        pytest.skip("no ref.adjust")
    adj = ref.adjust
    p = _num(adj.p)
    for case in _items(adj.cases):
        what = f"adjust '{_text(case.name)}'"
        if _text(case.get("error")):
            with pytest.raises(Exception):
                transform_statistic(p, "double", case.params)
            continue
        conv, fdr, fwe = transform_statistic(p, "double", case.params)
        test_output = _text(case.params.get("testOutput")) or "P value"
        if not is_empty(case.get("converted")):
            _close(_as_p(conv, test_output), _as_p(case.converted, test_output),
                   f"{what}: converted", rtol=1e-12, atol=0)
        for label, got, want in (("fdr", fdr, case.get("fdr")), ("fwe", fwe, case.get("fwe"))):
            if is_empty(want):
                continue
            _close(_as_p(got, test_output), _as_p(want, test_output), f"{what}: {label}",
                   rtol=1e-12, atol=1e-15)


def test_true_nulls_estimates_match_matlab(ref):
    if "adjust" not in ref or is_empty(ref.adjust):
        pytest.skip("no ref.adjust")
    p = _num(ref.adjust.p)
    for e in _items(ref.adjust.trueH0):
        what = f"estimateNumberTrueH0 '{_text(e.method)}'"
        if _text(e.get("error")):
            continue
        params = MatStruct(trueNullsEstimationMethod=_text(e.method),
                           trueNullsEstimationThreshold=_scalar(e.threshold))
        m0, lam = estimate_number_true_h0(p[..., int(_scalar(e.test)) - 1], params)
        if is_empty(e.numberTrueH0):
            assert m0 is None, what
        else:
            assert m0 == pytest.approx(_scalar(e.numberTrueH0), rel=1e-12), what
        if is_empty(e.get("lambda")):
            assert lam is None, what
        else:
            assert lam == pytest.approx(_scalar(e["lambda"]), rel=1e-12), what
