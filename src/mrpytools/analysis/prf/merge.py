"""pRFv2's ``merge/pRFMergeParams.m``: how saveAnalysis' Merge joins a pRF analysis with the one
already in its file (edit/filesave.py save_analysis; the analysis and its overlays name it as
their mergeFunction).

* For the overlays (params and data are cells, one per scan): a scan the new analysis did not
  compute takes the old one's params and data; for a scan both computed, the old values fill the
  new overlay's NaN voxels (a continued analysis computed other voxels: pRFGUI's
  continueAnalysis). Whatever the overlay -- saveAnalysis pairs the two analyses' overlays by
  type, their name --: pRF.m's four and a model's own alike (the port's 'gaussian-elliptical':
  sigmaRatio, theta, radialDeviation; tests/test_prf_elliptical_app.py).
* For the analysis (params a struct, data its ``d`` cell): a scan only the old analysis had is
  added to the merged scan list (with its tseriesFile and scanParams) with its ``d``; for a scan
  both had, the merged ``d`` holds the new voxels' linearCoords, params and r followed by those of
  the old voxels the new run did not compute (in their sorted linear order, MATLAB's setdiff) --
  and, for an analysis fitted with the port's own hrfType 'GLMsingle library', its hrfIndex
  (each voxel's library HRF) in the same order (NaN for voxels of a d without one), and for one
  fitted with the port's own nested start its nestedStartWon the same way; its other fields
  (hrfLibrary among them) are the new d's, as MATLAB's.

A scan only in the old file whose ``d`` is missing (MATLAB errors indexing it) keeps the new
analysis' ``d``; an old analysis without ``d`` for a scan both computed keeps the new one's.

**Two models' fits are not merged** (mrPyTools' own; :class:`ModelMismatch`): every scan's
``d`` names the model its voxels were fitted with (models.analysis_model: its rfType and
paramsInfo's parameter names, else the rows of its params) -- e.g. pRF_divNorm for a
'gaussian-DoG-CSS' analysis MATLAB made, pRF_DoG_CSS for one the port made; the port's own
'divNorm-neural' (pRF_divNormNeural, divNorm's parameter names) is named by its rfType alone, so
a 'divNorm' file and a 'divNorm-neural' analysis are two models. When the file's and
the new analysis' scans name different models (or different parameter sets), the merge refuses
instead of joining them -- :class:`ModelMismatch`, a ``filesave.MergeRefused``: saveAnalysis'
Merge says why (mlr.warn) and saves nothing, the file unchanged, the new analysis kept in the
view. MATLAB's horzcat of the two params stops when their lengths differ (7 against 8) and
silently mixes two models of the same length. The driver's Continue makes the same comparison
before it computes anything (:func:`fits_of`, :func:`first_mismatch`). **Nor are the fits of two
HRF settings** (:class:`HRFMismatch`, a ModelMismatch): when both analyses hold fits and their
params' hrfType differ (:func:`analysis_hrf_type`: 'canonical' -- also without the field, as
MATLAB makes analyses -- or 'GLMsingle library'), the same refusal; the driver's Continue
checks it before computing too. MATLAB's pRFMergeParams knows no hrfType. **Nor, for one scan,
the fits of the port's nested start and fits without it** (:class:`NestedStartMismatch`, a
ModelMismatch): a scan's d fitted with the nested start has nestedStartWon
(:func:`nested_start_used`); where the file's and the new analysis' d of a scan both hold fits and
only one has it, the same refusal (the driver's Continue follows the analysis, or refuses before
computing: driver.py) -- but the fits of a prefit-only run (the new analysis' params have
prefitOnly on) join either kind: they have no nonlinear fit, which the nested start is a start of
(the driver's Continue fits them without it; the merged d's nestedStartWon is NaN for them).
**Nor, for one scan, fits on two stimulus grids** (:class:`StimGridMismatch`, a ModelMismatch):
since 2026-12-08 the port's stim structs put x / y at the centres of the drawn pixels and say so
(stimulus.COORDINATES_FIELD); MATLAB's -- and the port's before, and with ``matlab=True`` -- have
MATLAB's grid from edge to edge, which stretches positions and sizes by N/(N-1). Where the file's
and the new analysis' d of a scan both hold fits and their d.stim name different grids
(:func:`stim_grid_used`), the same refusal -- prefit-only fits too (their prefit grid is in the
stimulus' degrees) --; the driver's Continue fits the new voxels on the analysis' grid.
"""

from __future__ import annotations

import numpy as np

from ...edit.filesave import MergeRefused
from ...io.matfile import MatStruct, is_empty
from ...mlab import as_cell_items, cell_row

__all__ = ["pRFMergeParams", "prf_merge_params", "ModelMismatch", "HRFMismatch",
           "NestedStartMismatch", "StimGridMismatch", "NESTED_WON", "nested_start_used",
           "stim_grid_used", "GRID_TEXT", "check_models", "fits_of", "first_mismatch",
           "describe_fits", "analysis_hrf_type"]


class ModelMismatch(MergeRefused):
    """pRFMergeParams refuses to join the fits of two models into one analysis (saveAnalysis'
    Merge reports it and saves nothing: edit/filesave.py MergeRefused)."""


class HRFMismatch(ModelMismatch):
    """pRFMergeParams refuses to join the fits of two HRF settings (hrfType 'canonical' and
    'GLMsingle library') into one analysis."""


class NestedStartMismatch(ModelMismatch):
    """pRFMergeParams refuses to join, for one scan, fits made with the port's nested start
    (their d has nestedStartWon) and fits made without it into one analysis."""


class StimGridMismatch(ModelMismatch):
    """pRFMergeParams refuses to join, for one scan, fits made on the stimulus' pixel centres
    (the port's default since 2026-12-08) and fits made on MATLAB's grid into one analysis
    (:func:`stim_grid_used`)."""


#: the field of a scan's d whose presence says that its voxels were fitted with the port's own
#: nested start (driver.py: 1 where the nested start's end was kept, 0 the usual start's, NaN
#: no fit)
NESTED_WON = "nestedStartWon"


def nested_start_used(d):
    """Whether one scan's ``d`` holds fits made with the port's nested start (it has
    :data:`NESTED_WON`), None when it holds no fits."""
    if not isinstance(d, MatStruct):
        return None
    info = d.get("paramsInfo")
    if _empty(d.get("params")) and not isinstance(info, MatStruct):
        return None
    return NESTED_WON in d


def stim_grid_used(d):
    """The stimulus grid one scan's ``d`` holds fits on -- stimulus.stim_coordinates of its
    d.stim's first struct: 'pixel centres' (the port's default since 2026-12-08: x / y at the
    centres of the drawn pixels) or 'matlab' (MATLAB's grid: MATLAB's analyses, the port's before,
    ``matlab=True``'s) --; None when it holds no fits or no stimulus."""
    from .stimulus import stim_coordinates
    if not isinstance(d, MatStruct):
        return None
    info = d.get("paramsInfo")
    if _empty(d.get("params")) and not isinstance(info, MatStruct):
        return None
    stims = _items(d.get("stim"))
    if not stims or not isinstance(stims[0], (MatStruct, dict)):
        return None
    return stim_coordinates(stims[0])


#: how messages name the two grids (:func:`stim_grid_used`'s values)
GRID_TEXT = {"pixel centres": "the stimulus' pixel centres (mrPyTools' default)",
             "matlab": "MATLAB's stimulus grid (x / y from edge to edge: N/(N-1) stretched)"}


def _iscell(x) -> bool:
    return isinstance(x, (list, tuple)) or (isinstance(x, np.ndarray) and x.dtype == object)


def _items(x) -> list:
    if x is None or (not _iscell(x) and is_empty(x)):
        return []
    return list(as_cell_items(x))


def _empty(x) -> bool:
    return x is None or is_empty(x)


def _isnumeric(x) -> bool:
    return isinstance(x, (np.ndarray, float, int, np.floating, np.integer)) and \
        not (isinstance(x, np.ndarray) and x.dtype == object)


def _set(lst, i, value):
    """MATLAB's ``c{i} = value`` on a list (1-based, grows with [])."""
    while len(lst) < i:
        lst.append(None)
    lst[i - 1] = value


def _vec(x) -> np.ndarray:
    if _empty(x):
        return np.zeros(0)
    return np.ravel(np.asarray(x, dtype=float), order="F")


def _per_voxel(x, n) -> np.ndarray:
    """A d's per-voxel row (hrfIndex) as n values: NaN where it is missing or of another
    length."""
    v = _vec(x)
    return v if v.size == n else np.full(n, np.nan)


def _rf_type(params) -> str:
    fit = _fit_struct(params)
    rf = fit.get("rfType") if isinstance(fit, MatStruct) else None
    return "gaussian" if rf is None or _empty(rf) else str(rf)


def _prefit_only(params) -> bool:
    """Whether a pRF analysis' ``params`` were a prefit-only run's (pRFFit.prefitOnly on: its
    fits are the prefit's, without a nonlinear fit)."""
    fit = _fit_struct(params)
    v = fit.get("prefitOnly") if isinstance(fit, MatStruct) else None
    if v is None or _empty(v):
        return False
    try:
        return bool(np.all(np.asarray(v, dtype=float) != 0))
    except (TypeError, ValueError):
        return False


def _fit_struct(params):
    """``params.pRFFit`` (the first element of a struct array), or None."""
    fit = params.get("pRFFit") if isinstance(params, MatStruct) else None
    if fit is not None and not isinstance(fit, MatStruct):
        items = _items(fit)
        fit = items[0] if items else None
    return fit if isinstance(fit, MatStruct) else None


def analysis_hrf_type(params) -> str:
    """The HRF setting of a pRF analysis' ``params``: hrflibrary.hrf_type of its pRFFit --
    'canonical' (pRFv2's gamma HRF; also without the field or without pRFFit, as MATLAB makes
    analyses) or 'GLMsingle library' (the port's own) --; a stored value that is neither, as
    text (it differs from both)."""
    from .hrflibrary import hrf_type
    fit = _fit_struct(params)
    try:
        return hrf_type(fit)
    except ValueError:
        return repr(fit.get("hrfType"))


def _fits(rf_type, d):
    """What one scan's ``d`` holds fits of: (model file or None, parameter names, number of
    parameters or None) -- None when it holds none (no params, no paramsInfo)."""
    from .models import analysis_model, param_names
    if not isinstance(d, MatStruct):
        return None
    info = d.get("paramsInfo")
    prm = d.get("params")
    if _empty(prm) and (info is None or not isinstance(info, MatStruct)):
        return None
    names = tuple(param_names(info.get("paramNames"))) if isinstance(info, MatStruct) else ()
    n = None
    if not _empty(prm):
        a = np.asarray(prm)
        n = int(a.shape[0]) if a.ndim == 2 else int(a.size)
    elif names:
        n = len(names)
    return analysis_model(rf_type, d), names, n


def _differ(a, b) -> bool:
    (ma, na, ka), (mb, nb, kb) = a, b
    return ((ma is not None and mb is not None and ma != mb) or (na and nb and na != nb)
            or (ka is not None and kb is not None and ka != kb))


def fits_of(who, params, data) -> list:
    """The fits an analysis holds, one entry per scan of its ``data`` (its d cell) that holds
    any: ``(who, scan, rfType, (model file or None, parameter names, number of parameters or
    None))`` -- ``who`` names the analysis in messages (:func:`describe_fits`)."""
    rf = _rf_type(params)
    out = []
    for s, d in enumerate(_items(data), start=1):
        f = _fits(rf, d)
        if f is not None:
            out.append((who, s, rf, f))
    return out


def first_mismatch(seen):
    """The first two entries of ``seen`` (:func:`fits_of`'s) whose fits are of different models
    or parameter sets -- every pair compared: an entry that names neither its model nor its
    parameters agrees with any -- or None when they all agree."""
    for k, a in enumerate(seen):
        for b in seen[k + 1:]:
            if _differ(a[3], b[3]):
                return a, b
    return None


def describe_fits(x) -> str:
    """'fits of pRF_divNorm.m (rfType 'gaussian-DoG-CSS', scan 1: x y centerWidth ...)' for an
    entry of :func:`fits_of`."""
    _who, scan, rf, (model, names, n) = x
    model_text = (model + ".m") if model is not None else "an unknown model"
    detail = " ".join(names) if names else ("%i parameters" % n if n is not None else "")
    return "fits of %s (rfType '%s', scan %i: %s)" % (model_text, rf, scan, detail)


def check_models(oldParams, newParams, oldData, newData):
    """Raise :class:`ModelMismatch` when the old analysis' scans (``oldData``, its d cell) and
    the new one's (``newData``) hold fits of different models or parameter sets,
    :class:`HRFMismatch` when both hold fits and their params' hrfType differ
    (:func:`analysis_hrf_type`), and :class:`NestedStartMismatch` when a scan's fits were made
    with the nested start in one and without it in the other -- not for the fits of a
    prefit-only run (the new analysis' params have prefitOnly on: no nonlinear fit, to which the
    nested start never applies -- the driver fits a continued prefit-only run without it), which
    join either (module docstring); nothing when they agree or hold none."""
    old = fits_of("the analysis in the file", oldParams, oldData)
    new = fits_of("this analysis", newParams, newData)
    bad = first_mismatch(old + new)
    if bad is not None:
        raise ModelMismatch(_mismatch_text(*bad))
    if old and new:
        h_old, h_new = analysis_hrf_type(oldParams), analysis_hrf_type(newParams)
        if h_old != h_new:
            raise HRFMismatch(
                "(pRFMergeParams) Not merged: the analysis in the file holds fits made with "
                "hrfType '%s', this analysis fits made with hrfType '%s' -- one analysis cannot "
                "hold the fits of two HRF settings. The file is unchanged; the new analysis "
                "stays in the view (File > Analysis > Save can save it under another name)."
                % (h_old, h_new))
    old_d, new_d = _items(oldData), _items(newData)
    for s in range(1, min(len(old_d), len(new_d)) + 1):
        g_old, g_new = stim_grid_used(old_d[s - 1]), stim_grid_used(new_d[s - 1])
        if g_old is not None and g_new is not None and g_old != g_new:
            raise StimGridMismatch(
                "(pRFMergeParams) Not merged: for scan %i the analysis in the file holds fits "
                "made on %s, this analysis fits made on %s -- one analysis cannot hold fits on "
                "two grids (their positions and sizes differ by N/(N-1)). The file is unchanged; "
                "the new analysis stays in the view (File > Analysis > Save can save it under "
                "another name)." % (s, GRID_TEXT.get(g_old, g_old), GRID_TEXT.get(g_new, g_new)))
    if _prefit_only(newParams):
        return
    for s in range(1, min(len(old_d), len(new_d)) + 1):
        u_old, u_new = nested_start_used(old_d[s - 1]), nested_start_used(new_d[s - 1])
        if u_old is not None and u_new is not None and u_old != u_new:
            how = {True: "with", False: "without"}
            raise NestedStartMismatch(
                "(pRFMergeParams) Not merged: for scan %i the analysis in the file holds fits "
                "made %s the nested start (nestedStart), this analysis fits made %s it -- one "
                "analysis cannot hold the fits of both. The file is unchanged; the new analysis "
                "stays in the view (File > Analysis > Save can save it under another name)."
                % (s, how[u_old], how[u_new]))


def _mismatch_text(a, b) -> str:
    text = ("(pRFMergeParams) Not merged: %s holds %s, %s holds %s -- one analysis cannot hold "
            "the fits of two models." % (a[0], describe_fits(a), b[0], describe_fits(b)))
    if {a[3][0], b[3][0]} == {"pRF_divNorm", "pRF_DoG_CSS"}:
        text += (" (MATLAB's pRFv2 fits the divNorm model for 'gaussian-DoG-CSS'; "
                 "models.DOG_CSS_MODEL = 'pRF_divNorm' fits it here too.)")
    if {a[3][0], b[3][0]} == {"pRF_divNorm", "pRF_divNormNeural"}:
        text += (" ('divNorm' and mrPyTools' 'divNorm-neural' have the same parameters, but "
                 "'divNorm' convolves the drives with the HRF before it divides them and "
                 "'divNorm-neural' after: two models.)")
    return text + (" The file is unchanged; the new analysis stays in the view (File > Analysis "
                   "> Save can save it under another name).")


def pRFMergeParams(groupName, oldParams, newParams, oldData=None, newData=None):
    """``[mergedParams mergedData] = pRFMergeParams(groupName,oldParams,newParams,oldData,
    newData)`` -> ``(mergedParams, mergedData)`` (module docstring). Raises
    :class:`ModelMismatch` (a filesave.MergeRefused, which saveAnalysis reports) when the two
    analyses hold fits of different models."""
    if _iscell(newParams):
        merged_p = _items(newParams)
        merged_d = _items(newData)
        old_p = _items(oldParams)
        old_d = _items(oldData)
        new_d = _items(newData)
        for i in range(1, len(old_p) + 1):
            new_i = merged_p[i - 1] if i <= len(merged_p) else None
            if _empty(new_i) and not _empty(old_p[i - 1]):
                _set(merged_p, i, old_p[i - 1])
                if len(old_d) >= i:
                    _set(merged_d, i, old_d[i - 1])
        for k in range(1, len(merged_d) + 1):
            if (len(new_d) >= k and len(old_d) >= k and not _empty(new_d[k - 1])
                    and not _empty(old_d[k - 1]) and _isnumeric(new_d[k - 1])
                    and _isnumeric(old_d[k - 1])):
                old = np.asarray(old_d[k - 1], dtype=float)
                new = np.asarray(new_d[k - 1], dtype=float)
                cur = np.array(merged_d[k - 1], dtype=float, copy=True)
                if old.shape == cur.shape:
                    take = ~np.isnan(old) & np.isnan(cur)
                    cur[take] = old[take]
                if new.shape == cur.shape:
                    take = ~np.isnan(new) & np.isnan(cur)
                    cur[take] = new[take]
                merged_d[k - 1] = cur
        return cell_row(merged_p), cell_row(merged_d)

    if isinstance(oldParams, MatStruct) and isinstance(newParams, MatStruct):
        check_models(oldParams, newParams, oldData, newData)    # (two models: ModelMismatch)
    merged_p = newParams.copy(deep=False) if isinstance(newParams, MatStruct) else newParams
    merged_d = _items(newData) if newData is not None else None
    if isinstance(oldParams, MatStruct) and isinstance(newParams, MatStruct):
        if "scanList" in oldParams and "scanList" in newParams:
            name = "scanList"
        elif "scanNum" in oldParams and "scanNum" in newParams:
            name = "scanNum"
        else:
            name = ""
    else:
        name = ""
    scan_fields = ["scanParams"] if (name and "scanParams" in oldParams
                                     and "scanParams" in newParams) else []
    if name:
        old_d = _items(oldData)
        new_d = _items(newData)
        scans = list(_vec(merged_p[name]))
        tseries = _items(merged_p.get("tseriesFile"))
        old_ts = _items(oldParams.get("tseriesFile"))
        for f in scan_fields:
            merged_p[f] = _items(merged_p[f])
        for i, this_scan in enumerate(_vec(oldParams[name])):
            s = int(this_scan)
            if this_scan not in scans:
                scans.append(this_scan)
                tseries.append(old_ts[i] if i < len(old_ts) else None)
                for f in scan_fields:
                    old_f = _items(oldParams[f])
                    _set(merged_p[f], s, old_f[s - 1] if len(old_f) >= s else None)
                if merged_d:                     # (MATLAB: if ~isempty(newData))
                    _set(merged_d, s, old_d[s - 1] if len(old_d) >= s else None)
            else:
                od = old_d[s - 1] if len(old_d) >= s else None
                nd = new_d[s - 1] if len(new_d) >= s else None
                if not isinstance(od, MatStruct) or not isinstance(nd, MatStruct):
                    continue
                old_lin = _vec(od.linearCoords)
                new_lin = _vec(nd.linearCoords)
                # [dump missingPoints] = setdiff(old, new): sorted values, first occurrences
                values, first = np.unique(old_lin, return_index=True)
                keep = ~np.isin(values, new_lin)
                missing = first[keep]
                md = nd.copy(deep=False)
                md.linearCoords = np.concatenate([new_lin, old_lin[missing]]).reshape(1, -1)
                op = np.asarray(od.params, dtype=float)
                npr = np.asarray(nd.params, dtype=float)
                md.params = np.hstack([npr.reshape(npr.shape[0], -1),
                                       op.reshape(op.shape[0], -1)[:, missing]])
                orr = np.asarray(od.r, dtype=float)
                nr = np.asarray(nd.r, dtype=float)
                orr = orr.reshape(old_lin.size, -1) if orr.size else orr.reshape(0, nr.shape[1])
                md.r = np.vstack([nr.reshape(new_lin.size, -1), orr[missing, :]])
                if "hrfIndex" in od or "hrfIndex" in nd:
                    # (the port's own hrfType 'GLMsingle library': each voxel's HRF, joined as
                    # the params are -- NaN for the voxels of a d that has none)
                    md.hrfIndex = np.concatenate([
                        _per_voxel(nd.get("hrfIndex"), new_lin.size),
                        _per_voxel(od.get("hrfIndex"), old_lin.size)[missing]]).reshape(1, -1)
                if NESTED_WON in od or NESTED_WON in nd:
                    # (the port's own nested start: which start's end each voxel's fit kept,
                    # joined as hrfIndex -- check_models refused fits made without it)
                    md[NESTED_WON] = np.concatenate([
                        _per_voxel(nd.get(NESTED_WON), new_lin.size),
                        _per_voxel(od.get(NESTED_WON), old_lin.size)[missing]]).reshape(1, -1)
                _set(merged_d, s, md)
        merged_p[name] = np.asarray(scans, dtype=float).reshape(1, -1)
        merged_p.tseriesFile = cell_row(tseries)
        for f in scan_fields:
            merged_p[f] = cell_row(merged_p[f])
    return merged_p, (cell_row(merged_d) if merged_d is not None else newData)


#: snake_case name of :func:`pRFMergeParams`
prf_merge_params = pRFMergeParams
