"""pRFv2's ``merge/pRFMergeParams.m``: how saveAnalysis' Merge joins a pRF analysis with the one
already in its file (edit/filesave.py save_analysis; the analysis and its overlays name it as
their mergeFunction).

* For the overlays (params and data are cells, one per scan): a scan the new analysis did not
  compute takes the old one's params and data; for a scan both computed, the old values fill the
  new overlay's NaN voxels (a continued analysis computed other voxels: pRFGUI's
  continueAnalysis) -- the two arrays matched by MATLAB's sizes, which have no trailing singleton
  dimensions beyond the second (a scan of one slice: its overlay nx x ny x 1 as the driver
  installs it, nx x ny as a MAT file gives the file's back; until 2026-12-16 the port compared
  numpy's shapes there and left the old voxels NaN, where pRFMergeParams.m:42-51 merges them).
  Whatever the overlay -- saveAnalysis pairs the two analyses' overlays by type, their name --:
  pRF.m's four and a model's own alike (the port's 'gaussian-elliptical': sigmaRatio, theta,
  radialDeviation; tests/test_prf_elliptical_app.py).
* For the analysis (params a struct, data its ``d`` cell): a scan only the old analysis had is
  added to the merged scan list (with its tseriesFile and scanParams) with its ``d``; for a scan
  both had, the merged ``d`` holds the new voxels' linearCoords, params and r followed by those of
  the old voxels the new run did not compute (in their sorted linear order, MATLAB's setdiff) --
  and the port's own per-voxel rows (fields.py PER_VOXEL_FIELDS, merge 'voxels, NaN': for an
  analysis fitted with hrfType 'GLMsingle library' its hrfIndex, each voxel's library HRF; for one
  fitted with the nested start its nestedStartWon) in the same order, NaN for the voxels of a d
  without the row; a cross-validated scan's record (d.crossValidation: crossval.cv_store's) with
  each of its per-voxel arrays (fields.py CV_VOXEL_FIELDS: cvR2, cvr, each held-out run's
  scores, each fold's parameters, ...) joined along its voxels' axis in the same order -- its
  fill for the voxels of a record without it --, its plan (k, folds, labels, ...) the new d's,
  which check_models found equal to the file's; the runs' records (d.mrpytoolsProvenance)
  joined, last ("The records of the runs" below); its other fields (hrfLibrary among them) are
  the new d's, as MATLAB's.

A scan only in the old file whose ``d`` is missing (MATLAB errors indexing it) keeps the new
analysis' ``d``; an old analysis without ``d`` for a scan both computed keeps the new one's.

**Whether the two analyses' fits can be joined** is signature.py's (:func:`check_models`:
signature.compare of the two, each key with its policy and its message; the classes below are
its refusals). The keys as they were before signature.py (2026-12-15), and the one it added:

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
before it computes anything (signature.Continuation). **Nor are the fits of two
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
**Nor, for one scan, fits of two fold plans** (:class:`CrossValidationMismatch`, a
ModelMismatch): a cross-validated scan's d keeps its plan (signature.CV_FIELD: k, folds, its
version and whether the fit of all runs is in it; the runs' labels are information only),
ordinary fits none: cross-validated fits of two plans, or cross-validated and ordinary fits, are
not joined (the driver's Continue follows the analysis' plan, or refuses an ordinary run of a
cross-validated analysis and the reverse, before computing: driver.py). (MATLAB's own
pRFMergeParams.m keeps the new d's other fields: a MATLAB Continue of a cross-validated analysis,
which fits without cross-validation -- MATLAB's pRF ignores crossval --, leaves the merged d
without d.crossValidation.)

**The records of the runs** (core/provenance.py: each scan's d.mrpytoolsProvenance, a cell of
records, one per run that fitted voxels of the scan, oldest first) never refuse a merge
(2026-12-16): where the new analysis' records of a scan differ from the file's in the settings
the fits used or in ``matlab`` (signature.compare's provenance), one warning says how
(signature.provenance_text; differences of the port's version or commit are a note in it) and
the merge goes on -- not where the new records list every one of the file's for the scan, a run
that continued this analysis and said them before computing. The merged d of a scan both hold
lists the file's records, then the new ones it does not have (core/provenance.py join_records) --
only the new ones where none of the file's voxels is left -- as its last field; a scan only one
analysis holds keeps its d, records and all. An analysis without records (MATLAB's, the port's
before 2026-12-16) is compared with nothing. (MATLAB's pRFMergeParams.m keeps the new d's fields:
a MATLAB Continue drops the record of each scan it fits.)
"""

from __future__ import annotations

import numpy as np

from ...core import provenance as PV
from ...edit.filesave import MergeRefused
from ...io.matfile import MatStruct, is_empty
from ...mlab import as_cell_items, cell_row
from . import fields as F
from . import signature as SG
# (the readers and their texts live in signature.py; their names here as before 2026-12-15)
from .signature import (GRID_TEXT, NESTED_WON, analysis_hrf_type, describe_fits,  # noqa: F401
                        first_mismatch, fits_of, nested_start_used, stim_grid_used)

__all__ = ["pRFMergeParams", "prf_merge_params", "ModelMismatch", "HRFMismatch",
           "NestedStartMismatch", "StimGridMismatch", "CrossValidationMismatch", "REFUSALS",
           "NESTED_WON", "nested_start_used", "stim_grid_used", "GRID_TEXT", "check_models",
           "fits_of", "first_mismatch", "describe_fits", "analysis_hrf_type"]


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


class CrossValidationMismatch(ModelMismatch):
    """pRFMergeParams refuses to join, for one scan, fits of two fold plans -- cross-validated
    fits of different folds, or cross-validated and ordinary fits -- into one analysis
    (signature.CV_FIELD)."""


#: the refusal of each key of signature.KEYS that refuses (signature.merge_text says why; the
#: provenance never refuses)
REFUSALS = {"model": ModelMismatch, "paramNames": ModelMismatch, "hrfType": HRFMismatch,
            "stimGrid": StimGridMismatch, "nestedStart": NestedStartMismatch,
            "crossValidation": CrossValidationMismatch}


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


def _matlab_size(shape) -> tuple:
    """An array's size as MATLAB has it: without trailing singleton dimensions beyond the second
    (MATLAB arrays have none -- a MAT file gives a scan of one slice, nx x ny x 1, back as
    nx x ny)."""
    s = list(shape)
    while len(s) > 2 and s[-1] == 1:
        s.pop()
    return tuple(s)


def _as_shape(a, shape):
    """``a`` reshaped to ``shape`` where only trailing singleton dimensions beyond the second
    differ (:func:`_matlab_size`: the same MATLAB array), else None."""
    if a.shape == tuple(shape):
        return a
    if _matlab_size(a.shape) == _matlab_size(shape):
        return a.reshape(shape)
    return None


def check_models(oldParams, newParams, oldData, newData):
    """Whether the old analysis (``oldParams``, its d cell ``oldData``: the file's) and the new
    one can be joined: signature.compare of their signatures, the new fits joined to the old
    (``joining``), every key with its policy (module docstring). The first difference that
    refuses raises its class of :data:`REFUSALS` -- :class:`ModelMismatch` (two models or
    parameter sets, every pair of scans of both), :class:`HRFMismatch` (both hold fits, their
    hrfType differ), :class:`StimGridMismatch`, :class:`NestedStartMismatch` (not for the fits of
    a prefit-only run -- the new analysis' params have prefitOnly on: no nonlinear fit, to which
    the nested start never applies --, which join either), :class:`CrossValidationMismatch` --
    with signature.merge_text's message; then the records' differences in the settings used or
    ``matlab`` are said in one warning (mlr.warn: signature.provenance_text; not those of a
    continued run's records, which its run said). Nothing when they agree or hold no fits."""
    old = SG.fit_signature(oldParams, oldData, who=SG.WHO_FILE)
    new = SG.fit_signature(newParams, newData, who=SG.WHO_NEW)
    diffs = SG.compare(old, new, joining=True)
    for diff in diffs:
        if diff.action == "refuse":
            raise REFUSALS[diff.key](SG.merge_text(diff))
    text = SG.provenance_text(diffs)
    if text is not None:
        from ...core.mlr import mlr
        mlr.warn(text)


def _joined_records(od, nd, old_left) -> list:
    """The records of a scan both analyses hold, merged (module docstring, "The records of the
    runs"): the old d's, then the new d's it does not have (core/provenance.py join_records) --
    the new d's alone where ``old_left`` is False (none of the old voxels is in the merged d)."""
    return PV.join_records(PV.record_list(od) if old_left else [], PV.record_list(nd))


def _cv_matrix(value, field):
    """An array of d.crossValidation as an array whose second axis is the voxels' (a MAT file
    gives a 1 x 1 row -- one voxel's cvR2 -- back as a number)."""
    if value is None or _empty(value):
        return None
    a = np.asarray(value)
    if field.shape == "row":
        return a.reshape(1, -1)
    return a.reshape(-1, 1) if a.ndim < 2 else a


def _cv_part(value, field, n, lead):
    """One d's array of d.crossValidation (``field``: fields.CVField) for its ``n`` voxels: the
    array -- voxels along its second axis --, or where the d has none (or one of another
    size) the field's fill, with ``lead`` the array's other dimensions (the other d's)."""
    a = _cv_matrix(value, field)
    if a is not None and a.shape[1] == n:
        return a
    shape = (lead[0], n) + tuple(lead[1:])
    return np.full(shape, field.fill, dtype=bool if isinstance(field.fill, bool) else float)


def _joined_cv(ocv, ncv, n_new, n_old, missing):
    """A cross-validated scan's record (d.crossValidation: crossval.cv_store's) of the merged d of
    a scan both analyses hold: the new d's plan fields -- check_models refused two plans -- and
    each per-voxel array of fields.py's CV_VOXEL_FIELDS joined along its voxels' axis as the
    voxels are joined: the new voxels' columns, then those of the old voxels the new run did not
    compute (``missing``), the field's fill for the voxels of a d without it. A record only one d
    has is the base (the other's voxels filled)."""
    base = ncv if isinstance(ncv, MatStruct) else ocv
    if not isinstance(base, MatStruct):
        return ncv
    out = base.copy(deep=False)
    for field in F.CV_VOXEL_FIELDS:
        new = ncv.get(field.name) if isinstance(ncv, MatStruct) else None
        old = ocv.get(field.name) if isinstance(ocv, MatStruct) else None
        have = [a for a in (_cv_matrix(new, field), _cv_matrix(old, field)) if a is not None]
        if not have:
            continue
        lead = (have[0].shape[0],) + tuple(have[0].shape[2:])
        a_new = _cv_part(new, field, n_new, lead)
        a_old = _cv_part(old, field, n_old, lead)[:, missing]
        out[field.name] = np.concatenate([a_new, a_old], axis=1)
    return out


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
                # (MATLAB's sizes compared: an overlay of a one-slice scan installed as
                # nx x ny x 1 against its file's copy, which a MAT file gives back as nx x ny)
                old = _as_shape(old, cur.shape)
                new = _as_shape(new, cur.shape)
                if old is not None:
                    take = ~np.isnan(old) & np.isnan(cur)
                    cur[take] = old[take]
                if new is not None:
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
                for row in F.nan_joined_rows():
                    # (the port's own per-voxel rows -- hrfIndex: each voxel's library HRF;
                    # nestedStartWon: which start's end its fit kept --, joined as the params
                    # are, NaN for the voxels of a d that has none: check_models refused what
                    # cannot be joined)
                    if row in od or row in nd:
                        md[row] = np.concatenate([
                            _per_voxel(nd.get(row), new_lin.size),
                            _per_voxel(od.get(row), old_lin.size)[missing]]).reshape(1, -1)
                if SG.CV_FIELD in od or SG.CV_FIELD in nd:
                    # (a cross-validated scan's record: its per-voxel arrays joined as the voxels
                    # are, its plan the new d's -- check_models refused two plans)
                    md[SG.CV_FIELD] = _joined_cv(od.get(SG.CV_FIELD), nd.get(SG.CV_FIELD),
                                                 new_lin.size, old_lin.size, missing)
                if PV.PROVENANCE_FIELD in od or PV.PROVENANCE_FIELD in nd:
                    # (the runs' records: the file's, then the new ones it lacks -- the new ones
                    # alone where none of the file's voxels is left --, the d's last field)
                    PV.with_records(md, _joined_records(od, nd, missing.size > 0))
                _set(merged_d, s, md)
        merged_p[name] = np.asarray(scans, dtype=float).reshape(1, -1)
        merged_p.tseriesFile = cell_row(tseries)
        for f in scan_fields:
            merged_p[f] = cell_row(merged_p[f])
    return merged_p, (cell_row(merged_d) if merged_d is not None else newData)


#: snake_case name of :func:`pRFMergeParams`
prf_merge_params = pRFMergeParams
