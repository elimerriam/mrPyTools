"""The per-voxel fields of a pRF analysis, in one table (:data:`PER_VOXEL_FIELDS`): what a scan
of the analysis holds for each voxel it fitted -- pRF.m's overlays and d's rows, and the port's
own --, with the value where there is none, whether it is an overlay, how each scan's d keeps it,
how saveAnalysis' Merge joins it (merge.py pRFMergeParams) and where a fit's value comes from. The
driver (install_prf, _put_in), pRFMergeParams and pRFPlot's voxel fitted now (plot/prfplot.py)
read their fields from it; a new per-voxel field is one row here. The cross-validated mode's
per-voxel results live in one field of each scan's d, d.crossValidation (signature.CV_FIELD): its
arrays have a table of their own, :data:`CV_VOXEL_FIELDS` (below), and its two overlays, cvR2 and
cvr, are rows of this one.

The rows, in the order the overlays are installed (pRF.m's four, a model's own, hrfIndex, the
cross-validation's) and d's fields are joined:

======================== ======= ========= ===================== ======================== =========
name                     overlay d         merge                 a fit's value            which
======================== ======= ========= ===================== ======================== =========
linearCoords             no      row       voxels                (the driver: the voxels) always
params                   no      columns   voxels                (the fit's, the model's) always
r                        no      rows      voxels                (the fit's, per run)     always
r2, polarAngle,          yes     --        overlay               the fit's                always
eccentricity
rfHalfWidth              yes     --        overlay               the model's (the std)    always
sigmaRatio, theta,       yes     --        overlay               the model's              model
radialDeviation
hrfIndex                 yes     row       overlay; voxels, NaN  the fit's                library
nestedStartWon           no      row       voxels, NaN           the fit's                nested
cvR2, cvr                yes     cv        overlay; cv voxels    the folds pooled         crossval
======================== ======= ========= ===================== ======================== =========

* **merge** -- 'overlay': pRFMergeParams' overlay rule (a scan only the old analysis had comes
  over; for a scan both had, the old values fill the new overlay's NaN voxels); 'voxels': the
  merged d holds the new voxels' values, then those of the old voxels the new run did not compute
  (MATLAB's rule for linearCoords, params and r); 'voxels, NaN': the same for a port-only row,
  NaN for the voxels of a d without it (or with a row of another length); 'cv voxels': the same
  for every array of d.crossValidation (:data:`CV_VOXEL_FIELDS`), along its voxels' axis.
* **a fit's value** -- 'fit': pRFFit's fit struct's field of the same name (pool.VoxelFit's
  :attr:`VoxelField.attr`), where the fit has it; 'model': models.Model.overlay_values of the
  fit's (canonical) parameters -- rfHalfWidth the fit's std where no model is given (pRF.m's);
  'cv': the voxel's cross-validation (crossval.combine_folds' value :attr:`VoxelField.attr`, d's
  in d.crossValidation); None: the driver's own (linearCoords; params and r the fit's, cut to
  the model's parameters and the scan's runs).
* **which** -- the analyses that have the field: 'always' (pRF.m's), 'model' (the scans' model
  lists it in models.Model.extra_overlays: the port's 'gaussian-elliptical'), 'library' (hrfType
  'GLMsingle library'), 'nested' (fitted with the port's nested start), 'crossval' (the port's
  cross-validated mode: pRFGUI's crossval).

**What the merge can join.** pRFMergeParams joins a scan's d by voxels in these shapes only: the
1 x voxels rows ('row': linearCoords and the port's own rows, :func:`nan_joined_rows`), params'
columns and r's rows -- each voxel's values, old and new voxels side by side --, and the arrays
of d.crossValidation, each along its voxels' axis (its second: :data:`CV_VOXEL_FIELDS`), its
plan fields (crossval.CV_PLAN_FIELDS: k, folds, ...) the new d's (signature.py refused two plans
before). A field of another shape has no rule here: the merge would keep the new d's (MATLAB's
rule for d's other fields) and drop the old voxels' values -- such a field needs a rule of its own
in this table and in merge.py. The runs' provenance records (d.mrpytoolsProvenance,
core/provenance.py) are per scan, not per voxel: merge.py joins them as lists.

**d.crossValidation's per-voxel arrays** (:data:`CV_VOXEL_FIELDS`; crossval.cv_store writes
them -- the driver's crossval.CVStore the same block by block --, crossval.cv_load reads them
back; n voxels in d.linearCoords' order, k folds, the scan's runs, the model's parameters):

==================== ================ ==========================================================
name                 shape            what
==================== ================ ==========================================================
cvR2, cvr            1 x n            the folds pooled (the overlays of the same names)
SSres, SStot, R2, r  runs x n         each held-out run's scores (CVFold.evaluate)
flagged              runs x n         its prediction's flag: 0 none, 1 non-finite, 2 extreme
foldParams           params x n x k   each fold's fitted parameters
foldHrfIndex         k x n            each fold's library HRF (NaN: the canonical HRF)
foldBeta, foldOffset k x n            each fold's training amplitude and offset
foldTrainR2          k x n            each fold's in-sample r2 on its training runs
foldFailed           k x n            logical: the fold's fit gave nothing (a NaN in the series)
foldNestedStartWon   k x n            the nested start's choice (NaN: none)
==================== ================ ==========================================================

Every array is merged along its second axis (the voxels: 'cv voxels' above), filled with its
:attr:`CVField.fill` for the voxels of a d without it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

__all__ = ["VoxelField", "PER_VOXEL_FIELDS", "FIELDS", "field_of", "overlay_fields",
           "fit_values", "nan_joined_rows", "fill_value", "CVField", "CV_VOXEL_FIELDS",
           "CV_FIELDS", "CV_SHAPES"]

_NAN = float("nan")


@dataclass(frozen=True)
class VoxelField:
    """One row of :data:`PER_VOXEL_FIELDS` (module docstring): ``name``; ``overlay`` (an image
    per scan: the voxels' values, :attr:`fill` elsewhere); ``d`` -- how each scan's d keeps it:
    'row' (1 x voxels), 'columns' (values x voxels), 'rows' (voxels x values), 'cv' (an array of
    d.crossValidation: :data:`CV_VOXEL_FIELDS`), None (not in d); ``fill`` (no value: NaN);
    ``merge`` (pRFMergeParams' rule: 'overlay', 'voxels', 'voxels, NaN', 'cv voxels', or for an
    overlay that is also in d 'overlay; voxels, NaN' / 'overlay; cv voxels'); ``source`` --
    'fit', 'model', 'cv' or None; ``attr`` (pool.VoxelFit's attribute of a 'fit' value,
    crossval.combine_folds' key of a 'cv' value, or 'std' where a 'model' value falls back to the
    fit's std without a model); ``which`` ('always', 'model', 'library', 'nested', 'crossval');
    ``matlab`` (pRF.m has it)."""
    name: str
    overlay: bool
    d: Optional[str]
    fill: float
    merge: str
    source: Optional[str]
    attr: Optional[str]
    which: str
    matlab: bool


#: The per-voxel fields (module docstring), in install / merge order.
PER_VOXEL_FIELDS = (
    VoxelField("linearCoords", False, "row", _NAN, "voxels", None, None, "always", True),
    VoxelField("params", False, "columns", _NAN, "voxels", None, None, "always", True),
    VoxelField("r", False, "rows", _NAN, "voxels", None, None, "always", True),
    VoxelField("r2", True, None, _NAN, "overlay", "fit", "r2", "always", True),
    VoxelField("polarAngle", True, None, _NAN, "overlay", "fit", "polar_angle", "always", True),
    VoxelField("eccentricity", True, None, _NAN, "overlay", "fit", "eccentricity", "always",
               True),
    VoxelField("rfHalfWidth", True, None, _NAN, "overlay", "model", "std", "always", True),
    VoxelField("sigmaRatio", True, None, _NAN, "overlay", "model", None, "model", False),
    VoxelField("theta", True, None, _NAN, "overlay", "model", None, "model", False),
    VoxelField("radialDeviation", True, None, _NAN, "overlay", "model", None, "model", False),
    VoxelField("hrfIndex", True, "row", _NAN, "overlay; voxels, NaN", "fit", "hrf_index",
               "library", False),
    VoxelField("nestedStartWon", False, "row", _NAN, "voxels, NaN", "fit", "nested_start_won",
               "nested", False),
    VoxelField("cvR2", True, "cv", _NAN, "overlay; cv voxels", "cv", "cvR2", "crossval", False),
    VoxelField("cvr", True, "cv", _NAN, "overlay; cv voxels", "cv", "cvr", "crossval", False),
)

#: the rows by name
FIELDS = {f.name: f for f in PER_VOXEL_FIELDS}


@dataclass(frozen=True)
class CVField:
    """One per-voxel array of a cross-validated scan's d.crossValidation
    (:data:`CV_VOXEL_FIELDS`; module docstring): ``name``; ``shape`` -- its dimensions around the
    voxels' axis, which is always its second (:data:`CV_SHAPES`): 'row' (1 x voxels), 'runs'
    (the scan's runs x voxels), 'folds' (folds x voxels), 'params' (the model's parameters x
    voxels x folds); ``fill`` -- the value of a voxel without one (NaN; False for the logical
    foldFailed); ``what``."""
    name: str
    shape: str
    fill: Any
    what: str


#: CVField.shape's values: the array's dimensions, 'n' the voxels' (always the second)
CV_SHAPES = {"row": ("1", "n"), "runs": ("runs", "n"), "folds": ("k", "n"),
             "params": ("params", "n", "k")}

#: The per-voxel arrays of d.crossValidation (module docstring), in d's order: what
#: crossval.cv_store writes and cv_load reads; merged along their voxels' axis (merge.py).
CV_VOXEL_FIELDS = (
    CVField("cvR2", "row", _NAN, "the folds pooled: 1 - sum SSres / sum SStot over every "
                                 "held-out frame (the overlay cvR2)"),
    CVField("cvr", "row", _NAN, "the held-out frames, each run demeaned, against their "
                                "predictions: their correlation (the overlay cvr)"),
    CVField("SSres", "runs", _NAN, "each held-out run's residual sum of squares"),
    CVField("SStot", "runs", _NAN, "each held-out run's sum of squares about its mean"),
    CVField("R2", "runs", _NAN, "each held-out run's 1 - SSres / SStot"),
    CVField("r", "runs", _NAN, "each held-out run's correlation of the data and the model"),
    CVField("flagged", "runs", _NAN, "each held-out run's prediction: 0 not flagged, 1 not "
                                     "finite, 2 extreme (crossval.FLAG_CODES)"),
    CVField("foldParams", "params", _NAN, "each fold's fitted parameters"),
    CVField("foldHrfIndex", "folds", _NAN, "each fold's library HRF (NaN: the canonical HRF)"),
    CVField("foldBeta", "folds", _NAN, "each fold's training amplitude"),
    CVField("foldOffset", "folds", _NAN, "each fold's training offset"),
    CVField("foldTrainR2", "folds", _NAN, "each fold's r2 on its training runs"),
    CVField("foldFailed", "folds", False, "each fold: its fit gave nothing"),
    CVField("foldNestedStartWon", "folds", _NAN, "each fold's nested start: 1 its end kept, 0 "
                                                 "the usual start's (NaN: none)"),
)

#: d.crossValidation's arrays by name
CV_FIELDS = {f.name: f for f in CV_VOXEL_FIELDS}


def field_of(name) -> Optional[VoxelField]:
    """The row of ``name``, or None for a field the table does not have."""
    return FIELDS.get(name)


def fill_value(name) -> float:
    """The value of field ``name`` where a voxel has none (an overlay's voxels outside the
    fits): its row's ``fill``; NaN for a field the table does not have."""
    f = FIELDS.get(name)
    return _NAN if f is None else f.fill


def overlay_fields(model_overlays=(), library=False, crossval=False) -> tuple:
    """The names of an analysis' overlays, in install order: pRF.m's four, then those of the
    scans' model (``model_overlays``: models.Model.extra_overlays, in the table's order), then
    hrfIndex with ``library`` (hrfType 'GLMsingle library'), then cvR2 and cvr with ``crossval``
    (the port's cross-validated mode)."""
    own = set(model_overlays)
    return tuple(f.name for f in PER_VOXEL_FIELDS if f.overlay and (
        f.which == "always" or (f.which == "model" and f.name in own)
        or (f.which == "library" and library) or (f.which == "crossval" and crossval)))


def fit_values(fit, model, names) -> dict:
    """A voxel's values of the fields ``names`` (a scan's overlays and d rows the run fills: the
    keys of the driver's ``vals``) from its fit -- ``fit`` a pool.VoxelFit --: the 'fit' rows
    from its attributes where they are not None, the 'model' rows from ``model.overlay_values``
    of its parameters and polar angle -- or, with ``model`` None, rfHalfWidth the fit's std
    (pRF.m's). The values are the fit's own objects (nothing is computed or converted)."""
    out = {}
    for f in PER_VOXEL_FIELDS:
        if f.source != "fit" or f.name not in names:
            continue
        value = getattr(fit, f.attr)
        if value is not None:
            out[f.name] = value
    if model is None:
        for f in PER_VOXEL_FIELDS:
            if f.source == "model" and f.attr is not None and f.name in names:
                out[f.name] = getattr(fit, f.attr)
    else:
        out.update(model.overlay_values(fit.params, fit.polar_angle))
    return out


def nan_joined_rows() -> tuple:
    """The d rows pRFMergeParams joins as the voxels are joined, NaN for a d without them: the
    port's own per-voxel rows (merge 'voxels, NaN'), in the table's order."""
    return tuple(f.name for f in PER_VOXEL_FIELDS
                 if f.d == "row" and f.merge.endswith("voxels, NaN"))
