"""The per-voxel fields of a pRF analysis, in one table (:data:`PER_VOXEL_FIELDS`): what a scan
of the analysis holds for each voxel it fitted -- pRF.m's overlays and d's rows, and the port's
own --, with the value where there is none, whether it is an overlay, how each scan's d keeps it,
how saveAnalysis' Merge joins it (merge.py pRFMergeParams) and where a fit's value comes from. The
driver (install_prf, _put_in), pRFMergeParams and pRFPlot's voxel fitted now (plot/prfplot.py)
read their fields from it; a new per-voxel field (the cross-validated mode's) is one row here.

The rows, in the order the overlays are installed (pRF.m's four, a model's own, hrfIndex last)
and d's fields are joined:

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
======================== ======= ========= ===================== ======================== =========

* **merge** -- 'overlay': pRFMergeParams' overlay rule (a scan only the old analysis had comes
  over; for a scan both had, the old values fill the new overlay's NaN voxels); 'voxels': the
  merged d holds the new voxels' values, then those of the old voxels the new run did not compute
  (MATLAB's rule for linearCoords, params and r); 'voxels, NaN': the same for a port-only row,
  NaN for the voxels of a d without it (or with a row of another length).
* **a fit's value** -- 'fit': pRFFit's fit struct's field of the same name (pool.VoxelFit's
  :attr:`VoxelField.attr`), where the fit has it; 'model': models.Model.overlay_values of the
  fit's (canonical) parameters -- rfHalfWidth the fit's std where no model is given (pRF.m's);
  None: the driver's own (linearCoords; params and r the fit's, cut to the model's parameters and
  the scan's runs).
* **which** -- the analyses that have the field: 'always' (pRF.m's), 'model' (the scans' model
  lists it in models.Model.extra_overlays: the port's 'gaussian-elliptical'), 'library' (hrfType
  'GLMsingle library'), 'nested' (fitted with the port's nested start).

**What the merge can join.** pRFMergeParams joins a scan's d by voxels in three shapes only: the
1 x voxels rows ('row': linearCoords and the port's own rows, :func:`nan_joined_rows`), params'
columns and r's rows -- each voxel's values, old and new voxels side by side. A field of
another shape -- the cross-validated mode's per-fold values (folds x voxels, or one row per
fold), its fold plan (signature.CV_FIELD: per scan, not per voxel) -- has no rule here: the
merge would keep the new d's (MATLAB's rule for d's other fields) and drop the old voxels'
values. Such a field needs a rule of its own in this table and in merge.py, which the
cross-validated mode adds with its fields. The runs' provenance records (d.mrpytoolsProvenance,
core/provenance.py) are per scan, not per voxel: merge.py joins them as lists.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

__all__ = ["VoxelField", "PER_VOXEL_FIELDS", "FIELDS", "field_of", "overlay_fields",
           "fit_values", "nan_joined_rows", "fill_value"]

_NAN = float("nan")


@dataclass(frozen=True)
class VoxelField:
    """One row of :data:`PER_VOXEL_FIELDS` (module docstring): ``name``; ``overlay`` (an image
    per scan: the voxels' values, :attr:`fill` elsewhere); ``d`` -- how each scan's d keeps it:
    'row' (1 x voxels), 'columns' (values x voxels), 'rows' (voxels x values), None (not in d);
    ``fill`` (no value: NaN); ``merge`` (pRFMergeParams' rule: 'overlay', 'voxels', 'voxels,
    NaN', or for an overlay that is also a d row 'overlay; voxels, NaN'); ``source`` -- 'fit',
    'model' or None; ``attr`` (pool.VoxelFit's attribute of a 'fit' value, or 'std' where a
    'model' value falls back to the fit's std without a model); ``which`` ('always', 'model',
    'library', 'nested'); ``matlab`` (pRF.m has it)."""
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
)

#: the rows by name
FIELDS = {f.name: f for f in PER_VOXEL_FIELDS}


def field_of(name) -> Optional[VoxelField]:
    """The row of ``name``, or None for a field the table does not have."""
    return FIELDS.get(name)


def fill_value(name) -> float:
    """The value of field ``name`` where a voxel has none (an overlay's voxels outside the
    fits): its row's ``fill``; NaN for a field the table does not have."""
    f = FIELDS.get(name)
    return _NAN if f is None else f.fill


def overlay_fields(model_overlays=(), library=False) -> tuple:
    """The names of an analysis' overlays, in install order: pRF.m's four, then those of the
    scans' model (``model_overlays``: models.Model.extra_overlays, in the table's order), then
    hrfIndex with ``library`` (hrfType 'GLMsingle library')."""
    own = set(model_overlays)
    return tuple(f.name for f in PER_VOXEL_FIELDS if f.overlay and (
        f.which == "always" or (f.which == "model" and f.name in own)
        or (f.which == "library" and library)))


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
