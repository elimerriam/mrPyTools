"""The settings that decide whether pRF fits can be joined in one analysis -- by saveAnalysis'
Merge (merge.py pRFMergeParams), by a continued run (driver.py prepare_prf) -- or compared as two
models' fits of the same voxels (a comparison tool): read from an analysis' params and d -- or
from a run's settings -- into one record, :class:`FitSignature` (:func:`fit_signature`,
:func:`planned_signature`), and compared key by key with an explicit policy per key
(:func:`compare`). Every check of the port's own settings -- the model and its parameters, the
HRF option, the nested start, the stimulus grid, the cross-validation plan, the provenance -- is
here, with its messages (the refusals' texts as they were before 2026-12-15, word for word). And
what a pRF run's provenance record keeps (:data:`RECORDED_SETTINGS`, :func:`provenance_record`:
the settings a scan's fits used, from its pool.FitStatic).

The keys (:data:`KEYS`, :data:`POLICIES`), in the order they are compared:

=============== ======== ======================================================= ===============
key             scope    policy                                                  refusal (merge)
=============== ======== ======================================================= ===============
model           analysis equal across every scan of both analyses (a scan whose  ModelMismatch
                         d names no model agrees with any); a run's settings
                         follow the analysis' model where the rfType can fit it
                         (models.model_candidates: 'gaussian-DoG-CSS'
                         pRF_DoG_CSS or MATLAB's pRF_divNorm), else are refused
paramNames      analysis equal (the parameter names, else their count), every    ModelMismatch
                         scan
hrfType         analysis equal where both hold fits ('canonical' also without    HRFMismatch
                         the field: MATLAB's analyses)
stimGrid        scan     equal (the pixel centres, MATLAB's grid); a run's        StimGrid-
                         settings follow the analysis' grid (prefit-only fits     Mismatch
                         too)
nestedStart     scan     equal (fitted with the nested start or not); a run's     NestedStart-
                         settings follow the analysis' where their params have    Mismatch
                         no nestedStart of their own, else are refused; when
                         new fits are joined (a merge: ``joining``; a run's
                         settings) and are prefit-only, ignored; with the model
                         ignored (two models' fits compared), a difference where
                         both settings are 'auto' -- which decides by the model
                         -- is none, nor where one side's model has no nested
                         point (the circular Gaussian itself, never fitted from
                         one: models.Model.nests_gaussian)
crossValidation scan     equal: the fold plan of a cross-validated scan (d's      CrossValidation-
                         :data:`CV_FIELD`: k, folds, planVersion, fullDataFit --  Mismatch
                         its run labels are information only), None for
                         ordinary fits; a run's settings follow the analysis'
                         plan where both are cross-validated, and are refused
                         where one is and the other is not
provenance      scan     warn only: the records of the runs that fitted a        never refuses
                         scan's voxels (core/provenance.py, d's
                         mrpytoolsProvenance): ``matlab`` and every setting both
                         records have (the settings used: RECORDED_SETTINGS);
                         the port's version and commit a note
=============== ======== ======================================================= ===============

Every key but the provenance is symmetric -- ``compare(a, b)`` and ``compare(b, a)`` find the
same differences -- except where new fits are joined to old ones (a merge, ``joining=True``, or a
run's settings), whose prefit-only fits join either kind (nestedStart).

``matlab`` itself is never refused -- as before 2026-12-15, when nothing recorded it: what it
changes that an analysis records is checked by its own key (the model 'gaussian-DoG-CSS' fits, the
stimulus grid: a continued run follows them, a merge refuses them); its other effects (the models'
junk-frame rules, a prefit-only run's r2, the frame period of the current scan, ...) are not
recorded per voxel, so a difference in the records' ``matlab`` warns, as one in a setting does.
The provenance never refuses (2026-12-16): no record refuses fits made by another version, or
under a default that a later version changed; a difference in the settings used or in ``matlab``
is said once (:func:`provenance_text`), a difference only of the port's version or commit is not
(it is a note in that warning). :data:`SWITCH_POLICY` documents what each module switch of the
fits does and which the record keeps.

**Merge** (:func:`compare` of the file's analysis and the new one with ``joining=True``,
merge.check_models): the keys in :data:`KEYS`' order; the first difference that refuses raises its
exception (merge.py, a filesave.MergeRefused) with :func:`merge_text`; then the provenance's
differences are said in one warning (:func:`provenance_text`) and the merge goes on -- not where the
new analysis' records list every record of the file's scan (a continued run, which said them before
it computed: Continue below).

**Continue** (:class:`Continuation`, driver.prepare_prf): the analyses the run continues -- the
file saveAnalysis' Merge joins it with, and the view's analysis of that name -- must agree among
themselves (:func:`disagreement`; refused naming both, with :data:`SAVE_HINT`), and the run's
settings (:func:`planned_signature`) are compared with them (their first value of each key:
:func:`combine`): refused (:func:`continue_text`), followed and said, or -- the provenance --
said. The checks run where the driver has what they compare, in this order (the order before
2026-12-15; the provenance where its refusal was, the fold plan after the grid): before anything is
asked -- the fits (disagree), the HRF (disagree, settings), the model (settings: refused or
followed), the provenance (settings: said, never refused: :meth:`Continuation.provenance`, with the
record of the model followed) --; then per scan -- the grid (disagree, settings: followed) before
the stimulus is read, the fold plan (disagree, settings: followed, or refused), the parameters
(settings) after the constraint dialog, the nested start (disagree, settings) unless the run is
prefit-only.

**Two models' fits** (a comparison tool): ``compare(a, b, ignore=("model", "paramNames"))`` --
every other key must agree (a 'refuse' difference: they are not comparable), the provenance may
warn; the nested start differs only between two models that both have a nested point (a CSS
fitted with it against the circular Gaussian, which has none, is comparable: notes/08's
comparison of each model with the Gaussian).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Optional

import numpy as np

from ...core import provenance as PV
from ...core.provenance import Provenance, value_text
from ...io.matfile import MatStruct, is_empty
from ...mlab import as_cell_items

__all__ = ["KEYS", "POLICIES", "SWITCH_POLICY", "RECORDED_SETTINGS", "CV_FIELD", "CVPlan",
           "cv_plan_of", "NESTED_WON", "GRID_TEXT", "SAVE_HINT", "MERGE_UNCHANGED", "WHO_FILE",
           "WHO_NEW", "WHO_SETTINGS", "ScanSignature", "FitSignature", "Difference",
           "ProvenanceDetail", "Outcome", "Continuation", "fit_settings", "provenance_record",
           "fit_signature", "planned_signature", "combine", "compare", "disagreement",
           "merge_text", "continue_text", "disagree_text", "difference_text", "provenance_text",
           "fits_of", "first_mismatch", "describe_fits", "analysis_hrf_type",
           "nested_start_used", "stim_grid_used", "prefit_only_of", "rf_type_of"]

#: the keys, in the order :func:`compare` compares them
KEYS = ("model", "paramNames", "hrfType", "stimGrid", "nestedStart", "crossValidation",
        "provenance")
#: each key's (scope, rule) -- the module docstring's table: scope 'analysis' (every scan, or
#: the params) or 'scan' (scan by scan); rule 'follow-if-fits', 'equal', 'follow' (a run's
#: settings follow the analysis; fits already made must be equal), 'follow-unless-set' (follow
#: where the settings leave the value unset, else refuse), 'follow-same-kind' (follow where both
#: are of one kind -- two fold plans --, else refuse) or 'warn' (never refused: said)
POLICIES = {
    "model": ("analysis", "follow-if-fits"),
    "paramNames": ("analysis", "equal"),
    "hrfType": ("analysis", "equal"),
    "stimGrid": ("scan", "follow"),
    "nestedStart": ("scan", "follow-unless-set"),
    "crossValidation": ("scan", "follow-same-kind"),
    "provenance": ("scan", "warn"),
}
#: What each of the fits' module switches (pool.FIT_SWITCHES, named module.NAME) does -- the
#: documentation of the provenance record (:data:`RECORDED_SETTINGS`); no class refuses anything
#: (2026-12-16). 'numbers': it changes the fits' numbers and nothing else records it (the lean
#: objective, the precision of levenberg-marquardt's model, lsqnonlin's quad1d, pRF_DoG_CSS's
#: power): the record keeps its value in effect where it acts, and a difference warns. 'rounding':
#: it changes them at rounding level (fit.PREFIT_BATCH: batches of 7 to 100000 grid points gave
#: bit-identical prefits on the test session, batches of one differed by 9e-8 -- the matrix
#: products round differently --; lean.MARGIN and lean.GIVE_UP_AFTER decide where the lean
#: objective hands an evaluation to getModelResidual, whose value agrees with the lean one to
#: rounding): kept and compared as 'numbers'. 'keyed': what it changes has a key of its own (the
#: model, the stimulus grid): not in the record. 'inert': it cannot change the analysis' numbers
#: (optim.LSQNONLIN_ALGORITHM: lsqnonlin ports one algorithm -- a lower-case value only renames
#: its output's 'algorithm', any other makes every call raise --; the interrogator's prefit reuse,
#: which the driver never reads; the size of a cache of exactly recomputable constants): not in
#: the record. tests/test_prf_signature.py checks that every switch of pool.FIT_SWITCHES has an
#: entry and that the record keeps exactly the 'numbers' and 'rounding' ones.
SWITCH_POLICY = {
    "optim.MATLAB_QUAD1D": "numbers",
    "optim.LSQNONLIN_ALGORITHM": "inert",
    "fit.LEAN_OBJECTIVE": "numbers",
    "fit.MATLAB_LM_SINGLE": "numbers",
    "fit.MATLAB_INTERROGATOR_PREFIT": "inert",
    "fit.PREFIT_BATCH": "rounding",
    "models.DOG_CSS_MODEL": "keyed",
    "models.DOG_CSS_LITERAL_POWER": "numbers",
    "lean.MARGIN": "rounding",
    "lean.GIVE_UP_AFTER": "rounding",
    "lean.CACHE_ENTRIES": "inert",
    "stimulus.MATLAB_STIM_COORDINATES": "keyed",
}
#: The settings a pRF run's provenance record keeps for a scan (:func:`fit_settings`), in the
#: record's order: (switch, record field -- the switch's name with its first '.' as '_' --, where
#: it acts and what its value says). Each is the value in effect for the scan's fits, from its
#: pool.FitStatic (its resolved choices and its snapshot), present only where it acts -- an absent
#: field: the setting did not act on those fits. ``matlab=True`` gives MATLAB's precision, quad1d
#: and power whatever their switches say: the fields say what the fits used.
RECORDED_SETTINGS = (
    ("fit.LEAN_OBJECTIVE", "fit_LEAN_OBJECTIVE",
     "fits that are not prefit-only: the lean objective (True) or getModelResidual at every "
     "evaluation (False)"),
    ("lean.MARGIN", "lean_MARGIN", "with the lean objective: its margin"),
    ("lean.GIVE_UP_AFTER", "lean_GIVE_UP_AFTER",
     "with the lean objective: the fallbacks in a row after which it gives up"),
    ("fit.MATLAB_LM_SINGLE", "fit_MATLAB_LM_SINGLE",
     "levenberg-marquardt: its model in single precision (True: MATLAB's) or double (False)"),
    ("optim.MATLAB_QUAD1D", "optim_MATLAB_QUAD1D",
     "levenberg-marquardt fits that are not prefit-only: lsqnonlin's quad1d with MATLAB's "
     "sign(0) (True) or the port's reflected step (False)"),
    ("models.DOG_CSS_LITERAL_POWER", "models_DOG_CSS_LITERAL_POWER",
     "pRF_DoG_CSS: its power as the file writes it (True) or sign-preserving (False)"),
    ("fit.PREFIT_BATCH", "fit_PREFIT_BATCH", "every run: the prefit's grid points at a time"),
)
#: The field of a scan's d holding the fold plan of a cross-validated fit (the driver's
#: cross-validated mode: crossval.cv_store's record, whose layout crossval.py's docstring prints):
#: a struct with ``k`` -- the number of folds --, ``folds`` -- a cell of rows of run numbers, the
#: runs each fold holds out --, ``planVersion`` -- the version of the plan's rules --,
#: ``fullDataFit`` -- a logical: the scan's d also holds the fit of all runs -- and ``labels`` --
#: a cell of texts, each run's stimulus label, information only: a label corrected later does not
#: make another plan --, then ``runType``, ``foldOfRun`` and the voxels' results (fields.py
#: CV_VOXEL_FIELDS), which are not compared; absent (or empty) for ordinary fits.
CV_FIELD = "crossValidation"
#: the field of a scan's d whose presence says that its voxels were fitted with the port's own
#: nested start (driver.py: 1 where the nested start's end was kept, 0 the usual start's, NaN
#: no fit)
NESTED_WON = "nestedStartWon"
#: how messages name the two stimulus grids (:func:`stim_grid_used`'s values)
GRID_TEXT = {"pixel centres": "the stimulus' pixel centres (mrPyTools' default)",
             "matlab": "MATLAB's stimulus grid (x / y from edge to edge: N/(N-1) stretched)"}
#: what a refused continued run whose two analyses (the view's, its file) disagree adds
SAVE_HINT = (" (Save the view's analysis under another name -- File > Analysis > Save -- or load "
             "the file's, and continue that one.)")
#: how a refused merge ends
MERGE_UNCHANGED = (" The file is unchanged; the new analysis stays in the view (File > Analysis "
                   "> Save can save it under another name).")
#: how a merge names its two analyses (:func:`fit_signature`'s ``who``)
WHO_FILE = "the analysis in the file"
WHO_NEW = "this analysis"
#: how a continued run names its settings
WHO_SETTINGS = "these settings"

_HOW = {True: "with", False: "without"}
_FITS_KEYS = ("model", "paramNames")
#: what the provenance's warnings say of the records (core/provenance.py)
_RECORDS_TEXT = ("d.%s of each scan lists the runs that fitted its voxels and how"
                 % PV.PROVENANCE_FIELD)
#: the record's fields by switch name and back (:data:`RECORDED_SETTINGS`)
_SWITCH_OF_FIELD = {f: s for s, f, _w in RECORDED_SETTINGS}


# ==============================================================================================
# reading an analysis
# ==============================================================================================
def _iscell(x) -> bool:
    return isinstance(x, (list, tuple)) or (isinstance(x, np.ndarray) and x.dtype == object)


def _items(x) -> list:
    if x is None or (not _iscell(x) and is_empty(x)):
        return []
    return list(as_cell_items(x))


def _empty(x) -> bool:
    return x is None or is_empty(x)


def _fit_struct(params):
    """``params.pRFFit`` (the first element of a struct array), or None."""
    fit = params.get("pRFFit") if isinstance(params, MatStruct) else None
    if fit is not None and not isinstance(fit, MatStruct):
        items = _items(fit)
        fit = items[0] if items else None
    return fit if isinstance(fit, MatStruct) else None


def rf_type_of(params) -> str:
    """A pRF analysis' rfType (its pRFFit's; 'gaussian' without one)."""
    fit = _fit_struct(params)
    rf = fit.get("rfType") if isinstance(fit, MatStruct) else None
    return "gaussian" if rf is None or _empty(rf) else str(rf)


def prefit_only_of(params) -> bool:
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


def _nested_setting(params):
    """(the params' nestedStart -- 'auto' also without one, the stored value's repr when it is
    none of the three --, whether the params have one of their own)."""
    from .fit import nested_start_setting
    fit = _fit_struct(params)
    given = fit is not None and fit.get("nestedStart") is not None and \
        not _empty(fit.get("nestedStart"))
    try:
        return nested_start_setting(fit if fit is not None else MatStruct()), given
    except ValueError:
        return repr(fit.get("nestedStart")), given


def _scan_fits(rf_type, d):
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


def _holds_fits(d) -> bool:
    if not isinstance(d, MatStruct):
        return False
    return not (_empty(d.get("params")) and not isinstance(d.get("paramsInfo"), MatStruct))


def nested_start_used(d):
    """Whether one scan's ``d`` holds fits made with the port's nested start (it has
    :data:`NESTED_WON`), None when it holds no fits."""
    if not _holds_fits(d):
        return None
    return NESTED_WON in d


def stim_grid_used(d):
    """The stimulus grid one scan's ``d`` holds fits on -- stimulus.stim_coordinates of its
    d.stim's first struct: 'pixel centres' (the port's default since 2026-12-08: x / y at the
    centres of the drawn pixels) or 'matlab' (MATLAB's grid: MATLAB's analyses, the port's before,
    ``matlab=True``'s) --; None when it holds no fits or no stimulus."""
    from .stimulus import stim_coordinates
    if not _holds_fits(d):
        return None
    stims = _items(d.get("stim"))
    if not stims or not isinstance(stims[0], (MatStruct, dict)):
        return None
    return stim_coordinates(stims[0])


@dataclass(frozen=True)
class CVPlan:
    """A scan's fold plan (d's :data:`CV_FIELD`): ``k``, ``folds`` (per fold the run numbers it
    holds out), ``version`` (planVersion: the version of the plan's rules), ``full_fit``
    (fullDataFit: the d also holds the fit of all runs) -- what two plans must share --, and
    ``labels`` (each run's stimulus label: information only, not compared); ``raw``: a value that
    is no such struct, as text (compared as it is)."""
    k: Optional[int]
    folds: tuple = ()
    labels: tuple = field(default=(), compare=False)
    version: Optional[float] = None
    full_fit: Optional[bool] = None
    raw: str = ""

    def text(self) -> str:
        """'cross-validated fits (4 folds holding out runs [1 5], [2 6], [3 7], [4 8]; plan
        version 1; with the fit of all runs; run labels ...)' -- '(4 folds; ...)' for a plan
        whose folds are not known yet (a run's settings before the runs' labels are read)."""
        if self.raw:
            return "cross-validated fits (fold plan %s)" % self.raw
        folds = ", ".join("[%s]" % " ".join(str(r) for r in f) for f in self.folds)
        held = " holding out runs %s" % folds if self.folds else ""
        version = "" if self.version is None else "; plan version %s" % value_text(self.version)
        full = "" if self.full_fit is None else "; %s the fit of all runs" % _HOW[self.full_fit]
        labels = "; run labels %s" % ", ".join(self.labels) if self.labels else ""
        return "cross-validated fits (%s folds%s%s%s%s)" % (
            "?" if self.k is None else self.k, held, version, full, labels)


def _plan_text(plan) -> str:
    return "fits without cross-validation" if plan is None else plan.text()


def _int_or_none(x):
    try:
        a = np.ravel(np.asarray(x, dtype=float))
    except (TypeError, ValueError):
        return None
    return int(a[0]) if a.size and np.isfinite(a[0]) and a[0] == int(a[0]) else None


def _float_or_none(x):
    try:
        a = np.ravel(np.asarray(x, dtype=float))
    except (TypeError, ValueError):
        return None
    return float(a[0]) if a.size and np.isfinite(a[0]) else None


def cv_plan_of(d):
    """The fold plan of one scan's ``d`` (:class:`CVPlan`), or None: ordinary fits (no
    :data:`CV_FIELD`, or an empty one)."""
    value = d.get(CV_FIELD) if isinstance(d, MatStruct) else None
    if value is None or (not isinstance(value, MatStruct) and _empty(value)):
        return None
    if not isinstance(value, MatStruct):
        return CVPlan(None, raw=repr(value)[:200])
    try:
        folds = tuple(tuple(int(r) for r in np.ravel(np.asarray(f, dtype=float)))
                      for f in _items(value.get("folds")))
        labels = tuple(str(s) for s in _items(value.get("labels")))
    except (TypeError, ValueError):
        return CVPlan(None, raw=repr(value)[:200])
    full = value.get("fullDataFit")
    full = None if full is None or _empty(full) else bool(np.all(np.asarray(full) != 0))
    return CVPlan(_int_or_none(value.get("k")), folds, labels,
                  _float_or_none(value.get("planVersion")), full)


# ----------------------------------------------------------------------------------- the fits
def fits_of(who, params, data) -> list:
    """The fits an analysis holds, one entry per scan of its ``data`` (its d cell) that holds
    any: ``(who, scan, rfType, (model file or None, parameter names, number of parameters or
    None))`` -- ``who`` names the analysis in messages (:func:`describe_fits`)."""
    rf = rf_type_of(params)
    out = []
    for s, d in enumerate(_items(data), start=1):
        f = _scan_fits(rf, d)
        if f is not None:
            out.append((who, s, rf, f))
    return out


def _differ(a, b, keys=_FITS_KEYS) -> bool:
    """Two fits (model, names, n) differ: in the model where both name one ('model' in
    ``keys``), in the parameter names where both have them or their count where both know it
    ('paramNames')."""
    (ma, na, ka), (mb, nb, kb) = a, b
    return (("model" in keys and ma is not None and mb is not None and ma != mb)
            or ("paramNames" in keys and ((na and nb and na != nb)
                                          or (ka is not None and kb is not None and ka != kb))))


def first_mismatch(seen, keys=_FITS_KEYS):
    """The first two entries of ``seen`` (:func:`fits_of`'s) whose fits are of different models
    or parameter sets -- every pair compared: an entry that names neither its model nor its
    parameters agrees with any -- or None when they all agree (``keys``: what is compared,
    'model' and / or 'paramNames')."""
    for k, a in enumerate(seen):
        for b in seen[k + 1:]:
            if _differ(a[3], b[3], keys):
                return a, b
    return None


def describe_fits(x) -> str:
    """'fits of pRF_divNorm.m (rfType 'gaussian-DoG-CSS', scan 1: x y centerWidth ...)' for an
    entry of :func:`fits_of`."""
    _who, scan, rf, (model, names, n) = x
    model_text = (model + ".m") if model is not None else "an unknown model"
    detail = " ".join(names) if names else ("%i parameters" % n if n is not None else "")
    return "fits of %s (rfType '%s', scan %i: %s)" % (model_text, rf, scan, detail)


# ==============================================================================================
# the provenance record of a pRF run (core/provenance.py)
# ==============================================================================================
def _snapshot(static) -> dict:
    """A pool.FitStatic's switch snapshot by switch name relative to analysis/prf
    ('fit.PREFIT_BATCH'); a switch the snapshot lacks (a record made with a partial one) as the
    module holds it now."""
    from . import pool
    prefix = __package__ + "."
    snap = {(k[len(prefix):] if k.startswith(prefix) else k): v
            for k, v in dict(getattr(static, "switches", None) or {}).items()}
    for k, v in pool.switch_snapshot().items():
        snap.setdefault(k[len(prefix):] if k.startswith(prefix) else k, v)
    return snap


def fit_settings(static) -> list:
    """The settings a scan's fits used -- ``[(record field, value), ...]`` in
    :data:`RECORDED_SETTINGS`' order, each only where it acts -- from the scan's pool.FitStatic
    ``static``: its resolved choices (``lean``, ``double``, ``literal_power``, ``matlab``, the
    model) and its switch snapshot (taken when the fits started; pool.RESOLVED_SWITCHES hold the
    choices), never the module switches at the time of asking."""
    from . import fit as FIT
    from . import models as M
    snap = _snapshot(static)
    ftp = static.fit_type_params if static.fit_type_params is not None else MatStruct()
    lm = FIT.fit_algorithm(ftp) == "levenberg-marquardt"
    fits = not static.prefit_only
    matlab = bool(static.matlab)
    model = static.model
    if model is None or _empty(model):
        rf = ftp.get("rfType") if hasattr(ftp, "get") else None
        model = M.prf_model_name("gaussian" if rf is None or _empty(rf) else str(rf), matlab)
    values = {}
    if fits:
        values["fit.LEAN_OBJECTIVE"] = bool(static.lean)
        if static.lean:
            values["lean.MARGIN"] = snap["lean.MARGIN"]
            values["lean.GIVE_UP_AFTER"] = snap["lean.GIVE_UP_AFTER"]
    if lm:
        values["fit.MATLAB_LM_SINGLE"] = not bool(static.double)
        if fits:
            values["optim.MATLAB_QUAD1D"] = matlab or bool(snap["optim.MATLAB_QUAD1D"])
    if str(model) == "pRF_DoG_CSS":
        values["models.DOG_CSS_LITERAL_POWER"] = matlab or bool(static.literal_power)
    values["fit.PREFIT_BATCH"] = snap["fit.PREFIT_BATCH"]
    return [(f, values[s]) for s, f, _w in RECORDED_SETTINGS if s in values]


def provenance_record(static) -> MatStruct:
    """The provenance record of a run's fits of one scan (core/provenance.py
    provenance_record: the port's version and commit, ``matlab``, then :func:`fit_settings`) --
    from the scan's pool.FitStatic ``static``: the one the driver's fits used (installed in the
    scan's d), or the one prepare builds as the scan will (a continued run's record, compared
    before anything is computed). The one function for both."""
    return PV.provenance_record(matlab=bool(static.matlab), settings=fit_settings(static))


def _setting_text(name) -> str:
    """How messages name a record's field: its switch (fit.LEAN_OBJECTIVE) where it is one of
    :data:`RECORDED_SETTINGS`, else as the record names it."""
    return _SWITCH_OF_FIELD.get(name, name)


# ==============================================================================================
# the signature
# ==============================================================================================
@dataclass(frozen=True)
class ScanSignature:
    """One scan's per-scan keys: ``stim_grid`` (:func:`stim_grid_used`), ``nested_start``
    (:func:`nested_start_used`), ``cross_validation`` (:func:`cv_plan_of`) -- None where the
    scan's d does not tell (or, for the plan, ordinary fits) --, ``provenance`` (the records of
    the runs that fitted its voxels, oldest first: core.provenance.Provenance s; () without any)
    and ``records`` (the same records as the d keeps them, MatStructs: not compared)."""
    scan: int
    stim_grid: Optional[str] = None
    nested_start: Optional[bool] = None
    cross_validation: Optional[CVPlan] = None
    provenance: tuple = ()
    records: tuple = field(default=(), compare=False, repr=False)


@dataclass(frozen=True)
class FitSignature:
    """What decides whether fits are compatible (module docstring): of an analysis
    (:func:`fit_signature`; ``planned`` False) or of a run's settings (:func:`planned_signature`,
    a continued run's: ``planned`` True -- the follow policies apply). ``who`` names it in
    messages; ``fits`` -- :func:`fits_of`'s entries, every scan that holds fits; ``scans`` --
    the per-scan keys of those scans; ``rf_type``, ``hrf_type``, ``nested_setting`` (the
    params' nestedStart, 'auto' without one), ``nested_given`` (the params have one of their
    own), ``prefit_only``; a planned run's ``model`` (the model file its settings fit),
    ``nested_text`` (how the messages name its nestedStart) and ``provenance`` (the record its
    fits will have, a core.provenance.Provenance, for every scan; an analysis' records are its
    scans')."""
    who: str
    rf_type: str
    hrf_type: str
    nested_setting: str
    nested_given: bool
    prefit_only: bool
    fits: tuple = ()
    scans: tuple = ()
    provenance: Optional[Provenance] = None
    planned: bool = False
    model: Optional[str] = None
    nested_text: str = ""

    @property
    def holds_fits(self) -> bool:
        """It holds fits (a planned run will)."""
        return self.planned or bool(self.fits)

    def scan(self, s) -> Optional[ScanSignature]:
        """The per-scan keys of scan ``s``, or None (no fits there)."""
        for x in self.scans:
            if x.scan == int(s):
                return x
        return None

    def with_scan(self, scan, *, fits=None, **values) -> "FitSignature":
        """A planned run's signature for one scan: its fits entry (``fits``: (who, scan,
        rfType, (model, names, n))) and per-scan values (stim_grid, nested_start,
        cross_validation) -- the rest unset."""
        return replace(self, fits=() if fits is None else (fits,),
                       scans=(ScanSignature(int(scan), **values),))


def fit_signature(params, d, *, who="") -> FitSignature:
    """The signature of an analysis: its ``params`` and its d cell ``d`` (a single d is its
    scan 1's); ``who`` names it in messages. A params record (2026-12-15's) is not read: the
    records are the scans'."""
    rf = rf_type_of(params)
    setting, given = _nested_setting(params)
    cells = [d] if isinstance(d, MatStruct) else _items(d)
    fits, scans = [], []
    for s, ds in enumerate(cells, start=1):
        f = _scan_fits(rf, ds)
        if f is None:
            continue
        fits.append((who, s, rf, f))
        records = tuple(PV.record_list(ds))
        scans.append(ScanSignature(s, stim_grid_used(ds), nested_start_used(ds), cv_plan_of(ds),
                                   tuple(PV.read_record(r) for r in records), records))
    return FitSignature(who=who, rf_type=rf, hrf_type=analysis_hrf_type(params),
                        nested_setting=setting, nested_given=given,
                        prefit_only=prefit_only_of(params), fits=tuple(fits), scans=tuple(scans))


def planned_signature(*, rf_type, hrf_type, model, nested_setting, nested_given, nested_text,
                      prefit_only, provenance=None, who=WHO_SETTINGS) -> FitSignature:
    """The signature of a continued run's settings (the driver reads each value its own way):
    its rfType, hrfType, the model file it fits (models.prf_model_name), its nestedStart (the
    setting, whether its params give one, how messages name it), prefitOnly and -- optionally --
    the record its fits will have (a core.provenance.Provenance or its MatStruct; a continued
    run gives it to :meth:`Continuation.provenance` once the model is known); the per-scan values
    come scan by scan (:meth:`FitSignature.with_scan`)."""
    if isinstance(provenance, MatStruct):
        provenance = PV.read_record(provenance)
    return FitSignature(who=who, rf_type=str(rf_type), hrf_type=str(hrf_type),
                        nested_setting=str(nested_setting), nested_given=bool(nested_given),
                        prefit_only=bool(prefit_only), provenance=provenance, planned=True,
                        model=model, nested_text=str(nested_text))


def combine(olds) -> Optional[FitSignature]:
    """The analyses a continued run concerns (its file, the view's: in that order), as one: their
    fits one after the other, the HRF setting of the first that holds fits, and each scan's
    per-scan keys from the analyses that hold fits of that scan -- its grid and nested start the
    first value of them, its fold plan and its records the first such analysis' (one source for a
    scan's records: the analysis the run continues, whose records a continued run's d lists before
    its own: Continuation.records). None for no analyses."""
    olds = list(olds)
    if not olds:
        return None
    holding = [o for o in olds if o.fits]
    first = holding[0] if holding else olds[0]
    numbers = sorted({x.scan for o in olds for x in o.scans})
    scans = []
    for s in numbers:
        have = [o.scan(s) for o in olds if o.scan(s) is not None]
        scans.append(ScanSignature(
            s, next((x.stim_grid for x in have if x.stim_grid is not None), None),
            next((x.nested_start for x in have if x.nested_start is not None), None),
            have[0].cross_validation, have[0].provenance, have[0].records))
    return replace(olds[0], hrf_type=first.hrf_type, fits=tuple(e for o in olds for e in o.fits),
                   scans=tuple(scans))


# ==============================================================================================
# comparing
# ==============================================================================================
@dataclass(frozen=True)
class Difference:
    """One difference :func:`compare` found: ``key``, ``action`` ('refuse', 'follow' -- a planned
    run takes the old value: ``old`` -- or 'warn'), the ``old`` and ``new`` values (the fits'
    entries for model / paramNames; a planned run's model file for 'model'; the scan's records,
    Provenance tuples, for the provenance), the ``scan`` of a per-scan key, who has each, and a
    ``detail`` (the planned run's rfType for 'model', its nestedStart's text for 'nestedStart', a
    :class:`ProvenanceDetail` for the provenance)."""
    key: str
    action: str
    old: Any
    new: Any
    scan: Optional[int] = None
    old_who: str = ""
    new_who: str = ""
    detail: Any = None


@dataclass(frozen=True)
class ProvenanceDetail:
    """How one scan's records differ (:func:`compare`): ``made`` -- ``matlab`` and the settings
    used (core.provenance.differences' first part) --, ``notes`` -- the record's version, the
    software, the port's version, the commit --, each a tuple of (name, old value, new value);
    ``continued`` -- the new records list every old one (a continued run's d: its run said the
    differences before computing, so its merge does not say them again)."""
    made: tuple = ()
    notes: tuple = ()
    continued: bool = False


def _common_scans(old, new, scans):
    wanted = None if scans is None else {int(s) for s in scans}
    out = []
    for x in old.scans:
        if wanted is not None and x.scan not in wanted:
            continue
        y = new.scan(x.scan)
        if y is not None:
            out.append((x, y))
    return out


def _records_detail(old, new, planned=False) -> Optional[ProvenanceDetail]:
    """How the records ``new`` differ from one scan's records ``old`` (Provenance tuples): a
    planned run's record compared with each old one; an analysis' records that the old ones do
    not list -- the runs the merge would add -- with each old one. None where either has none or
    nothing differs."""
    if not old or not new:
        return None
    if planned:
        fresh, continued = list(new), False
    else:
        fresh = [r for r in new if r not in old]
        continued = all(r in new for r in old)
    made, notes = [], []
    for a in old:
        for b in fresh:
            m, n = PV.differences(a, b)
            made.extend(x for x in m if x not in made)
            notes.extend(x for x in n if x not in notes)
    if not made and not notes:
        return None
    return ProvenanceDetail(tuple(made), tuple(notes), continued)


def compare(old, new, *, ignore=(), keys=None, scans=None, joining=False) -> list:
    """The differences between ``old`` and ``new`` (:class:`FitSignature`), key by key in the
    order of :data:`KEYS`, each with its policy's action (module docstring): ``new`` an
    analysis (a merge, the analyses a continued run concerns, two models' fits) -- every
    difference refuses but the provenance's, which warn --, or a run's planned settings
    (``new.planned``: a continued run) -- the follow policies give 'follow'. ``joining``: ``new``'s
    fits are joined to ``old``'s (a merge: prefit-only new fits join either kind of nested start,
    pRFMergeParams' rule); without it -- the analyses a continued run concerns, two models' fits
    -- every key but the provenance is symmetric. ``ignore``: keys left out (two models' fits:
    ``("model", "paramNames")``); ``keys``: only these; ``scans``: the per-scan keys of these
    scans only. Returns a list of :class:`Difference` (empty: they agree)."""
    active = [k for k in KEYS if k not in ignore and (keys is None or k in keys)]
    out = []
    fits_keys = tuple(k for k in _FITS_KEYS if k in active)
    if fits_keys:
        out.extend(_fits_differences(old, new, fits_keys))
    if "hrfType" in active and old.holds_fits and new.holds_fits and \
            old.hrf_type != new.hrf_type:
        out.append(Difference("hrfType", "refuse", old.hrf_type, new.hrf_type,
                              old_who=old.who, new_who=new.who))
    if "stimGrid" in active:
        for x, y in _common_scans(old, new, scans):
            if x.stim_grid is not None and y.stim_grid is not None and x.stim_grid != y.stim_grid:
                out.append(Difference("stimGrid", "follow" if new.planned else "refuse",
                                      x.stim_grid, y.stim_grid, x.scan, old.who, new.who))
    # (prefit-only fits joined to others -- a merge's new analysis, a continued run -- join either
    # kind: no nonlinear fit, which the nested start is a start of; between analyses that are
    # not joined -- the view's and its file, two models' fits -- both are compared alike)
    if "nestedStart" in active and not (new.prefit_only and (joining or new.planned)):
        for x, y in _common_scans(old, new, scans):
            if x.nested_start is None or y.nested_start is None or \
                    x.nested_start == y.nested_start:
                continue
            if new.planned:
                action = "refuse" if new.nested_given else "follow"
            elif "model" in ignore and (old.nested_setting == new.nested_setting == "auto"
                                        or not _can_nest(old, x.scan)
                                        or not _can_nest(new, x.scan)):
                # (two models' fits: 'auto' decides by the model; a model without a nested point
                # -- the circular Gaussian itself -- is never fitted from one, whatever the
                # setting)
                continue
            else:
                action = "refuse"
            out.append(Difference("nestedStart", action, x.nested_start, y.nested_start, x.scan,
                                  old.who, new.who, new.nested_text))
    if "crossValidation" in active:
        for x, y in _common_scans(old, new, scans):
            a, b = x.cross_validation, y.cross_validation
            if a == b:
                continue
            # (a run's settings take the analysis' plan where both are cross-validated)
            action = "follow" if new.planned and a is not None and b is not None else "refuse"
            out.append(Difference("crossValidation", action, a, b, x.scan, old.who, new.who))
    if "provenance" in active:
        wanted = None if scans is None else {int(s) for s in scans}
        for x in old.scans:
            if wanted is not None and x.scan not in wanted:
                continue
            if new.planned:
                theirs = () if new.provenance is None else (new.provenance,)
            else:
                y = new.scan(x.scan)
                if y is None:
                    continue
                theirs = y.provenance
            detail = _records_detail(x.provenance, theirs, new.planned)
            if detail is not None:
                out.append(Difference("provenance", "warn", x.provenance, theirs, x.scan,
                                      old.who, new.who, detail))
    return out


def _can_nest(sig, scan) -> bool:
    """Whether the model of ``sig``'s fits of scan ``scan`` (its fits entry; a planned run's
    model) has a nested point (models.Model.nests_gaussian) -- False for the circular Gaussian
    itself, which is never fitted from one --; True where the model is not known (compared as
    before)."""
    from .models import model_by_name
    model = next((e[3][0] for e in sig.fits if e[1] == int(scan)), None)
    if model is None and sig.planned:
        model = sig.model
    if model is None:
        return True
    try:
        return bool(model_by_name(str(model)).nests_gaussian)
    except KeyError:
        return True


def _fits_differences(old, new, fits_keys) -> list:
    """compare's 'model' and 'paramNames': a planned run's model followed or refused (its
    rfType's candidates), else the first two fits of both that differ -- every pair, within
    each analysis too (one analysis, one model)."""
    from .models import model_candidates
    out = []
    if new.planned and "model" in fits_keys:
        known = next((e for e in old.fits if e[3][0] is not None), None)
        if known is not None:
            model = known[3][0]
            if model not in model_candidates(new.rf_type):
                out.append(Difference("model", "refuse", known, new.model, None, known[0],
                                      new.who, new.rf_type))
            elif model != new.model:
                out.append(Difference("model", "follow", known, new.model, None, known[0],
                                      new.who, new.rf_type))
        fits_keys = tuple(k for k in fits_keys if k != "model")
        if not fits_keys:
            return out
    pair = first_mismatch(list(old.fits) + list(new.fits), fits_keys)
    if pair is not None:
        a, b = pair
        key = "model" if ("model" in fits_keys and a[3][0] is not None and b[3][0] is not None
                          and a[3][0] != b[3][0]) else "paramNames"
        out.append(Difference(key, "refuse", a, b, None, a[0], b[0]))
    return out


def disagreement(olds, key, scan=None) -> Optional[Difference]:
    """The first refusing difference of ``key`` among the analyses a continued run concerns
    (``olds``: its file's, the view's): for the fits ('model' / 'paramNames') every fits of all
    of them against each other, for the other keys each one against the next (a per-scan key in
    ``scan`` only), alike in both directions (neither is joined to the other); None when they
    agree (always for the provenance, which never refuses)."""
    olds = list(olds)
    if key in _FITS_KEYS:
        pair = first_mismatch([e for o in olds for e in o.fits])
        if pair is None:
            return None
        a, b = pair
        k = "model" if (a[3][0] is not None and b[3][0] is not None and a[3][0] != b[3][0]) \
            else "paramNames"
        return Difference(k, "refuse", a, b, None, a[0], b[0])
    for a, b in zip(olds, olds[1:]):
        for d in compare(a, b, keys=(key,), scans=None if scan is None else (scan,)):
            if d.action == "refuse":
                return d
    return None


# ==============================================================================================
# the messages
# ==============================================================================================
def _values_text(values) -> str:
    """'True' or 'True or False' (distinct values in their order)."""
    return " or ".join(value_text(v) for v in values)


def _grouped(items):
    """(name, old values, new values) of ``items`` ((name, old, new) triples) by name, in the
    order the names come, the values distinct in theirs."""
    groups = {}
    for name, a, b in items:
        olds, news = groups.setdefault(name, ([], []))
        if (a,) not in [(x,) for x in olds]:
            olds.append(a)
        if (b,) not in [(x,) for x in news]:
            news.append(b)
    return [(name, olds, news) for name, (olds, news) in groups.items()]


def _settings_text(groups, which) -> str:
    """'fit.LEAN_OBJECTIVE True, matlab False' -- the old (``which`` 1) or new (2) values."""
    return ", ".join("%s %s" % (_setting_text(g[0]), _values_text(g[which])) for g in groups)


def _notes_text(groups) -> str:
    """'version '0.0.1' / '0.0.2', commit '0123...' / '' -- old / new."""
    return ", ".join("%s %s / %s" % (name, _values_text(olds), _values_text(news))
                     for name, olds, news in groups)


def _scans_text(scans) -> str:
    scans = sorted(set(int(s) for s in scans))
    if len(scans) == 1:
        return "scan %i" % scans[0]
    return "scans %s and %i" % (", ".join(str(s) for s in scans[:-1]), scans[-1])


def provenance_text(diffs, name=None) -> Optional[str]:
    """The one warning a merge -- or, with ``name`` (the analysis), a continued run -- says for
    the provenance differences among ``diffs`` (:func:`compare`'s, of any keys): those of the
    settings used or of ``matlab`` -- not where only the port's version or commit differ, which
    the warning notes where it is said --, for a merge not those of a continued run's records
    (:class:`ProvenanceDetail` continued). None when there is nothing to say."""
    said = [d for d in diffs if d.key == "provenance" and d.detail is not None and d.detail.made
            and (name is not None or not d.detail.continued)]
    if not said:
        return None
    made = _grouped(x for d in said for x in d.detail.made)
    notes = _grouped(x for d in said for x in d.detail.notes)
    also = " (also different: %s)" % _notes_text(notes) if notes else ""
    where = _scans_text(d.scan for d in said)
    if name is not None:
        return ("(pRF) Continuing analysis '%s': the voxels of its %s were fitted with %s and "
                "this run fits with %s -- the analysis will hold fits made both ways (%s)%s"
                % (name, where, _settings_text(made, 1), _settings_text(made, 2),
                   _RECORDS_TEXT, also))
    first = said[0]
    return ("(pRFMergeParams) Merging fits made differently: for %s %s holds fits made with %s, "
            "%s fits made with %s. The merged analysis holds both (%s)%s"
            % (where, first.old_who, _settings_text(made, 1), first.new_who,
               _settings_text(made, 2), _RECORDS_TEXT, also))


def _fits_merge_text(a, b) -> str:
    text = ("(pRFMergeParams) Not merged: %s holds %s, %s holds %s -- one analysis cannot hold "
            "the fits of two models." % (a[0], describe_fits(a), b[0], describe_fits(b)))
    if {a[3][0], b[3][0]} == {"pRF_divNorm", "pRF_DoG_CSS"}:
        text += (" (MATLAB's pRFv2 fits the divNorm model for 'gaussian-DoG-CSS'; "
                 "models.DOG_CSS_MODEL = 'pRF_divNorm' fits it here too.)")
    if {a[3][0], b[3][0]} == {"pRF_divNorm", "pRF_divNormNeural"}:
        text += (" ('divNorm' and mrPyTools' 'divNorm-neural' have the same parameters, but "
                 "'divNorm' convolves the drives with the HRF before it divides them and "
                 "'divNorm-neural' after: two models.)")
    return text + MERGE_UNCHANGED


def merge_text(diff) -> str:
    """What saveAnalysis' Merge says for ``diff`` (a refusal: pRFMergeParams' exception's
    message; the provenance's warning: :func:`provenance_text` of it alone)."""
    k = diff.key
    if k in _FITS_KEYS:
        return _fits_merge_text(diff.old, diff.new)
    if k == "hrfType":
        return ("(pRFMergeParams) Not merged: %s holds fits made with hrfType '%s', %s fits made "
                "with hrfType '%s' -- one analysis cannot hold the fits of two HRF settings."
                % (diff.old_who, diff.old, diff.new_who, diff.new) + MERGE_UNCHANGED)
    if k == "stimGrid":
        return ("(pRFMergeParams) Not merged: for scan %i %s holds fits made on %s, %s fits made "
                "on %s -- one analysis cannot hold fits on two grids (their positions and sizes "
                "differ by N/(N-1))." % (diff.scan, diff.old_who,
                                        GRID_TEXT.get(diff.old, diff.old), diff.new_who,
                                        GRID_TEXT.get(diff.new, diff.new))
                + MERGE_UNCHANGED)
    if k == "nestedStart":
        return ("(pRFMergeParams) Not merged: for scan %i %s holds fits made %s the nested start "
                "(nestedStart), %s fits made %s it -- one analysis cannot hold the fits of both."
                % (diff.scan, diff.old_who, _HOW[diff.old], diff.new_who, _HOW[diff.new])
                + MERGE_UNCHANGED)
    if k == "crossValidation":
        return ("(pRFMergeParams) Not merged: for scan %i %s holds %s, %s %s -- one analysis "
                "cannot hold the fits of two fold plans." % (
                    diff.scan, diff.old_who, _plan_text(diff.old), diff.new_who,
                    _plan_text(diff.new)) + MERGE_UNCHANGED)
    if k == "provenance":
        text = provenance_text([replace(diff, detail=replace(diff.detail, continued=False))])
        if text is None:
            raise ValueError("(pRF) the provenance difference says nothing (only notes: %s)"
                             % (diff.detail,))
        return text
    raise ValueError("(pRF) no merge message for the key %r" % k)


def continue_text(diff, name) -> str:
    """What a continued run of analysis ``name`` says for a difference of its settings from the
    analysis (:class:`Continuation`): a refusal ('cannot be continued with these settings'), or
    -- 'follow' -- that the new voxels are fitted as the analysis' were, or -- the provenance --
    that they are fitted otherwise."""
    k, follow = diff.key, diff.action == "follow"
    if k == "model" and follow:
        why = ""
        if diff.detail == "gaussian-DoG-CSS" and diff.old[3][0] == "pRF_divNorm":
            why = (" (MATLAB's pRFv2 fits the divNorm model for 'gaussian-DoG-CSS': its "
                   "prfModel's catch-all)")
        return ("(pRF) Continuing analysis '%s': its voxels were fitted with %s.m%s, so the new "
                "voxels are fitted with it too -- one analysis holds the fits of one model (a new "
                "analysis with these settings would fit %s.m)" % (name, diff.old[3][0], why,
                                                                   diff.new))
    if k == "model":
        from .models import model_candidates
        return ("(pRF) Analysis '%s' cannot be continued with these settings: its voxels were "
                "fitted with %s.m (rfType '%s') and rfType '%s' fits %s -- one analysis holds the "
                "fits of one model. Nothing was computed." % (
                    name, diff.old[3][0], diff.old[2], diff.detail,
                    " or ".join(c + ".m" for c in model_candidates(diff.detail))))
    if k == "paramNames":
        return ("(pRF) Analysis '%s' cannot be continued with these settings: %s holds %s, these "
                "settings would add %s -- saveAnalysis' Merge would not join them (one analysis "
                "holds the fits of one model and parameter set). Nothing was computed."
                % (name, diff.old[0], describe_fits(diff.old), describe_fits(diff.new)))
    if k == "hrfType":
        return ("(pRF) Analysis '%s' cannot be continued with these settings: its voxels were "
                "fitted with hrfType '%s' and these settings have hrfType '%s' -- one analysis "
                "holds the fits of one HRF setting. Nothing was computed."
                % (name, diff.old, diff.new))
    if k == "stimGrid" and follow:
        return ("(pRF) Continuing analysis '%s': the voxels of its scan %i were fitted on %s, so "
                "the new voxels are fitted on it too -- one analysis holds the fits of one "
                "stimulus grid (a new analysis with these settings would use %s)"
                % (name, diff.scan, GRID_TEXT[diff.old], GRID_TEXT[diff.new]))
    if k == "nestedStart" and follow:
        return ("(pRF) Continuing analysis '%s': the voxels of its scan %i were fitted %s the "
                "nested start, so the new voxels are fitted %s it too (these settings have no "
                "nestedStart of their own)" % (name, diff.scan, _HOW[diff.old], _HOW[diff.old]))
    if k == "nestedStart":
        return ("(pRF) Analysis '%s' cannot be continued with these settings: the voxels of its "
                "scan %i were fitted %s the nested start and these settings fit %s it (%s) -- one "
                "analysis holds the fits of one fitting procedure. Nothing was computed."
                % (name, diff.scan, _HOW[diff.old], _HOW[diff.new], diff.detail))
    if k == "crossValidation" and follow:
        return ("(pRF) Continuing analysis '%s': the voxels of its scan %i are %s, so the new "
                "voxels are fitted with that fold plan too -- one analysis holds the fits of one "
                "fold plan (a new analysis with these settings would make %s)"
                % (name, diff.scan, _plan_text(diff.old), _plan_text(diff.new)))
    if k == "crossValidation":
        return ("(pRF) Analysis '%s' cannot be continued with these settings: the voxels of its "
                "scan %i are %s and these settings would make %s -- one analysis holds the fits "
                "of one fold plan. Nothing was computed." % (name, diff.scan, _plan_text(diff.old),
                                                             _plan_text(diff.new)))
    if k == "provenance":
        text = provenance_text([diff], name)
        if text is None:
            raise ValueError("(pRF) the provenance difference says nothing (only notes: %s)"
                             % (diff.detail,))
        return text
    raise ValueError("(pRF) no Continue message for the key %r (%s)" % (k, diff.action))


def disagree_text(diff, name) -> str:
    """What a continued run of analysis ``name`` says, refused, when the analyses it concerns
    (the view's, its file) disagree (:func:`disagreement`)."""
    k = diff.key
    if k in _FITS_KEYS:
        return ("(pRF) Analysis '%s' cannot be continued: %s holds %s, %s holds %s -- one "
                "analysis holds the fits of one model and parameter set. Nothing was computed.%s"
                % (name, diff.old[0], describe_fits(diff.old), diff.new[0],
                   describe_fits(diff.new), SAVE_HINT if diff.old[0] != diff.new[0] else ""))
    if k == "hrfType":
        return ("(pRF) Analysis '%s' cannot be continued: %s holds fits made with hrfType '%s', "
                "%s holds fits made with hrfType '%s' -- one analysis holds the fits of one HRF "
                "setting. Nothing was computed." % (name, diff.old_who, diff.old, diff.new_who,
                                                    diff.new) + SAVE_HINT)
    if k == "stimGrid":
        return ("(pRF) Analysis '%s' cannot be continued: %s holds fits of scan %i made on %s, %s "
                "holds fits made on %s -- one analysis holds the fits of one stimulus grid. "
                "Nothing was computed." % (name, diff.old_who, diff.scan, GRID_TEXT[diff.old],
                                           diff.new_who, GRID_TEXT[diff.new]) + SAVE_HINT)
    if k == "nestedStart":
        return ("(pRF) Analysis '%s' cannot be continued: %s holds fits of scan %i made %s the "
                "nested start, %s holds fits made %s it -- one analysis holds the fits of one "
                "fitting procedure. Nothing was computed." % (
                    name, diff.old_who, diff.scan, _HOW[diff.old], diff.new_who, _HOW[diff.new])
                + SAVE_HINT)
    if k == "crossValidation":
        return ("(pRF) Analysis '%s' cannot be continued: %s holds %s for scan %i, %s holds %s -- "
                "one analysis holds the fits of one fold plan. Nothing was computed." % (
                    name, diff.old_who, _plan_text(diff.old), diff.scan, diff.new_who,
                    _plan_text(diff.new)) + SAVE_HINT)
    raise ValueError("(pRF) no Continue message for the key %r" % k)


def difference_text(diff) -> str:
    """``diff`` in a neutral sentence (a comparison tool's report): what differs, who has
    what."""
    k, ow, nw = diff.key, diff.old_who, diff.new_who
    if k in _FITS_KEYS:
        if not isinstance(diff.new, tuple):        # (a planned run's model)
            return "model: %s holds %s, %s fit %s.m" % (ow, describe_fits(diff.old), nw, diff.new)
        return "%s: %s holds %s, %s holds %s" % (k, ow, describe_fits(diff.old), nw,
                                                 describe_fits(diff.new))
    if k == "hrfType":
        return "hrfType: %s '%s', %s '%s'" % (ow, diff.old, nw, diff.new)
    if k == "stimGrid":
        return "the stimulus grid of scan %i: %s %s, %s %s" % (
            diff.scan, ow, GRID_TEXT.get(diff.old, diff.old), nw,
            GRID_TEXT.get(diff.new, diff.new))
    if k == "nestedStart":
        return "the nested start of scan %i: %s fitted %s it, %s %s it" % (
            diff.scan, ow, _HOW[diff.old], nw, _HOW[diff.new])
    if k == "crossValidation":
        return "the fold plan of scan %i: %s %s, %s %s" % (diff.scan, ow, _plan_text(diff.old), nw,
                                                           _plan_text(diff.new))
    if k == "provenance":
        made = _grouped(diff.detail.made)
        notes = _grouped(diff.detail.notes)
        parts = ["%s %s / %s" % (_setting_text(n), _values_text(a), _values_text(b))
                 for n, a, b in made]
        if notes:
            parts.append("notes: " + _notes_text(notes))
        return "the provenance of scan %i (%s / %s): %s" % (diff.scan, ow, nw, "; ".join(parts))
    return "%s: %s %r, %s %r" % (k, ow, diff.old, nw, diff.new)


# ==============================================================================================
# a continued run's checks
# ==============================================================================================
@dataclass
class Outcome:
    """What one stage of :class:`Continuation` gives the driver: the ``messages`` to say (in
    order: mlr.warn), whether the run is ``refused`` (the last message says why; nothing is
    computed), and the stage's ``value`` (the model, grid, nested start or plan the new voxels
    are fitted with)."""
    messages: list = field(default_factory=list)
    refused: bool = False
    value: Any = None


class Continuation:
    """A continued run's checks against the analyses it continues (driver.prepare_prf; module
    docstring, "Continue"): ``name`` the analysis, ``olds`` their signatures (its file's, the
    view's: :func:`fit_signature`), ``settings`` the run's (:func:`planned_signature`). Each
    method is one stage, called where the driver has what it compares, and returns an
    :class:`Outcome`."""

    def __init__(self, name, olds, settings):
        self.name = str(name)
        self.olds = list(olds)
        self.settings = settings
        self.old = combine(self.olds)

    def _refused(self, messages, text) -> Outcome:
        return Outcome(list(messages) + [text], True)

    def analysis(self) -> Outcome:
        """Before anything is asked or read: the analyses agree on their fits and HRF setting;
        these settings' HRF is theirs; the model -- refused where the rfType cannot fit theirs,
        followed (said) where it differs. ``value``: the model file of their fits (None: they
        name none -- the settings' own then). (The provenance follows, once the model is known:
        :meth:`provenance`.)"""
        if self.old is None:
            return Outcome()
        d = disagreement(self.olds, "model")
        if d is not None:
            return self._refused([], disagree_text(d, self.name))
        d = disagreement(self.olds, "hrfType")
        if d is not None:
            return self._refused([], disagree_text(d, self.name))
        for d in compare(self.old, self.settings, keys=("hrfType",)):
            return self._refused([], continue_text(d, self.name))
        said = []
        for d in compare(self.old, self.settings, keys=("model",)):
            if d.action == "refuse":
                return self._refused(said, continue_text(d, self.name))
            said.append(continue_text(d, self.name))
        known = next((e for e in self.old.fits if e[3][0] is not None), None)
        return Outcome(said, False, None if known is None else known[3][0])

    def provenance(self, scans, record) -> Outcome:
        """After the model (:meth:`analysis`), before anything is asked: the record these
        settings' fits will have (``record``: a core.provenance record or Provenance --
        :func:`provenance_record` of the pool.FitStatic the scans will have, with the model
        followed) against the records of the scans ``scans`` of the analysis the run continues
        (:func:`combine`): where the settings used or ``matlab`` differ, one warning
        (:func:`provenance_text`); never a refusal."""
        if self.old is None or record is None:
            return Outcome()
        planned = replace(self.settings, provenance=PV.read_record(record)
                          if isinstance(record, MatStruct) else record)
        text = provenance_text(compare(self.old, planned, keys=("provenance",), scans=scans),
                               self.name)
        return Outcome([] if text is None else [text])

    def records(self, scans) -> dict:
        """``{scan: [record, ...]}``: the records (MatStructs, oldest first) of the scans
        ``scans`` of the analysis the run continues (:func:`combine`: the first of its file and
        the view's analysis that holds fits of the scan) -- a continued run's d lists them before
        its own record (driver.install_prf; core/provenance.py join_records)."""
        out = {}
        for s in scans:
            x = None if self.old is None else self.old.scan(s)
            if x is not None and x.records:
                out[int(s)] = list(x.records)
        return out

    def grid(self, scan, centres) -> Outcome:
        """Scan ``scan``'s stimulus grid, before the stimulus is read: the analyses agree; the
        new voxels are fitted on theirs (said where these settings' -- ``centres``, the pixel
        centres or not -- differ). ``value``: True (the pixel centres) or False (MATLAB's)."""
        from .stimulus import MATLAB_GRID, PIXEL_CENTRES
        d = disagreement(self.olds, "stimGrid", scan)
        if d is not None:
            return self._refused([], disagree_text(d, self.name))
        held = self.old.scan(scan)
        if held is None or held.stim_grid is None:
            return Outcome(value=bool(centres))
        planned = self.settings.with_scan(
            scan, stim_grid=PIXEL_CENTRES if centres else MATLAB_GRID)
        said = [continue_text(d, self.name)
                for d in compare(self.old, planned, keys=("stimGrid",), scans=(scan,))]
        return Outcome(said, False, held.stim_grid == PIXEL_CENTRES)

    def cross_validation(self, scan, plan=None) -> Outcome:
        """Scan ``scan``'s fold plan: the analyses agree; these settings' (``plan``: a
        :class:`CVPlan`, None for ordinary fits) follow theirs where both are cross-validated
        (said), and are refused where one is and the other is not. ``value``: the plan the new
        voxels are fitted with. (The cross-validated mode builds its plan from the
        concatenation's runs -- prepare's concatInfo of the scan -- before it calls this.)"""
        d = disagreement(self.olds, "crossValidation", scan)
        if d is not None:
            return self._refused([], disagree_text(d, self.name))
        planned = self.settings.with_scan(scan, cross_validation=plan)
        for d in compare(self.old, planned, keys=("crossValidation",), scans=(scan,)):
            if d.action == "refuse":
                return self._refused([], continue_text(d, self.name))
            return Outcome([continue_text(d, self.name)], False, d.old)
        return Outcome(value=plan)

    def parameters(self, scan, fits) -> Outcome:
        """Scan ``scan``'s parameters, after the constraint dialog: these settings' fits
        (``fits``: (who, scan, rfType, (model, names, n))) are of the analyses' parameter set."""
        planned = self.settings.with_scan(scan, fits=fits)
        for d in compare(self.old, planned, keys=("paramNames",)):
            return self._refused([], continue_text(d, self.name))
        return Outcome()

    def nested(self, scan, nested) -> Outcome:
        """Scan ``scan``'s nested start (not for a prefit-only run: the driver does not ask):
        the analyses agree -- whichever of them is prefit-only --; the new voxels are fitted as
        theirs where these settings' params have no nestedStart of their own (said), refused
        where they have one that differs. ``value``: the nested start the new voxels are fitted
        with."""
        d = disagreement(self.olds, "nestedStart", scan)
        if d is not None:
            return self._refused([], disagree_text(d, self.name))
        planned = self.settings.with_scan(scan, nested_start=bool(nested))
        for d in compare(self.old, planned, keys=("nestedStart",), scans=(scan,)):
            if d.action == "refuse":
                return self._refused([], continue_text(d, self.name))
            return Outcome([continue_text(d, self.name)], False, bool(d.old))
        return Outcome(value=bool(nested))
