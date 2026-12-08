"""Event-related (deconvolution) analysis.

Ports ``Analysis/EventRelated/``: ``stimconv.m``, ``makescm.m``, ``getr2.m``, ``loadScan.m``,
``getNumSlicesAtATime.m`` and the ``eventRelated.m`` driver.

The analysis estimates, for every voxel, one hemodynamic response per stimulus type by least
squares: a stimulus convolution matrix (one column per condition x lag) is fitted to the
percent-signal-change time series, giving ``ehdr`` (the estimates), ``ehdrste`` (their standard
errors) and ``r2`` (variance accounted for), which becomes the analysis' single overlay.

Like MATLAB the time series is read a block of slices at a time so that a long concatenation
never has to fit in memory as doubles.

After its dialog the driver runs in three stages (core/jobs.py, notes/05 "An analysis runs in
three stages"): :func:`prepare_event_related` works out the slice blocks, loadScan's metadata and
the stim volumes in the GUI thread, :func:`compute_event_related` fits block by block on that
plain data (in a worker thread when the GUI runs it), :func:`install_event_related` installs the
analysis and its r2 overlay, redraws and saves.

The model detrended like the data (FIX by default, the user's decision of 2026-12-06;
docs/differences.md "The model detrended like the data"): concatTSeries removed each run's
linear trend from the data before its high-pass filter ('Detrend and highpass', its default, and
'Detrend only': eventRelatedDetrend, the slope only), and projectOutMeanVector detrends the series
it projects; MATLAB's makescm filters and projects the model's columns but never detrends them,
which biases the estimates (simulated, the response peaks: with 'Detrend and highpass' -0.2 % on
average when the events run to each run's end, but -7 % on average and -21 % at worst when they
stop two thirds into each run; with 'Detrend only' -0.7 % and -21 % on average (-36 % at worst),
the responses tilted). Here the columns go through the same linear steps as the data, in the
data's order (:func:`concat_detrended` says when the concatenation detrended -- for an old
concatInfo without a filterType from the params of its .mat file, :func:`scan_filter_type`;
:func:`make_scm`'s ``fix_detrend``); ``event_related(..., matlab=True)`` computes MATLAB's model
(and takes getStimvol's MATLAB behaviour), and the analysis' params record which
(``params.mrpytoolsStatistics`` 'corrected' or 'matlab' with ``mrpytoolsStatisticsVersion``, as
GLM_v2's analyses record theirs; MATLAB ignores the fields) -- read by GLM_v2's View/Modify
Params & Recompute, which recomputes an erAnal with the model it records. eventRelatedPlot's
error bars (plot/interrogators.py) use the analysis' own stored design, as MATLAB's do, so they
follow how it was computed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..core.jobs import Job, Task, check_cancelled, job_group_num, old_style_progress, \
    run_task, slice_blocks
from ..core.mlr import mlr
from ..core.mlrutil import datestr_now, hot
from ..core.prefs import get_pref
from ..core.view import to_cell, view_get, view_set
from ..io.matfile import MatStruct, is_empty
from ..mlab import as_cell_items, iscell, mround
from ..io.tseries import load_tseries, read_tseries
from .signalproc import event_related_detrend

__all__ = ["stimconv", "make_scm", "get_r2", "load_scan", "load_scan_block", "event_related",
           "prepare_event_related", "compute_event_related", "install_event_related",
           "EventRelatedJob", "EventRelatedScan", "EventRelatedResult", "event_related_gui",
           "event_related_scan_params", "check_eventrelated_params", "get_num_slices_at_a_time",
           "default_eventrelated_params", "gethdr", "concat_detrended", "detrend_columns",
           "concat_filter_type", "concat_params", "scan_filter_type", "FILTER_TYPE_CODES",
           "STATISTICS_FIELD", "statistics_record", "STATISTICS_VERSION_FIELD",
           "STATISTICS_VERSION", "record_statistics", "statistics_record_of",
           "analysis_matlab_mode", "note_matlab_events", "describe_statistics_record",
           "SCAN_PARAMS_TITLE", "SCAN_LIST_TITLE"]

#: The analysis params field recording how an analysis was computed: 'corrected' (the port's
#: fixes -- here the model detrended like the data) or 'matlab' (``matlab=True``: MATLAB's
#: model). The same field and values as GLM_v2's record (analysis/glmv2/analysis.py
#: STATISTICS_FIELD) and Combine/Transform Overlays'; MATLAB ignores it. A record, not a
#: parameter: params given with it have it replaced by the run's (and its version,
#: :data:`STATISTICS_VERSION_FIELD`, with it).
STATISTICS_FIELD = "mrpytoolsStatistics"

#: getEventRelatedVarname's per-scan dialog has no title (getEventRelatedVarname.m:118
#: ``mrParamsDialog(taskVarParams)``; eventRelatedGlmGUI.m:222 the same), so mrParamsDialog names
#: its window 'Set parameters' (mrParamsDialog.m:122-123)
SCAN_PARAMS_TITLE = "Set parameters"
#: eventRelatedGUI's and eventRelatedGlmGUI's ``selectInList(view,'scans')`` without a title:
#: selectInList.m:63-64 'Choose ' type, type 'Scans' (selectInList.m:16)
SCAN_LIST_TITLE = "Choose Scans"


def statistics_record(matlab) -> str:
    """The value of :data:`STATISTICS_FIELD` for a run with ``matlab``."""
    return "matlab" if matlab else "corrected"


#: The analysis params field giving the version of the record :data:`STATISTICS_FIELD` --
#: what 'corrected' stood for when the analysis was computed; written by every analysis that
#: writes the record (eventRelated, eventRelatedGlm, GLM_v2's glmAnalysis), with 'matlab' too.
#: MATLAB ignores it.
STATISTICS_VERSION_FIELD = "mrpytoolsStatisticsVersion"
#: The record's version now: 2 since 2026-12-06, when 'corrected' came to include the model
#: detrended like the data. A record without a version is older: GLM_v2's 'corrected' then meant
#: its statistics fixes (effective degrees of freedom, ...) with MATLAB's undetrended design.
STATISTICS_VERSION = 2


def record_statistics(params, matlab):
    """Write the record into ``params`` (in place): :data:`STATISTICS_FIELD` 'corrected' or
    'matlab' and :data:`STATISTICS_VERSION_FIELD` :data:`STATISTICS_VERSION`. A record, not a
    parameter: whatever the params held there is replaced."""
    params[STATISTICS_FIELD] = statistics_record(matlab)
    params[STATISTICS_VERSION_FIELD] = float(STATISTICS_VERSION)
    return params


def statistics_record_of(params):
    """``(record, version)`` of an analysis' params: the record 'corrected' / 'matlab' (None
    without one: an analysis MATLAB made, or one mrPyTools made before it wrote the record) and
    its version (an int; None when the params give none)."""
    if not isinstance(params, (MatStruct, dict)):
        return None, None
    record = params[STATISTICS_FIELD] if STATISTICS_FIELD in params else None
    record = str(record) if _text(record) else None
    version = params[STATISTICS_VERSION_FIELD] if STATISTICS_VERSION_FIELD in params else None
    try:
        a = np.asarray(version, dtype=float)
        version = int(round(float(a.ravel()[0]))) if a.size == 1 and np.isfinite(a).all() \
            else None
    except (TypeError, ValueError):
        version = None
    return record, version


def analysis_matlab_mode(params) -> bool:
    """Whether an analysis' design is rebuilt MATLAB's way (getStimvol's ``matlab=True``) where an
    interrogator needs it again (glmContrastPlot, roisConfidenceInterval): its record says
    'matlab', or it has none -- MATLAB made it (or mrPyTools before it wrote the record), so its
    stored estimates were fitted to MATLAB's events, a concatenation's stimfiles taken in
    order."""
    record, _ = statistics_record_of(params)
    return record != "corrected"


#: (who, group, analysis, scan) of the notes :func:`note_matlab_events` has given
_MATLAB_EVENTS_NOTED: set = set()


def note_matlab_events(d, who, analysis=None, scan=None, group=None) -> bool:
    """Once per interrogator, analysis and scan: when an analysis' events are rebuilt MATLAB's way
    (:func:`analysis_matlab_mode`) for a concatenation whose stimfiles do not give each run
    exactly one (``d``: loadScan's, with stimfile and concatInfo) -- where getStimvol's default
    refuses and MATLAB's takes them in order --, a warning saying so. True when it warned."""
    concat = d.get("concatInfo") if isinstance(d, MatStruct) and "concatInfo" in d else None
    if not isinstance(concat, (MatStruct, dict)) or is_empty(concat) \
            or "runTransition" not in concat:
        return False
    from .stimvol import stimfiles_one_per_run
    runs = np.atleast_2d(np.asarray(concat["runTransition"], dtype=float))
    stimfiles = [] if is_empty(d.get("stimfile")) else as_cell_items(d.stimfile)
    if stimfiles_one_per_run(stimfiles, runs.shape[0]) or \
            not stimfiles_one_per_run(stimfiles, runs.shape[0], allow_in_order=True):
        return False        # (one per run: no difference; a run with several: refused anyway)
    name = analysis.get("name") if isinstance(analysis, MatStruct) else None
    key = (who, group, name, scan)
    if key in _MATLAB_EVENTS_NOTED:
        return False
    _MATLAB_EVENTS_NOTED.add(key)
    record, _ = statistics_record_of(analysis.get("params")
                                     if isinstance(analysis, MatStruct) else None)
    how = "records MATLAB's statistics (matlab=True)" if record == "matlab" else \
        "has no mrPyTools record of its statistics (mrpytoolsStatistics: MATLAB made it)"
    mlr.warn(f"({who}) The analysis {name or ''} {how}, so its events are rebuilt as MATLAB's "
             f"getStimvol placed them: scan {scan} is a concatenation of {runs.shape[0]} runs "
             f"whose {len(stimfiles)} stimfiles do not give each run exactly one, and MATLAB "
             "takes them in order -- the events of the runs after a missing stimfile are in the "
             "run before them, as in the analysis' own fit. Link the missing stimfiles and "
             "recompute the analysis to have each run's events in their run (getStimvol then "
             "refuses this scan until they are linked).")
    return True


def describe_statistics_record(params) -> str:
    """What an analysis' record says, in words (the Merge warning, Recompute's message)."""
    record, version = statistics_record_of(params)
    if record is None:
        return ("no mrpytoolsStatistics record (MATLAB's model and statistics: an analysis MATLAB "
                "made, or one mrPyTools made before it recorded them)")
    if record == "matlab":
        return "'matlab' (MATLAB's model and statistics, matlab=True)"
    if record == "corrected" and (version is None or version < 2):
        return ("'corrected' without a version (mrPyTools' statistics before 2026-12-06: the "
                "model not detrended like the data)")
    if record == "corrected":
        return (f"'corrected', version {version} (mrPyTools' statistics: the model detrended like "
                "the data)")
    return f"'{record}'" + ("" if version is None else f", version {version}")


# ------------------------------------------------------------- the model detrended like the data
#: concatTSeries' numeric filterType before it became a popup of names: params.filterType 0 (no
#: filtering), 1 (eventRelatedHighpass: the detrend, then the filter) and 2 (detrendTSeries: the
#: detrend only) -- 2008-05 to 2013-08 by the review of 2026-12-06 (mrTools commits d4a3ae36 to
#: ad2323d4; not checked here: the port's sessions have no git history of mrTools) --, when
#: concatInfo held no filterType; concatTSeries saved params beside concatInfo in every version.
FILTER_TYPE_CODES = {0: "None", 1: "Detrend and highpass", 2: "Detrend only"}
#: the filterTypes after which concatTSeries had removed each run's linear trend (compared
#: case-insensitively, as concatTSeries.m:317-322 compares them)
DETRENDING_FILTER_TYPES = ("detrend and highpass", "detrend only")


def _text(x) -> bool:
    return isinstance(x, (str, np.str_)) and bool(str(x))


def _is_concat_info(ci) -> bool:
    """A concatInfo with something in it (None, [] and a struct without fields are none)."""
    if not isinstance(ci, (MatStruct, dict)) or is_empty(ci):
        return False
    return bool(ci.fieldnames) if isinstance(ci, MatStruct) else bool(ci)


def _filter_type_name(x):
    """A filterType as concatTSeries' params or concatInfo hold it, as its name: a non-empty text
    as it is, one of the old numeric codes (:data:`FILTER_TYPE_CODES`; a logical as 0 / 1) as its
    name; None for anything else (missing, empty, another number)."""
    if _text(x):
        return str(x)
    if x is None or isinstance(x, (MatStruct, dict, list, tuple)):
        return None
    try:
        a = np.asarray(x)
        if a.dtype == object or a.size != 1:
            return None
        value = float(a.ravel()[0])
    except (TypeError, ValueError):
        return None
    if not np.isfinite(value) or value != round(value):
        return None
    return FILTER_TYPE_CODES.get(int(round(value)))


def concat_filter_type(concat_info, params=None):
    """The filterType of the concatenation whose concatInfo is ``concat_info``: concatInfo's own
    when it is a text (every concatTSeries since 2013 writes it, concatTSeries.m:419); otherwise
    -- an older concatTSeries' concatInfo, which held none -- ``params.filterType`` of the
    concatenation's .mat file (``params``: its params struct, :func:`concat_params`; concatTSeries
    saves params beside concatInfo, concatTSeries.m:483 ``save(...,'evalstr','params',
    'concatInfo')``): the old numeric codes 0, 1, 2 as 'None', 'Detrend and highpass', 'Detrend
    only' (:data:`FILTER_TYPE_CODES`), a text as it is. None when neither says (no params, none
    with a readable filterType, not a concatenation): :func:`concat_detrended` then decides by
    the concatenation's high-pass filter."""
    if not _is_concat_info(concat_info):
        return None
    own = concat_info["filterType"] if "filterType" in concat_info else None
    if _text(own):
        return str(own)
    if isinstance(params, (MatStruct, dict)) and "filterType" in params:
        return _filter_type_name(params["filterType"])
    return None


def concat_params(v, scan, group):
    """concatTSeries' params of a concatenation, from the .mat file beside its time series
    (viewGet(v,'params',scan,group), the file concatInfo is read from): ``(params, None)``, or
    ``(None, why)`` when they cannot be read -- the file does not load (``why`` says the error),
    holds no params struct, or does not exist."""
    try:
        mat = view_get(v, "params", scan, group)
    except Exception as e:  # noqa: BLE001  (an unreadable .mat file)
        return None, f"its .mat file could not be read ({type(e).__name__}: {e})"
    p = mat.get("params") if isinstance(mat, MatStruct) and "params" in mat else None
    if isinstance(p, MatStruct):
        return p, None
    return None, "its .mat file holds no params" if isinstance(mat, MatStruct) \
        else "it has no .mat file"


_UNREAD = object()


def scan_filter_type(v, scan, group, concat_info=_UNREAD):
    """:func:`concat_filter_type` of a scan of the view (``concat_info``: its concatInfo -- None
    for a scan without one --, read when not given): the .mat file's params are read only when
    concatInfo holds no filterType text. None for a scan that is not a concatenation. What the
    analyses' prepare stages pass to the design builders (``filter_type``) and to GLM_v2's noise
    model."""
    if concat_info is _UNREAD:
        concat_info = view_get(v, "concatInfo", scan, group)
    if not _is_concat_info(concat_info):
        return None
    own = concat_filter_type(concat_info)
    if own is not None:
        return own
    params, _ = concat_params(v, scan, group)
    return concat_filter_type(concat_info, params)


def concat_detrended(concat_info, filter_type=None) -> bool:
    """Whether concatTSeries removed each run's linear trend from the data of the concatenation
    ``concat_info`` (its concatInfo) before its high-pass filter -- the detrend that the port's
    model builders apply to their columns too (makescm, makeglm, makeDesignMatrix:
    :func:`make_scm`, analysis/glm.py ``make_glm``, analysis/glmv2/design.py
    ``make_design_matrix``).

    * The filterType -- concatInfo.filterType when it is a text, else ``filter_type`` (the
      concatenation's params.filterType from its .mat file: :func:`scan_filter_type` /
      :func:`concat_filter_type`; the old codes 0, 1, 2 read as :data:`FILTER_TYPE_CODES`):
      'Detrend and highpass' (eventRelatedHighpass: the detrend, then the filter,
      eventRelatedHighpass.m:149-150) and 'Detrend only' (detrendTSeries) -- compared as
      concatTSeries compares them, case-insensitively (concatTSeries.m:317-322) -- detrended;
      'None' and any other text not (concatTSeries filters nothing for a filterType it does not
      know, with a message: concatTSeries.m:321-322). pRFFit's rule (pRFFit.m:961, 'detrend'
      anywhere in the text) agrees on every filterType concatTSeries' dialog offers.
    * Neither (concatInfo without a filterType text -- an older concatTSeries' -- and no
      ``filter_type``: the .mat file holds no params, or none with a readable filterType): taken
      as detrended exactly when concatInfo holds a high-pass filter: ``concatInfo.hipassfilter``
      is only ever written from eventRelatedHighpass's output (concatTSeries.m:415-417), and
      eventRelatedHighpass detrends every series before filtering it; without a filter nothing
      in concatInfo shows a detrend (an old 'Detrend only' concatenation is known as such only
      from its params). pRFFit detrends whenever filterType is missing; the port's rule is also
      its GLM_v2 noise model's (statistics.py preprocessing_noise_model, given the same
      ``filter_type``), so that an analysis' design and degrees of freedom agree.

    A scan that is not a concatenation (no concatInfo) was not detrended: False."""
    if not _is_concat_info(concat_info):
        return False
    ft = concat_filter_type(concat_info)
    if ft is None:
        ft = _filter_type_name(filter_type)
    if ft is not None:
        return ft.lower() in DETRENDING_FILTER_TYPES
    filters = concat_info["hipassfilter"] if "hipassfilter" in concat_info else None
    if is_empty(filters):
        return False
    if isinstance(filters, np.ndarray) and filters.dtype != object:
        return True
    return any(not is_empty(f) for f in as_cell_items(filters))


def detrend_columns(m) -> np.ndarray:
    """eventRelatedDetrend of each column of ``m`` (time first): the slope of the column's
    regression on [ramp 1] (ramp 0..1) taken out, the intercept left -- what concatTSeries did
    to each run's data (analysis/signalproc.py event_related_detrend, compared with MATLAB's
    eventRelatedDetrend by tests/test_projection_reference.py). Fewer than two frames: unchanged
    (no trend; concatTSeries could not have detrended them either)."""
    m = np.asarray(m, dtype=float)
    if m.ndim == 0 or m.shape[0] < 2:
        return m
    return event_related_detrend(m)


# ----------------------------------------------------------------------------- stimconv.m
def stimconv(sig, n) -> np.ndarray:
    """``cmatrix = stimconv(sig,n)``: column *i* is ``sig`` delayed by *i* volumes (i = 0..n-1)."""
    sig = np.asarray(sig, dtype=float).ravel()
    length, n = sig.size, int(n)
    m = np.zeros((length, n))
    for i in range(n):
        m[i:, i] = sig[:length - i]
    return m


# ------------------------------------------------------------------------------- makescm.m
def make_scm(d, hdrlen=None, apply_filtering: bool = False, stimvol=None, *,
             fix_detrend: bool = True, filter_type=None):
    """``d = makescm(d,<hdrlen>,<applyFiltering>)``: build the stimulus convolution matrix.

    Uses ``d.stimvol`` (1-based volume numbers per condition) and, when present,
    ``d.concatInfo.runTransition`` so that responses never spill over a run boundary.
    ``apply_filtering`` puts the columns through the same hipass filter / mean-vector projection
    that concatTSeries applied to the data, then removes each column's mean.
    Sets ``nhdr``, ``scm``, ``hdrlen`` and ``volumes``.

    ``fix_detrend`` (the default; docs/differences.md "The model detrended like the data"): with
    ``apply_filtering`` the columns also get the detrends concatTSeries applied to the data, in
    the data's order -- each run's linear trend (eventRelatedDetrend, the slope only) before the
    filter when the concatenation detrended (:func:`concat_detrended`, with ``filter_type``: the
    concatenation's filterType when concatInfo holds none, :func:`scan_filter_type`), and
    projectOutMeanVector's own detrend before the projection -- so that model and data see the
    same linear operator (with a projection: for the voxels of its target ROI, the only ones
    projectOutMeanVector detrended and projected -- one design serves every voxel; docs/
    differences.md "The model detrended like the data"). ``fix_detrend=False``: MATLAB's makescm
    (filter, projection, mean removal: makescm.m:94-108).
    """
    if stimvol is not None:
        d.stimvol = stimvol
    if hdrlen is None:
        hdrlen = int(d.hdrlen) if "hdrlen" in d and not is_empty(d.get("hdrlen")) else 25
    hdrlen = int(hdrlen)

    n_frames = d.get("nFrames") if "nFrames" in d else None
    if not is_empty(n_frames) and hdrlen > int(np.ravel(n_frames)[0]):
        raise ValueError(f"(makescm) Your hdrlen in volumes ({hdrlen}) is greater than the length of your "
                         f"scan ({int(np.ravel(n_frames)[0])}), perhaps framePeriod is set incorrectly?")

    stimvol = _as_stimvol_list(d.stimvol)
    concat = d.get("concatInfo") if "concatInfo" in d else None
    has_concat = "concatInfo" in d
    if is_empty(concat):
        run_transition = np.array([[1, int(np.ravel(d.dim)[-1])]], dtype=float)
    else:
        run_transition = np.atleast_2d(np.asarray(concat.runTransition, dtype=float))
    detrend = bool(fix_detrend and apply_filtering and concat_detrended(concat, filter_type))

    n_stim = len(stimvol)
    allscm = np.zeros((int(run_transition[-1, 1]), n_stim * hdrlen))
    for runnum in range(run_transition.shape[0]):
        first, last = int(run_transition[runnum, 0]), int(run_transition[runnum, 1])
        run_len = last - first + 1
        for stimnum, vols in enumerate(stimvol):
            stimarray = np.zeros(run_len)
            v = np.asarray(vols, dtype=float).ravel()
            v = v[(v >= first) & (v <= last)]
            stimarray[(v - first).astype(int)] = 1.0
            m = stimconv(stimarray, hdrlen)
            if apply_filtering and has_concat:
                if not is_empty(concat):
                    if detrend:                     # concatTSeries' detrend, before its filter
                        m = detrend_columns(m)
                    filt = _cell_item(concat.get("hipassfilter"), runnum)
                    if not is_empty(filt):
                        f = np.asarray(filt, dtype=float).ravel()
                        m = np.real(np.fft.ifft(np.fft.fft(m, axis=0) * f[:, None], axis=0))
                    proj = _cell_item(concat.get("projection"), runnum)
                    if not is_empty(proj):
                        if fix_detrend:             # projectOutMeanVector detrends what it projects
                            m = detrend_columns(m)
                        smv = np.asarray(proj.sourceMeanVector, dtype=float).reshape(1, -1)
                        m = m - smv.T @ (smv @ m)
                m = m - m.mean(axis=0, keepdims=True)
            allscm[first - 1:last, stimnum * hdrlen:(stimnum + 1) * hdrlen] = m

    d.nhdr = float(n_stim)
    d.scm = allscm
    d.hdrlen = float(hdrlen)
    d.volumes = np.arange(1, int(np.ravel(d.dim)[-1]) + 1, dtype=float)
    return d


def _as_stimvol_list(stimvol) -> list[np.ndarray]:
    """A MATLAB cell array / list of stim volume vectors as a list of 1-D arrays."""
    if isinstance(stimvol, (list, tuple)):
        return [np.asarray(s, dtype=float).ravel() for s in stimvol]
    a = np.asarray(stimvol, dtype=object) if getattr(stimvol, "dtype", None) == object else None
    if a is not None:
        return [np.asarray(s, dtype=float).ravel() for s in a.ravel(order="F")]
    return [np.asarray(stimvol, dtype=float).ravel()]


def _cell_item(c, i):
    """``c{i+1}`` of a MATLAB cell array, or None."""
    if is_empty(c):
        return None
    if isinstance(c, (list, tuple)):
        return c[i] if i < len(c) else None
    if isinstance(c, np.ndarray) and c.dtype == object:
        flat = c.ravel(order="F")
        return flat[i] if i < flat.size else None
    return c


# ------------------------------------------------------------------- getNumSlicesAtATime.m
def get_num_slices_at_a_time(num_volumes, dims, precision="double"):
    """``[numSlicesAtATime rawNumSlices numRowsAtATime precision] = getNumSlicesAtATime(...)``.

    Always evaluates the fourth output (MATLAB only drops to single precision when the caller
    asks for it, and eventRelated does).
    """
    bytes_per_num = 4 if precision == "single" else 8
    dims = [int(x) for x in np.ravel(dims)]
    max_blocksize = get_pref("maxBlocksize")
    max_blocksize = 250000000 if is_empty(max_blocksize) else float(np.ravel(max_blocksize)[0])
    raw = max_blocksize / (bytes_per_num * num_volumes * dims[0] * dims[1])
    n_slices = max(1, int(np.floor(raw)))
    n_rows = max(int(mround(dims[0] * raw)), 2) if raw < 1 else dims[0]      # MATLAB round
    if n_rows == 2 and precision == "double":
        n_slices, raw, n_rows, _ = get_num_slices_at_a_time(num_volumes, dims, "single")
        mlr.disp(f"(getNumSlicesAtATime) Maximum blocksize of {int(max_blocksize)} for dimensions: "
                 f"[{dims[0]} {dims[1]} {dims[2]} {num_volumes}] reached. Switching to single precision.")
        return n_slices, raw, n_rows, "single"
    return n_slices, raw, n_rows, precision


# -------------------------------------------------------------------------------- getr2.m
def get_r2(d, verbose: bool = True, max_bytes: int = 400_000_000, *, disp=None, progress=None):
    """``d = getr2(d)``: least-squares hemodynamic response estimates for every voxel.

    Fits ``d.scm`` to each voxel's percent-signal-change time series and sets ``ehdr``
    (nx, ny, nz, nhdr, hdrlen), ``ehdrste`` (the same, scaled standard errors) and ``r2``.
    Voxels are done in chunks so the residual never exceeds roughly ``max_bytes``.
    With ``verbose`` it reports through ``disp`` and ``progress(text, fraction)`` -- ``mlr.disp``
    and ``mlr.progress`` by default; an analysis' compute stage, which must not touch mlr
    (core/jobs.py), passes its own.
    """
    scm = np.asarray(d.scm, dtype=float)
    n_vol, n_cols = scm.shape
    cov = scm.T @ scm
    if np.linalg.matrix_rank(cov) == cov.shape[0]:
        inv_cov = np.linalg.inv(cov)
        precalc = inv_cov @ scm.T
        diag_inv_cov = np.diag(inv_cov).copy()
    else:
        if verbose:
            (disp or mlr.disp)(f"(getr2) Design covariance matrix ({cov.shape[0]}x{cov.shape[1]}) is rank "
                               f"{np.linalg.matrix_rank(cov)}. Using pseudo-inverse to invert.")
        precalc = np.linalg.pinv(scm)
        diag_inv_cov = np.diag(np.linalg.pinv(cov)).copy()

    data = np.asarray(d.data)
    nx, ny, nz = (int(x) for x in data.shape[:3])
    volumes = np.asarray(d.volumes, dtype=int) - 1 if "volumes" in d else np.arange(data.shape[3])
    n_hdr, hdrlen = int(d.nhdr), int(d.hdrlen)
    n_vox = nx * ny * nz

    ehdr = np.empty((n_cols, n_vox))
    ehdrste = np.empty((n_cols, n_vox))
    r2 = np.empty(n_vox)
    chunk = max(1, int(max_bytes // (8 * n_vol * 3)))
    flat = data.reshape(n_vox, data.shape[3])
    with np.errstate(invalid="ignore", divide="ignore"):
        for start in range(0, n_vox, chunk):
            stop = min(n_vox, start + chunk)
            x = np.array(flat[start:stop][:, volumes].T, dtype=float, order="C")   # (n_vol, chunk)
            colmeans = x.mean(axis=0)
            x -= colmeans
            x *= 100.0
            x /= colmeans
            sst = np.einsum("ij,ij->j", x, x)
            e = precalc @ x
            x -= scm @ e                                                           # x is now the residual
            ssr = np.einsum("ij,ij->j", x, x)
            s2 = ssr / (n_vol - n_cols)
            ehdr[:, start:stop] = e
            ehdrste[:, start:stop] = np.sqrt(diag_inv_cov[:, None] * s2[None, :])
            r2[start:stop] = 1.0 - ssr / sst
            if verbose:
                (progress or mlr.progress)("(getr2) Calculating r2", stop / n_vox)

    d.ehdr = np.moveaxis(ehdr.reshape(n_hdr, hdrlen, n_vox), 2, 0).reshape(nx, ny, nz, n_hdr, hdrlen)
    d.ehdrste = np.moveaxis(ehdrste.reshape(n_hdr, hdrlen, n_vox), 2, 0).reshape(nx, ny, nz, n_hdr, hdrlen)
    d.r2 = r2.reshape(nx, ny, nz)
    return d


# ------------------------------------------------------------------------------ loadScan.m
def load_scan(v, scan=None, group=None, slice_num=None, precision="double", x=None, y=None):
    """``d = loadScan(view,<scanNum>,<groupNum>,<sliceNum>,<precision>,<x>,<y>)``.

    ``slice_num`` is None for all slices, a ``[first, last]`` pair, or 0 to skip the data.
    Junk frames are removed. ``d.dicom`` is not set (load_scan does not set it; viewGet 'dicom' is ported since 2026-11-29).
    ``group`` may be a group's name, as MATLAB's viewGets take it ('Raw'); ``d.groupNum`` is
    then its number (MATLAB keeps the name there; the port crashed on a name until 2026-12-08).
    """
    if scan is None:
        scan = view_get(v, "curScan")
    if group is None:
        group = view_get(v, "curGroup")
    if isinstance(group, str):
        name, group = group, view_get(v, "groupNum", group)
        if is_empty(group):
            raise ValueError(f"(loadScan) No group {name}")
    d = MatStruct()
    d.ver = 4.5
    d.scanNum = float(scan)
    d.groupNum = float(group)
    d.description = view_get(v, "description", scan, group)
    d.tr = float(view_get(v, "framePeriod", scan, group))
    d.voxelSize = view_get(v, "scanvoxelsize", scan, group)
    d.xform = view_get(v, "scanSform", scan, group)
    d.nFrames = float(view_get(v, "nFrames", scan, group))
    dim = np.ravel(np.asarray(view_get(v, "scanDims", scan, group), dtype=float))[:3]
    d.dim = np.append(dim, d.nFrames).reshape(1, -1)
    d.filename = view_get(v, "tseriesFile", scan, group)
    d.filepath = view_get(v, "tseriesPathStr", scan, group)
    d.expname = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(d.filepath))))
    d.fullpath = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(d.filepath))))
    d.volTrigRatio = view_get(v, "auxParam", "volTrigRatio", scan, group)

    junk = int(view_get(v, "junkframes", scan, group))
    if not (np.size(slice_num) == 1 and np.ravel(slice_num)[0] == 0):
        _put_scan_data(d, np.asarray(load_tseries(v, scan, slice_num, None, x, y, precision, group)),
                       junk)
    else:
        d.data = None

    total_junk = view_get(v, "totalJunkedFrames", scan, group)
    if is_empty(total_junk):
        d.junkFrames = float(junk)
    else:
        tj = np.asarray(total_junk, dtype=float).copy().reshape(1, -1)
        tj[0, 0] += junk
        d.junkFrames = tj
    d.stimfile = view_get(v, "stimFile", scan, group)
    n_stimfiles = 0 if is_empty(d.stimfile) else len(d.stimfile)
    if np.size(d.junkFrames) != n_stimfiles and np.all(np.ravel(np.asarray(d.junkFrames)) == 0):
        mlr.disp("(loadScan) Setting total junk frames for all scans to 0")
        d.junkFrames = np.zeros((1, n_stimfiles))
    d.concatInfo = view_get(v, "concatInfo", scan, group)
    return d


def _put_scan_data(d, data, junk):
    """loadScan's data branch: the time series without its junk frames, and ``d.dim`` to match."""
    d.dim = np.asarray(data.shape, dtype=float).reshape(1, -1)
    data = data[:, :, :, junk:junk + int(d.nFrames)]
    d.data = data
    d.dim[0, 3] = data.shape[3]


def load_scan_block(template, path, slices, precision, junk, nslices):
    """``d = loadScan(view,scan,groupNum,[first last],precision)`` without the view, for an
    analysis' compute stage (core/jobs.py): ``template`` is ``loadScan(view,scan,groupNum,0)``
    -- every field but the data, read in the GUI thread -- and ``path``, ``junk`` and ``nslices``
    are what loadScan and loadTSeries read with viewGet (tseriesPathStr, junkFrames, nSlices).
    Returns a new ``d`` (a shallow copy of the template) with the block's data, as loadScan
    builds it."""
    d = template.copy(deep=False)
    _put_scan_data(d, np.asarray(read_tseries(path, list(slices), None, None, None, precision,
                                              nslices=nslices)), junk)
    return d


# -------------------------------------------------------------------------------- gethdr.m
def gethdr(d, x, y=None, s=None):
    """``[hdr time hdrste] = gethdr(d,x,y,s)``: one voxel's estimates out of ``d.ehdr``.

    ``x`` may be a 3-element coordinate. Returns ``(hdr, time, hdrste)`` with ``hdr`` nhdr x hdrlen
    and ``time`` the mid-bin times in seconds (MATLAB's ``time = tr*(0:hdrlen-1) + tr/2``).
    For a GLM (``d.hrf`` present) the betas are turned into response curves, ``hdr*d.hrf'``,
    with ``hdrste = sqrt(hdrste.^2*(d.hrf.^2)')``, and hdrlen is the HRF's length.
    """
    if y is None and s is None:
        x, y, s = (int(c) for c in np.ravel(x)[:3])
    ehdr = np.asarray(d.ehdr)[int(x) - 1, int(y) - 1, int(s) - 1]
    ste = None
    if "ehdrste" in d and not is_empty(d.get("ehdrste")):
        ste = np.asarray(d.ehdrste)[int(x) - 1, int(y) - 1, int(s) - 1]
    hrf = d.get("hrf") if "hrf" in d else None
    if hrf is not None and not is_empty(hrf):
        h = np.asarray(hrf, dtype=float)
        h = h.reshape(-1, 1) if h.ndim == 1 else h                     # hrflen x ncomponents
        # nhdr x ncomponents (a saved file drops a trailing singleton component dimension)
        ehdr = np.asarray(ehdr, dtype=float).reshape(-1, h.shape[1]) @ h.T
        if ste is not None:
            ste = np.sqrt((np.asarray(ste, dtype=float).reshape(-1, h.shape[1]) ** 2) @ (h ** 2).T)
    tr = float(d.tr)
    time = tr * np.arange(np.asarray(ehdr).shape[-1]) + tr / 2.0
    return ehdr, time, ste


# ------------------------------------------------------------------------- eventRelated.m
def default_eventrelated_params(v, group_name=None, scan_list=None, hdrlen=25.0,
                                apply_filtering=True, save_name="erAnal"):
    """The params structure ``eventRelatedGUI`` would return with its defaults."""
    group_name = group_name or view_get(v, "groupName")
    group_num = view_get(v, "groupNum", group_name)
    n_scans = int(view_get(v, "nScans", group_num))
    scans = list(scan_list) if scan_list else list(range(1, n_scans + 1))
    scan_params = [None] * n_scans
    for s in scans:
        sp = MatStruct()
        sp.scan = f"{s}: {view_get(v, 'description', s, group_num)}"
        sp.description = f"Event related analysis of {group_name}: {s}"
        sp.hdrlen = float(hdrlen)
        sp.preprocess = ""
        sp.scanNum = float(s)
        sp.stimvolVarInfo = MatStruct(taskNum=1.0, segmentNum=1.0, varname="")
        scan_params[s - 1] = sp
    p = MatStruct()
    p.groupName = group_name
    p.saveName = save_name
    p.applyFiltering = 1.0 if apply_filtering else 0.0
    p.inplaceConcat = False
    p.scanNum = np.asarray(scans, dtype=float).reshape(1, -1)
    p.scanParams = to_cell(scan_params)
    return p


def _scan_param(params, scan):
    sp = params.scanParams
    if isinstance(sp, np.ndarray) and sp.dtype == object:
        return sp.ravel(order="F")[scan - 1]
    if isinstance(sp, (list, tuple)):
        return sp[scan - 1]
    return sp


# ------------------------------------------- eventRelatedGUI.m / getEventRelatedVarname.m
def event_related_scan_params(v, group_num, scan_nums, use_default=False, hdrlen=25.0,
                              segment_range=False):
    """``scanParams = getEventRelatedVarname(view,groupNum,scanNums,useDefault)``.

    One dialog per scan asking for the response length and which stimulus variable to analyse
    (the variable names are read out of the scan's mgl stimfiles). Returns a list as long as the
    group, with a :class:`MatStruct` for each analysed scan and None elsewhere, or None if
    cancelled. The per-scan ``taskNum``/``phaseNum``/``segmentNum``/``varname`` answers are
    collected into ``stimvolVarInfo``, which is what getStimvol wants.

    ``segment_range`` picks eventRelatedGlmGUI's variant, which always asks for a
    ``segmentBegin``/``segmentEnd`` pair (the stimulus then lasts from one segment to the other)
    instead of eventRelatedGUI's single ``segmentNum``.
    """
    from .stimvol import get_task_varnames
    group_name = view_get(v, "groupName", group_num)
    n_scans = int(view_get(v, "nScans", group_num))
    scan_params = [None] * n_scans
    scan_nums = [int(s) for s in np.ravel(np.asarray(scan_nums, dtype=float))]

    for i, scan in enumerate(scan_nums):
        info = [["scan", f"{scan}: {view_get(v, 'description', scan, group_num)}", "type=statictext",
                 "Description of scan to set parameters for (not editable)"],
                ["description", f"Event related analysis of {group_name}: {scan}",
                 "Description of the analysis"],
                ["hdrlen", float(hdrlen), "Length of response in seconds to calculate"],
                ["preprocess", "", "String of extra commands for preprocessing. Normally you will "
                 "not need to set anything here."]]
        stimfile = view_get(v, "stimFile", scan, group_num)
        if is_empty(stimfile):
            mlr.warn(f"No associated stimfile with scan {scan} in group {group_name}")
            return None
        sf = stimfile[0]
        if "mgl" in str(sf.filetype):
            tasks = _task_phases(sf.task)
            if "traces" in sf.myscreen and "segmentTrace" not in tasks[0][0]:
                raise NotImplementedError("(eventRelatedGUI) old-style stimtrace stimfiles are not "
                                          "ported (getStimvolFromTraces)")
            varnames, varnames_str = get_task_varnames(sf.task)
            if not varnames:
                raise ValueError("(eventRelatedGUI) No varnames found in stimfile")
            if len(tasks) > 1:
                info.append(["taskNum", list(range(1, len(tasks) + 1)), "type=popupmenu",
                             "The task you want to use"])
            max_phase = max(len(t) for t in tasks)
            max_seg = max((len(np.ravel(p.segmin)) for t in tasks for p in t), default=1)
            if max_phase > 1:
                info.append(["phaseNum", list(range(1, max_phase + 1)), "type=popupmenu",
                             "The phase of the task you want to use"])
            if segment_range:
                info.append(["segmentBegin", 1.0, "incdec=[-1 1]", f"minmax=[0 {max_seg}]",
                             "The segment of the trial from which your stimulus started"])
                info.append(["segmentEnd", float(max_seg), "incdec=[-1 1]", f"minmax=[0 {max_seg}]",
                             "The segment of the trial at which your stimulus ended"])
            elif max_seg > 1:
                info.append(["segmentNum", 1.0, "incdec=[-1 1]",
                             "The segment of the task you want to use"])
            info.append(["varname", varnames[0],
                         f"Analysis variables: {varnames_str}. Combine them with '_x_' for every "
                         "combination (e.g. location_x_orientation) or ',' for one set each"])
        if i == 0 and len(scan_nums) > 1:
            info.append(["sameForAll", 1, "type=checkbox",
                         "Use the same variable name for all analyses"])

        from ..core.paramsinfo import defaults_of, parse_params_info
        defaults = defaults_of(parse_params_info(info))
        answer = defaults if use_default else mlr.params_dialog(
            SCAN_PARAMS_TITLE, info, defaults, modal=True)
        if answer is None:
            return None
        sp = MatStruct()
        sp.scan = info[0][1]
        for k, val in dict(answer).items():
            sp[k] = val
        for k in ("taskNum", "phaseNum", "segmentNum", "segmentBegin", "segmentEnd", "hdrlen"):
            if k in sp and not isinstance(sp[k], float):      # popupmenus give strings
                sp[k] = float(np.ravel(np.asarray(sp[k], dtype=float))[0])
        sp.scanNum = float(scan)
        same_for_all = bool(sp.get("sameForAll")) if "sameForAll" in sp else False
        if "sameForAll" in sp:
            delattr(sp, "sameForAll")
        scan_params[scan - 1] = _with_stimvol_var_info(sp)
        if same_for_all:
            for other in scan_nums[1:]:
                copy_sp = scan_params[scan - 1].copy()
                copy_sp.scanNum = float(other)
                copy_sp.description = f"Event related analysis of {group_name}: {other}"
                scan_params[other - 1] = copy_sp
            break
    return scan_params


def _with_stimvol_var_info(sp):
    """checkEventRelatedParams: move the stimulus-selection fields into ``stimvolVarInfo``."""
    info = MatStruct()
    for f in ("phaseNum", "taskNum", "segmentNum", "segmentBegin", "segmentEnd", "varname",
              "stimtrace"):
        if f in sp:
            info[f] = sp[f]
            delattr(sp, f)
    sp.stimvolVarInfo = info
    return sp


def check_eventrelated_params(params):
    """``params = checkEventRelatedParams(params)`` (eventRelated.m): bring old params up to date.

    Old scanParams kept ``varname``/``taskNum``/``phaseNum``/``segmentNum``/``stimtrace`` as
    top-level fields; the current form collects them in ``stimvolVarInfo``. Called on every
    ``event_related`` run, so a params structure read back out of a saved analysis works.
    """
    if params is None or is_empty(params):
        mlr.disp("(eventRelated:checkEventRelatedParams) Empty params")
        return params
    for scan in [int(s) for s in np.ravel(np.asarray(params.scanNum, dtype=float))]:
        sp = _scan_param(params, scan)
        if sp is None or is_empty(sp):
            continue
        if "stimvolVarInfo" not in sp:
            _with_stimvol_var_info(sp)
            if is_empty(sp.stimvolVarInfo):
                # none of the usual fields were set - this should not happen
                mlr.disp("(eventRelated:checkEventRelatedParams) No mgl stimfile information "
                         "available.")
    return params


def _task_phases(task) -> list[list]:
    """``cellArray(task,2)``: the task as a list (tasks) of lists (phases)."""
    items = as_cell_items(task)
    if items and iscell(items[0]):
        return [as_cell_items(t) for t in items]
    return [items]


def event_related_gui(v, group_name=None, scan_list=None, use_default=False):
    """``params = eventRelatedGUI('groupName',...)``: group/saveName/filtering, scans, per-scan vars.

    Returns the params structure :func:`event_related` expects, or None if the user cancelled.
    """
    from ..roi.commands import select_in_list
    group_names = list(view_get(v, "groupNames"))
    if group_name and group_name in group_names:
        group_names.insert(0, group_names.pop(group_names.index(group_name)))
    info = [["groupName", group_names, "type=popupmenu",
             "Name of group from which to do eventRelated analysis"],
            ["saveName", "erAnal", "File name to try to save as"],
            ["applyFiltering", 1, "type=checkbox",
             "Apply the same filtering that was used before concatenation to the design matrix "
             "(the hipass filter and the projection done by concatTSeries -- and, in mrPyTools, "
             "the linear detrend concatTSeries applied to each run before its filter)"]]
    from ..core.paramsinfo import defaults_of, parse_params_info
    defaults = defaults_of(parse_params_info(info))
    answer = defaults if use_default else mlr.params_dialog("Event Related Parameters", info,
                                                            defaults, modal=True)
    if answer is None:
        return None
    params = MatStruct()
    for k, val in dict(answer).items():
        params[k] = val
    params.inplaceConcat = False

    view_set(v, "groupName", params.groupName)
    group_num = view_get(v, "groupNum", params.groupName)
    n_scans = int(view_get(v, "nScans", group_num))
    if scan_list is not None:
        scans = [int(s) for s in np.ravel(np.asarray(scan_list, dtype=float))]
    elif use_default:
        scans = list(range(1, n_scans + 1))
    else:
        names = [f"{s}: {view_get(v, 'description', s, group_num)}" for s in range(1, n_scans + 1)]
        scans = select_in_list(SCAN_LIST_TITLE, names, list(range(1, n_scans + 1)))
    if not scans:
        return None
    params.scanNum = np.asarray(scans, dtype=float).reshape(1, -1)
    scan_params = event_related_scan_params(v, group_num, scans, use_default)
    if scan_params is None:
        return None
    params.scanParams = to_cell(scan_params)
    return params


# ---------------------------------------------------------- the three stages of eventRelated.m
def _no_progress(text=None, fraction=None):
    """getr2's progress inside a compute stage: the driver reports per slice block instead."""


@dataclass(eq=False)
class EventRelatedScan:
    """One scan of an event-related job: what eventRelated's scan loop reads through viewGet and
    loadScan, worked out in the GUI thread."""
    scan: int
    sp: Any                  # params.scanParams{scan}: its hdrlen, and r2.params{scan}
    template: Any            # loadScan(view,scan,groupNum,0): a block's d, all but its data
    path: Any                # the time series (viewGet tseriesPathStr)
    nslices: Any             # viewGet nSlices (loadTSeries checks a block's slices against it)
    n_slices: int            # (the same, as the progress fraction's denominator)
    junk: int                # viewGet junkFrames: loadScan removes them from every block
    precision: str           # getNumSlicesAtATime's
    blocks: list             # [(first, last)]: getNumSlicesAtATime slices at a time
    stimvol: Any
    stim_names: Any
    filter_type: Any = None  # the concatenation's filterType when concatInfo holds none
    #                          (scan_filter_type: its .mat params), for makescm's detrend


@dataclass(eq=False, kw_only=True)
class EventRelatedJob(Job):
    """eventRelated's job (core/jobs.py Job): ``params`` as checkEventRelatedParams left them
    (with the record :data:`STATISTICS_FIELD` and its version), the group's ``n_scans``, the
    analysis' ``date`` (eventRelated takes it before computing), an :class:`EventRelatedScan` per
    analysed scan, makescm's ``apply_filtering`` and ``matlab`` (MATLAB's model: makescm without
    the detrend)."""
    params: Any
    n_scans: int
    date: str
    scans: list
    apply_filtering: bool
    matlab: bool = False
    verbose: bool = True
    save: bool = True


@dataclass(eq=False)
class EventRelatedResult:
    """What :func:`compute_event_related` returns: ``er_d``, the analysis' ``d`` (one struct per
    scan of the group, None where not analysed), and ``r2[scan]``, the r2 overlay's data, in
    scan order."""
    job: EventRelatedJob
    er_d: list
    r2: dict


def prepare_event_related(v, params, *, stimvol=None, verbose=True, save=True, matlab=False):
    """eventRelated's prepare stage (GUI thread; ``params`` checked by checkEventRelatedParams):
    for each scan the slice blocks getNumSlicesAtATime allows, loadScan's metadata, the time
    series' file and junk frames, the stim volumes -- getStimvol's, or ``stimvol`` (a list, or a
    dict keyed by scan) -- and, for a concatenation whose concatInfo holds no filterType, the
    filterType of its .mat params (:func:`scan_filter_type`). Changes nothing in the view.
    Returns an :class:`EventRelatedJob`, or None after "No stim volumes found" (the driver then
    returns None). ``matlab``: MATLAB's model (makescm without the detrend) and getStimvol's
    MATLAB behaviour (``get_stimvol(..., matlab=True)``), recorded in the job's params
    (:data:`STATISTICS_FIELD`, :data:`STATISTICS_VERSION_FIELD`)."""
    group_name = params.groupName
    group_num = job_group_num(v, group_name)
    n_scans = int(view_get(v, "nScans", group_num))
    date_string = datestr_now()
    # the record is not a parameter: the one given is replaced (GLM_v2's convention)
    params = record_statistics(params.copy(deep=False), matlab)
    scans = []
    for scan in [int(s) for s in np.ravel(np.asarray(params.scanNum, dtype=float))]:
        sp = _scan_param(params, scan)
        n_slices = int(view_get(v, "nSlices", scan, group_num))
        n_volumes = int(view_get(v, "nFrames", scan, group_num))
        dims = [int(x) for x in np.ravel(view_get(v, "dims", scan, group_num))[:3]]
        n_at_a_time, _, n_rows, precision = get_num_slices_at_a_time(n_volumes, dims)
        if n_rows != dims[0]:
            raise NotImplementedError("(eventRelated) maxBlocksize is too small to hold one slice; "
                                      "the row-by-row path is not ported. Raise the maxBlocksize "
                                      "preference.")
        this_stimvol = stimvol[scan] if isinstance(stimvol, dict) else stimvol
        if not is_empty(sp.get("preprocess")):
            raise NotImplementedError("(eventRelated) eventRelatedPreProcess is not ported; "
                                      "leave the preprocess field empty")
        template = load_scan(v, scan, group_num, 0)
        # the stim volumes do not depend on which slices are loaded, so unlike MATLAB (which
        # recomputes an identical answer for every block) work them out once for the scan
        if this_stimvol is None:
            from .stimvol import get_stimvol
            # matlab=True: getStimvol as MATLAB's (a concatenation's stimfiles taken in order...);
            # otherwise stimvol.py's defaults (its module switches)
            sv = get_stimvol(template.copy(deep=False), sp.stimvolVarInfo, v=v, scan=scan,
                             group=group_num, matlab=True if matlab else None)
            this_stimvol, stim_names = sv.stimvol, sv.stimNames
        else:
            stim_names = to_cell([f"{i + 1}"
                                  for i in range(len(_as_stimvol_list(this_stimvol)))])
        if is_empty(this_stimvol):
            mlr.warn("No stim volumes found")
            return None
        scans.append(EventRelatedScan(
            scan=scan, sp=sp, template=template,
            path=view_get(v, "tseriesPathStr", scan, group_num),
            nslices=view_get(v, "nslices", scan, group_num), n_slices=n_slices,
            junk=int(view_get(v, "junkframes", scan, group_num)), precision=precision,
            blocks=slice_blocks(n_slices, n_at_a_time), stimvol=this_stimvol,
            stim_names=stim_names,
            filter_type=scan_filter_type(v, scan, group_num, template.get("concatInfo"))))
    return EventRelatedJob(group_name=group_name, params=params, n_scans=n_scans,
                           date=date_string, scans=scans,
                           apply_filtering=bool(np.ravel(params.applyFiltering)[0]),
                           matlab=bool(matlab), verbose=verbose, save=save)


def compute_event_related(job, progress, cancelled):
    """eventRelated's compute stage: for each scan and block of slices, loadScan, makescm and
    getr2 on the job's plain data (it reads the time series itself and touches neither the view
    nor ``mlr``, core/jobs.py); the estimates stored as single precision, as MATLAB does. Polls
    ``cancelled()`` before each block. Returns an :class:`EventRelatedResult`."""
    er_d = [None] * job.n_scans
    r2 = {}
    d = None
    for s in job.scans:
        ehdr = ehdrste = thisr2 = None
        for first, last in s.blocks:
            check_cancelled(cancelled)
            d = load_scan_block(s.template, s.path, (first, last), s.precision, s.junk, s.nslices)
            d.stimvol = s.stimvol
            d.stimNames = s.stim_names
            d = make_scm(d, int(np.ceil(float(s.sp.hdrlen) / d.tr)), job.apply_filtering,
                         fix_detrend=not job.matlab, filter_type=s.filter_type)
            d = get_r2(d, verbose=job.verbose, disp=job.messages.disp, progress=_no_progress)
            ehdr = d.ehdr if ehdr is None else np.concatenate((ehdr, d.ehdr), axis=2)
            ehdrste = d.ehdrste if ehdrste is None else np.concatenate((ehdrste, d.ehdrste), axis=2)
            thisr2 = d.r2 if thisr2 is None else np.concatenate((thisr2, d.r2), axis=2)
            progress(last / s.n_slices, f"Event related analysis of scan {s.scan}")

        d.ehdr = np.asarray(ehdr, dtype=np.float32)
        d.ehdrste = np.asarray(ehdrste, dtype=np.float32)
        d.r2 = np.asarray(thisr2, dtype=np.float32)
        dim = np.asarray(d.dim, dtype=float).reshape(1, -1)
        dim[0, :3] = d.r2.shape
        d.dim = dim

        keep = MatStruct()
        for f in ("ver", "filename", "filepath", "dim", "ehdr", "ehdrste", "nhdr", "hdrlen", "tr",
                  "stimvol", "stimNames", "scm", "expname", "fullpath"):
            keep[f] = d.get(f)
        er_d[s.scan - 1] = keep
        r2[s.scan] = d.r2
    return EventRelatedResult(job, er_d, r2)


def install_event_related(v, result):
    """eventRelated's install stage (GUI thread): puts the view on the job's group, installs the
    analysis with its r2 overlay, redraws and saves ``<group>/erAnal/<saveName>.mat``. Returns
    the last scan's ``d`` with its r2 (a copy, so that attaching r2 does not change the analysis
    that was just installed)."""
    job = result.job
    params, group_name = job.params, job.group_name
    view_set(v, "groupName", group_name)
    n_scans = job.n_scans

    r2 = MatStruct()
    r2.name = "r2"
    r2.groupName = group_name
    r2.function = "eventRelated"
    r2.reconcileFunction = "defaultReconcileParams"
    r2.data = to_cell([None] * n_scans)
    r2.date = job.date
    r2.params = to_cell([None] * n_scans)
    r2.range = np.array([[0.0, 1.0]])
    r2.clip = np.array([[0.0, 1.0]])
    r2.colormap = hot(312)[-256:, :]
    r2.alpha = 1.0
    r2.colormapType = "setRangeToMax"
    r2.interrogator = "eventRelatedPlot"
    r2.mergeFunction = "defaultMergeParams"
    for s in job.scans:
        _set_cell(r2, "data", s.scan, result.r2[s.scan])
        _set_cell(r2, "params", s.scan, s.sp)

    analysis = MatStruct()
    analysis.name = params.saveName
    analysis.type = "erAnal"
    analysis.groupName = group_name
    analysis.function = "eventRelated"
    analysis.reconcileFunction = "defaultReconcileParams"
    analysis.mergeFunction = "defaultMergeParams"
    analysis.guiFunction = "eventRelatedGUI"
    analysis.params = params
    analysis.overlays = r2
    analysis.curOverlay = 1.0
    analysis.date = job.date
    analysis.d = to_cell(result.er_d)
    view_set(v, "newAnalysis", analysis)
    mlr.refresh_display(view_get(v, "viewNum"))
    if job.save:
        from ..edit.filesave import save_analysis
        save_analysis(v, analysis.name, confirm=False)

    # a copy: copy.copy on a __slots__ class would share the field dict, so attaching r2 would
    # mutate the analysis that was just installed and saved
    out = result.er_d[int(np.ravel(params.scanNum)[-1]) - 1]
    if out is not None:
        out = out.copy(deep=False)
        out.r2 = result.r2[job.scans[-1].scan]
    return out


def event_related(v, params=None, *, just_get_params=False, default_params=False, scan_list=None,
                  save=True, progress=None, stimvol=None, verbose=True, runner=None,
                  matlab=False):
    """``[view d] = eventRelated(view,params)``: run the event-related analysis and install it.

    ``stimvol`` lets a caller supply the stim volumes (a list of per-condition volume vectors, or
    a dict mapping scan number to one) instead of deriving them from the stimfiles; otherwise
    :func:`mrpytools.analysis.stimvol.get_stimvol` reads them from ``Etc``.
    Returns the ``d`` structure of the last scan (``None`` if cancelled). After the dialog,
    prepare -> compute -> install in this thread (``progress(text, fraction)`` per slice block,
    mlr.progress by default) -- or, given a job ``runner`` (core/jobs.py; the GUI passes its own),
    compute in the background: the started job is returned at once and the runner installs the
    result when it ends.

    ``matlab=True``: MATLAB's model -- makescm filters and projects the columns without the
    detrend concatTSeries applied to the data (module docstring) -- and getStimvol's MATLAB
    behaviour (analysis/stimvol.py ``get_stimvol(..., matlab=True)``: a concatenation's
    stimfiles taken in order, also when a run has none), recorded as
    ``params.mrpytoolsStatistics`` 'matlab' ('corrected' by default) with
    ``params.mrpytoolsStatisticsVersion`` (:data:`STATISTICS_VERSION`).
    """
    progress = old_style_progress(progress)
    if params is None:
        group_name = view_get(v, "groupName")
        if mlr.eventrelated_dialog is not None:
            params = mlr.eventrelated_dialog(group_name, scan_list, default_params)
        else:
            params = event_related_gui(v, group_name, scan_list, use_default=default_params)
        if params is None:
            mlr.disp("eventRelated cancelled")
            return None
    params = check_eventrelated_params(params)
    if just_get_params:
        return params
    if "applyFiltering" not in params:
        params.applyFiltering = 0.0
    if not is_empty(params.get("inplaceConcat")) and bool(np.ravel(params.inplaceConcat)[0]):
        raise NotImplementedError("(eventRelated) inplaceConcat is handled by eventRelatedMultiple, "
                                  "which is not ported")
    job = prepare_event_related(v, params, stimvol=stimvol, verbose=verbose, save=save,
                                matlab=matlab)
    if job is None:
        return None
    return run_task(Task("eventRelated", v, job, compute_event_related, install_event_related),
                    runner, progress)


def _set_cell(overlay, field, scan, value):
    c = overlay[field]
    c = c.copy()
    c[0, scan - 1] = value
    overlay[field] = c
