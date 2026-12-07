"""GLM_v2's parameter dialogs (Plugin/GLM_v2/newGlmAnalysis), line by line:
``glmAnalysisGUI.m`` (the whole dialog loop), ``getGlmScanParamsGUI.m`` (with tryPreProcess),
``getGlmEVParamsGUI.m`` (with convertStimToEVmatrix and plotExperimentalDesign, the Show Design
button), ``getGlmTestParamsGUI.m`` and ``getGlmAdvancedStatisticParamsGUI.m``.

What the driver (glmAnalysis) and View/Modify Params & Recompute call::

    params = glm_analysis_gui(v, params=None, group_name=None, scan_list=None,
                              default_params=False, fix_contingent_popups=True, matlab=False,
                              matlab_stimvol=None, save_name=None)

MATLAB's ``params = glmAnalysisGUI('thisView',v,'params',params,'groupName',groupName,
'scanList',scanList,'defaultParams',defaultParams)``: the analysis' params struct (a MatStruct
with MATLAB's fields -- groupName, saveName, hrfModel, analysisVolume, spatialSmoothing, ...,
hrfParams, scanNum, scanParams (a 1 x nScans cell: an object ndarray, None for the scans not
analysed), numberEVs, EVnames, contrasts, restrictions (an n x 1 cell), fTestNames, the test and
advanced-statistics fields, paramInfo -- exactly the fields MATLAB's params get), or None when the
user cancels. ``default_params``: no dialog, every one answered with its defaults (mrParamsDefault)
-- scripts, and glmAnalysis's ``defaultParams``. ``params``: the params to start from (a saved
analysis' for Recompute: old ones are brought up to date by convertOldGlmParams).
``fix_contingent_popups``: mrParamsDefault's handling of a popup contingent on another field
(phaseNum by taskNum) -- the default answers as the dialog shows it, False as MATLAB's
mrParamsDefault (glmAnalysis' ``matlab=True``; docs/differences.md). ``matlab``: the statistics
the analysis will be computed with (glmAnalysis' ``matlab``, Recompute's record): Show Design
draws the design that analysis gets -- MATLAB's makeDesignMatrix (events spilling into the next
run, no detrend) with ``matlab=True``, the port's otherwise (analysis.py statistics_switches) --
and getStimvol runs as MATLAB's (``get_stimvol(..., matlab=True)``) with it;
``matlab_stimvol`` decides getStimvol alone (None: as ``matlab``; roisConfidenceInterval's
dialogs on an analysis MATLAB made). The saveName (the user's decision, 2026-12-06): a name given
is kept -- MATLAB replaces it by the current analysis' name, as ``matlab=True`` does --,
``save_name`` is Recompute's (the analysis' own name), and a dialog refuses a name that is not a
MATLAB variable name (:data:`SAVE_NAME_RULE`; the driver refuses it in script mode).

The dialogs go through ``mlr.ui`` (params_dialog, select_from_list, warn, info_dialog,
show_figure); nothing here imports Qt. Each answer is turned into the struct MATLAB's own
mrParamsDialog returns (core/paramsinfo.py mr_params_get: disabled fields ``[]``, numbers as the
fields show them, a string array's empty names dropped) and the structs are combined with
mrParamsCopyFields, so the params carry MATLAB's ``paramInfo`` too.

MATLAB's back/cancel semantics: Cancel (or Esc) in a dialog goes back one step -- to the dialog
before it -- and the window's close button abandons the whole analysis (MATLAB's mrParamsDialog
returns ``[]`` for the one and ``zeros(0,1)`` for the other; here a sub-dialog returns None for the
one and :data:`CLOSED` for the other, and gui/paramsdialog.py notes which happened:
core/paramsinfo.py last_dialog_end). The main dialog's Cancel and close both cancel.

Not ported -- correlated-noise correction (covCorrection), spatial smoothing, the saturation
(non-linearity) correction, bootstrap and permutation tests, resample-based FWE adjustments,
bootstrap confidence intervals, TFCE, and the FSL FLOBS HRF model (hrfFslFlobs): their fields and
rows stay MATLAB's (params round-trip with MATLAB's), but choosing one in a dialog warns "... is not
ported yet" and shows the dialog again with the choice reset, as MATLAB's own checks bring a
dialog back (glmAnalysisGUI.m:155-161) -- the advanced statistics menu too when the statistics
menu did not ask for it (params that ask for bootstrap tests, a Recompute), so that a reset is
always seen; wherever no dialog can show it -- script mode (``default_params``, also once
glmAnalysisGUI turns it on for a design without contrasts or F-tests, glmAnalysisGUI.m:280), or
no GUI to ask -- params that ask for one raise NotImplementedError: the analysis would silently
be another one.

Script mode: MATLAB's loops ask again whenever a check fails; with the defaults as the answer
(``default_params``, or no GUI: core/ui.py's UserInterface answers every dialog with its defaults)
the answer never changes, so where MATLAB would ask again -- or, in glmAnalysisGUI, go back to a
dialog that cannot change -- and hang, the port returns None (cancelled) after the warning. (Not
an exception: None after a warning is what glmAnalysisGUI returns for other bad input too -- no
stimfile, a frame period that differs between scans --, the driver stops on it, and the
reference test compares it with MATLAB's refusals; only an option that cannot be computed
raises.)
"""

from __future__ import annotations

import functools
import inspect
import re

import numpy as np

from ...core.mlr import mlr
from ...core.mlrutil import fix_bad_chars, str2num
from ...core.paramsinfo import (DIALOG_CLOSED, last_dialog_end, mr_params_copy_fields,
                                mr_params_default, mr_params_get, mr_params_remove_field,
                                reset_dialog_end)
from ...core.prefs import get_pref
from ...core.selectinlist import PRESELECTED, select_in_list
from ...core.view import view_get
from ...io.matfile import MatStruct, MatStructArray, is_empty
from ...mlab import as_cell_items, cell_items, cell_row, iscell, mround, num2str
from ..stimvol import get_stimvol

__all__ = ["glm_analysis_gui", "get_glm_scan_params_gui", "get_glm_ev_params_gui",
           "get_glm_test_params_gui", "get_glm_advanced_statistic_params_gui",
           "convert_stim_to_ev_matrix", "plot_experimental_design", "design_matrix_panel",
           "design_matrix_legend", "design_matrix_figure", "DESIGN_GRID", "try_pre_process",
           "event_related_pre_process", "CLOSED", "HRF_MODEL_MENU", "NOT_PORTED",
           "HIGHPASS_DESIGN_HELP_ADDITION", "numeric_matrix", "restriction_cell",
           "save_name_problem", "SAVE_NAME_RULE"]


class _Closed:
    """MATLAB's ``zeros(0,1)``: a dialog closed with its window's close button (empty, like
    ``[]``, but ``size(x,2)`` is 1: the caller gives up instead of going back)."""

    def __bool__(self):
        return False

    def __repr__(self):
        return "CLOSED"


#: What a sub-dialog returns when its window's close button was pressed (MATLAB's zeros(0,1));
#: None is MATLAB's [] -- Cancel: go back one step.
CLOSED = _Closed()

#: glmAnalysisGUI's HRF model menu (glmAnalysisGUI.m:97); hrfFslFlobs is not ported.
HRF_MODEL_MENU = ["hrfDoubleGamma", "hrfFslFlobs", "hrfDeconvolution", "hrfBoxcar"]

#: The options a dialog refuses, by field: (what the warning calls it, the value it is reset to).
NOT_PORTED = {
    "covCorrection": ("Correlated-noise correction (covCorrection)", 0.0),
    "spatialSmoothing": ("Spatial smoothing (spatialSmoothing > 0)", 0.0),
    "nonLinearityCorrection": ("The saturation (non-linearity) correction "
                               "(nonLinearityCorrection)", 0.0),
    "bootstrapTests": ("Bootstrap tests (bootstrapTests)", 0.0),
    "permutationTests": ("Permutation tests (permutationTests)", 0.0),
    "bootstrapFweAdjustment": ("Bootstrap-based FWE adjustment (bootstrapFweAdjustment)", 0.0),
    "permutationFweAdjustment": ("Permutation-based FWE adjustment (permutationFweAdjustment)",
                                 0.0),
    "bootstrapIntervals": ("Bootstrap confidence intervals (bootstrapIntervals)", 0.0),
    "TFCE": ("Threshold-free cluster enhancement (TFCE)", 0.0),
}
_MAIN_REFUSED = ("covCorrection", "spatialSmoothing", "nonLinearityCorrection")
_ADVANCED_REFUSED = ("covCorrection", "bootstrapTests", "permutationTests", "bootstrapFweAdjustment",
                     "permutationFweAdjustment", "bootstrapIntervals", "TFCE")
#: The port's addition to the help of the scan dialog's highpassDesign row (MATLAB's text,
#: getGlmScanParamsGUI.m:183, then this one; it is saved in the analysis' paramInfo with it):
#: the switch also applies concatTSeries' detrend to the design (docs/differences.md "The model
#: detrended like the data")
HIGHPASS_DESIGN_HELP_ADDITION = (" (mrPyTools: also the linear detrend concatTSeries applied to "
                                 "each run before its filter -- unless the analysis reproduces "
                                 "MATLAB, matlab=True)")


# ==============================================================================================
# MATLAB helpers
# ==============================================================================================
def _not_defined(s, name) -> bool:
    """fieldIsNotDefined(s, name): the field is missing or empty."""
    return not isinstance(s, MatStruct) or name not in s or is_empty(s[name])


def _struct(s) -> MatStruct:
    """A struct to change: a shallow copy of ``s`` (MATLAB passes structs by value), a new one
    for [] (MATLAB creates a struct by assigning a field)."""
    if isinstance(s, MatStruct):
        return s.copy(deep=False)
    if isinstance(s, MatStructArray) and s.size == 1:
        return s[0].copy(deep=False)
    if isinstance(s, dict):
        return MatStruct(dict(s))
    return MatStruct()


def _copy_fields(s1, s2) -> MatStruct:
    """copyFields(struct1, struct2): every field of struct1 into a copy of struct2."""
    out = _struct(s2)
    for k, val in s1.items():
        out[k] = val
    return out


def _put_on_top(top, lst) -> list:
    """putOnTopOfList(topVal, inList): ``top`` first, then the other entries (isequal)."""
    items = [] if lst is None or (not isinstance(lst, str) and is_empty(lst)) else \
        as_cell_items(lst)
    if top is None or (isinstance(top, (str, np.ndarray, list, tuple)) and is_empty(top)):
        return list(items)
    return [top] + [x for x in items if not _isequal(x, top)]


def _isequal(a, b) -> bool:
    if isinstance(a, str) or isinstance(b, str):
        return isinstance(a, str) and isinstance(b, str) and a == b
    try:
        return bool(np.array_equal(np.asarray(a, dtype=float), np.asarray(b, dtype=float),
                                   equal_nan=True))
    except (TypeError, ValueError):
        return a == b


def _num(x) -> float:
    if isinstance(x, (bool, np.bool_)):
        return float(x)
    return float(np.ravel(np.asarray(x, dtype=float))[0])


def _true(x) -> bool:
    """A MATLAB condition on a scalar field (empty is false)."""
    if x is None or (not isinstance(x, (int, float, bool, np.generic)) and is_empty(x)):
        return False
    if isinstance(x, str):
        return True
    return bool(np.all(np.asarray(x, dtype=float) != 0))


def _scans(x) -> list:
    """params.scanNum as 1-based ints."""
    if x is None or is_empty(x):
        return []
    return [int(round(v)) for v in np.ravel(np.asarray(x, dtype=float))]


def _row(scans):
    """Scan numbers as MATLAB holds them: a double for one (as a MAT file reads back), else a
    1 x n row."""
    a = np.asarray(list(scans), dtype=float).reshape(1, -1)
    return float(a[0, 0]) if a.size == 1 else a


def _cell_list(c) -> list:
    """A cell (scanParams, stimNames ...) as a Python list (copy)."""
    if c is None or (isinstance(c, str) and c == ""):
        return []
    if isinstance(c, np.ndarray) and c.dtype != object:
        return [] if c.size == 0 else [c]
    return list(cell_items(c)) if iscell(c) else [c]


def _cellstr(c) -> list:
    return [str(x) for x in _cell_list(c)]


def _numel(x) -> int:
    if x is None:
        return 0
    if isinstance(x, str):
        return len(x)
    if iscell(x):
        return len(cell_items(x))
    return int(np.size(x))


def _shape(x) -> tuple:
    """MATLAB size of a numeric value (2-D); a Python list numpy cannot make rectangular (rows of
    different lengths) is MATLAB's 1 x n cell."""
    if x is None or (isinstance(x, str) and x == ""):
        return (0, 0)
    if isinstance(x, str):
        return (1, len(x))
    try:
        a = np.asarray(x)
    except ValueError:                                # (ragged rows: a cell in MATLAB)
        return (1, len(x)) if isinstance(x, (list, tuple)) else (1, 1)
    if a.ndim == 0:
        return (1, 1)
    if a.ndim == 1:
        return (1, a.shape[0])
    return a.shape[:2]


def _matrix(x) -> np.ndarray:
    """A numeric value as a 2-D float array (a scalar 1x1, [] 0x0, a vector a row)."""
    if x is None or (isinstance(x, str) and x == ""):
        return np.zeros((0, 0))
    a = np.asarray(x, dtype=float)
    if a.ndim == 0:
        return a.reshape(1, 1)
    if a.ndim == 1:
        return a.reshape(1, -1)
    return a


def _isnumeric(x) -> bool:
    if x is None:
        return True                                   # [] is numeric
    if isinstance(x, (bool, np.bool_, str)):
        return False
    if isinstance(x, (int, float, np.integer, np.floating)):
        return True
    return isinstance(x, np.ndarray) and x.dtype.kind in "biuf"


def _numeric_sequence_as_matrix(params, name):
    """``params`` with the field ``name`` -- when a script gave it as a Python list or tuple of
    numbers (a row, or rows of equal length), or it is the MATLAB cell such a list was saved as
    (an analysis the port saved before 2026-12-06) -- as the 2-D float matrix MATLAB holds
    (MATLAB has no lists: a numeric literal is a matrix; :func:`numeric_matrix`). Anything else
    is left as it is (text, ragged rows: MATLAB's rules follow)."""
    x = params.get(name) if isinstance(params, MatStruct) and name in params else None
    if isinstance(x, np.ndarray) and x.dtype == object:
        if x.size == 0:
            return params
    elif not isinstance(x, (list, tuple)) or not x:
        return params
    try:
        a = numeric_matrix(x, name)
    except ValueError:                                # ragged, or not numbers: MATLAB's rules
        return params
    params = _struct(params)
    params[name] = a
    return params


def _text_in(x, depth=0):
    """The first text found in a list, tuple or cell (two levels deep: a cell of rows), or None
    (np.asarray would read '1' as the number 1)."""
    if isinstance(x, str):
        return x
    if depth > 2 or not iscell(x):
        return None
    for item in as_cell_items(x):
        t = _text_in(item, depth + 1)
        if t is not None:
            return t
    return None


def numeric_matrix(x, what):
    """``x`` -- a script's value for one of GLM_v2's numeric matrices (the contrasts, a
    restriction matrix, componentsToTest, a scan's stimToEVmatrix) -- as the 2-D float matrix
    MATLAB holds: a number is 1 x 1; a row of numbers (a list, a tuple, a 1-D array) 1 x n; rows
    of numbers of equal length (lists, tuples, 1-D or 1 x n arrays) one row each; a MATLAB cell
    of numbers or of such rows (what a Python list becomes once saved and read back) the same;
    None stays None and an empty list is MATLAB's [] (0 x 0). Python's lists and tuples are
    saved as MATLAB cells, which neither MATLAB nor mrPyTools can use as a matrix. Raises
    ValueError naming ``what`` for text, a struct, rows of different lengths, values that are not
    numbers and arrays of more than two dimensions."""
    if x is None:
        return None
    if isinstance(x, str) or (isinstance(x, np.ndarray) and x.dtype.kind in "USa"):
        raise ValueError(f"{what} is text ({x!r}), not a matrix of numbers")
    if isinstance(x, (MatStruct, MatStructArray, dict)):
        raise ValueError(f"{what} is a struct, not a matrix of numbers")
    if isinstance(x, (list, tuple)) and len(x) == 0:
        return np.zeros((0, 0))
    text = _text_in(x)
    if text is not None:
        raise ValueError(f"{what} holds text ({text!r}), not only numbers")
    a = None
    try:
        a = np.asarray(x, dtype=float)
    except (TypeError, ValueError):
        a = None
    if a is not None and a.ndim == 3 and a.shape[1] == 1:
        a = a[:, 0, :]                                   # rows given as 1 x n arrays
    if a is None and iscell(x):
        # a cell (or list) of rows: MATLAB's cell2mat of 1 x n rows, in the cell's order
        rows = []
        for k, item in enumerate(as_cell_items(x)):
            try:
                r = np.asarray(item, dtype=float)
            except (TypeError, ValueError):
                raise ValueError(f"{what} holds a value that is not a row of numbers (item "
                                 f"{k + 1}: {item!r})") from None
            if r.ndim > 2 or (r.ndim == 2 and r.shape[0] != 1):
                raise ValueError(f"{what} holds a {' x '.join(map(str, r.shape))} array where "
                                 "a row of numbers was expected (item %d)" % (k + 1))
            rows.append(r.ravel())
        lengths = [r.size for r in rows]
        if len(set(lengths)) > 1:
            raise ValueError(f"{what} has rows of different lengths ({lengths}): a matrix's rows "
                             "all have one number per column")
        a = np.vstack(rows) if rows else np.zeros((0, 0))
    if a is None:
        raise ValueError(f"{what} is not a matrix of numbers ({x!r})")
    if a.ndim > 2:
        raise ValueError(f"{what} has {a.ndim} dimensions ({' x '.join(map(str, a.shape))}): "
                         "a matrix has two")
    return _matrix(a)


def restriction_cell(x, what="params.restrictions"):
    """``x`` -- a script's F-test restrictions -- as MATLAB's n x 1 cell of 2-D float matrices
    (getGlmTestParamsGUI's ``restrictions{k,1}``): a list, a tuple or a cell holds one restriction
    matrix per F-test, each read by :func:`numeric_matrix` (a flat list of numbers is one-number
    matrices, MATLAB's ``{1, -1, 0}``); a numeric array alone is one F-test; an empty list or
    cell no F-test (MATLAB's {}); None stays None. Raises ValueError for text, a struct or a
    matrix :func:`numeric_matrix` refuses."""
    if x is None:
        return None
    if isinstance(x, str) or isinstance(x, (MatStruct, MatStructArray, dict)):
        raise ValueError(f"{what} is {'text' if isinstance(x, str) else 'a struct'}, not a list "
                         "of restriction matrices (one per F-test)")
    if isinstance(x, np.ndarray) and x.dtype != object:
        items = [] if x.size == 0 else [x]
    else:
        items = list(as_cell_items(x))
    mats = []
    for k, m in enumerate(items):
        mat = numeric_matrix(m, f"F-test {k + 1}'s restriction matrix ({what}[{k}])")
        mats.append(np.zeros((0, 0)) if mat is None else mat)
    return _column_cell(mats)


#: MATLAB's keywords (iskeyword): not variable names
_MATLAB_KEYWORDS = frozenset((
    "break", "case", "catch", "classdef", "continue", "else", "elseif", "end", "for", "function",
    "global", "if", "otherwise", "parfor", "persistent", "return", "spmd", "switch", "try",
    "while"))

#: what a GLM analysis' saveName must be, said by the refusals (the user's decision, 2026-12-06)
SAVE_NAME_RULE = ("the analysis is saved as <group>/<type>/<saveName>.mat holding a MATLAB "
                  "variable of that name, so saveName must be a MATLAB variable name: a letter, "
                  "then letters, digits or underscores, at most 63 characters")


def save_name_problem(name):
    """Why ``name`` cannot be a GLM analysis' saveName (:data:`SAVE_NAME_RULE`; MATLAB's
    isvarname), or None when it can."""
    if name is None or (not isinstance(name, str) and is_empty(name)):
        return "it is empty"
    if not isinstance(name, str):
        return f"it is not text ({type(name).__name__})"
    if name == "":
        return "it is empty"
    if len(name) > 63:
        return f"it has {len(name)} characters"
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name):
        return "it is not a MATLAB variable name"
    if name in _MATLAB_KEYWORDS:
        return "it is a MATLAB keyword"
    return None


def _scan_params_list(params, n_scans=None) -> list:
    """params.scanParams as a list (a cell; None for the empty entries)."""
    sp = params.get("scanParams") if isinstance(params, MatStruct) else None
    out = [None if (x is None or (not isinstance(x, MatStruct) and is_empty(x))) else x
           for x in _cell_list(sp)]
    if n_scans is not None and len(out) < n_scans:
        out += [None] * (n_scans - len(out))
    return out


def _interactive() -> bool:
    """Whether ``mlr.ui`` asks someone: a GUI's dialogs (or a test's scripted answers) rather
    than core/ui.py's UserInterface, which answers every dialog with its defaults -- then a
    dialog asked again gives the same answer, and MATLAB's loops would never end."""
    from ...core.ui import UserInterface
    fn = getattr(mlr.ui, "params_dialog", None)
    return getattr(fn, "__func__", None) is not UserInterface.params_dialog


def _ask(params_info, title, use_default, fix_contingent_popups=True):
    """``if useDefault, mrParamsDefault(paramsInfo), else mrParamsDialog(paramsInfo, title)``:
    MATLAB's struct (with paramInfo, the paramsInfo as given in both cases), None for Cancel,
    :data:`CLOSED` for the close button. ``fix_contingent_popups`` goes to mrParamsDefault
    (core/paramsinfo.py: False is MATLAB's first entry of the first list); a dialog answers as
    it shows itself, which is MATLAB's dialog either way."""
    if use_default:
        return mr_params_default(params_info, fix_contingent_popups=fix_contingent_popups)
    reset_dialog_end()
    values = mlr.ui.params_dialog(title, params_info, None, modal=True)
    if values is None:
        return CLOSED if last_dialog_end() == DIALOG_CLOSED else None
    return mr_params_get(params_info, dict(values))


def _empty(x) -> bool:
    """MATLAB isempty of a dialog's answer: None (Cancel) or CLOSED."""
    return x is None or x is CLOSED


def _refuse(names, params, where, raises):
    """The options of ``names`` that ``params`` asks for and that are not ported: NotImplementedError
    if ``raises`` (script mode: a params struct asked for them); otherwise a warning each and
    ``params`` with them reset (the caller shows its dialog again). Returns (params, refused)."""
    asked = [n for n in names if n in params and _true(params[n])]
    if not asked:
        return params, False
    if raises:
        raise NotImplementedError(f"({where}) " + "; ".join(f"{NOT_PORTED[n][0]} is not ported yet"
                                                         for n in asked))
    params = _struct(params)
    for n in asked:
        mlr.warn(f"({where}) {NOT_PORTED[n][0]} is not ported yet")
        params[n] = NOT_PORTED[n][1]
    return params, True


def _feval_hrf(name, hrf_params, sample_duration, sample_delay, default_params, nargout):
    """``feval(params.hrfModel, params.hrfParams, sampleDuration, sampleDelay, defaultParams)``
    through the core's HRF models (analysis/glmv2/hrf.py feval_hrf): (params, hrf), (None, None)
    when the model's dialog is cancelled."""
    from .hrf import feval_hrf
    kwargs = {}
    if "nargout" in inspect.signature(feval_hrf).parameters:
        kwargs["nargout"] = nargout
    p, hrf = feval_hrf(name, hrf_params, sample_duration, sample_delay, default_params, **kwargs)
    if nargout == 1 and p is not None and "maxModelHrf" in p and "nargout" not in kwargs:
        # a one-output call returns before getModelHrf adds maxModelHrf (hrfDoubleGamma.m:62)
        p = _struct(p)
        p.rmfield("maxModelHrf")
    return p, hrf


def _task_list(task) -> list:
    """``cellArray(stimfile{1}.task, 2)``: the tasks, each a list of its phases."""
    items = as_cell_items(task)
    if items and iscell(items[0]):
        return [as_cell_items(t) for t in items]
    return [items]


def _cell_literal_text(varname) -> str:
    """getGlmScanParamsGUI.m:156-170: a cell varname as the text of a MATLAB cell literal
    ({'a','b'} / {{'a','b'},'c'})."""
    text = "{"
    for item in cell_items(varname):
        if iscell(item):
            text += "{"
            for sub in cell_items(item):
                text += "'" + str(sub) + "',"
            text = text[:-1] + "},"
        else:
            text += "'" + str(item) + "',"
    return text[:-1] + "}"


def _eval_cell_literal(text):
    """``eval(varname)`` of a cell literal of strings ({'a','b'}, {{'a','b'},'c'}): nested lists
    of str. Anything else raises ValueError, as MATLAB's eval of it would error (or give
    numbers, which no varname is)."""
    pos = 0

    def skip():
        nonlocal pos
        while pos < len(text) and text[pos] in " \t,":
            pos += 1

    def parse():
        nonlocal pos
        skip()
        if pos >= len(text):
            raise ValueError(f"(getGlmScanParamsGUI) cannot evaluate varname {text!r}")
        if text[pos] == "{":
            pos += 1
            out = []
            while True:
                skip()
                if pos >= len(text):
                    raise ValueError(f"(getGlmScanParamsGUI) cannot evaluate varname {text!r}")
                if text[pos] == "}":
                    pos += 1
                    return out
                out.append(parse())
        if text[pos] == "'":
            pos += 1
            s = ""
            while True:
                if pos >= len(text):
                    raise ValueError(f"(getGlmScanParamsGUI) cannot evaluate varname {text!r}")
                if text[pos] == "'":
                    if pos + 1 < len(text) and text[pos + 1] == "'":
                        s += "'"
                        pos += 2
                        continue
                    pos += 1
                    return s
                s += text[pos]
                pos += 1
        raise ValueError(f"(getGlmScanParamsGUI) cannot evaluate varname {text!r}")

    value = parse()
    skip()
    if pos != len(text):
        raise ValueError(f"(getGlmScanParamsGUI) cannot evaluate varname {text!r}")
    return value


def _subset_box_text(dims) -> str:
    """``['[1 ' num2str(dims(1)) ';1 ' num2str(dims(2)) ';1 ' num2str(dims(3)) ']']``."""
    d = np.ravel(np.asarray(dims, dtype=float))
    return "[1 " + num2str(d[0]) + ";1 " + num2str(d[1]) + ";1 " + num2str(d[2]) + "]"


# ==============================================================================================
# getStimvol / eventRelatedPreProcess for the dialogs
# ==============================================================================================
def _get_stimvol(d, var, need_durations=True):
    """Kept for plot/roiconfidence.py, which imports it: ``getStimvol(d, scanParams)`` is
    analysis/stimvol.py's :func:`~mrpytools.analysis.stimvol.get_stimvol`, which takes GLM_v2's
    timing fields (supersamplingMode, stimDurationMode, the supersampling factors) itself.
    ``need_durations`` is ignored."""
    return get_stimvol(d, var)


def event_related_pre_process(d, type_, verbose=True):
    """``[d, failure] = eventRelatedPreProcess(d, type, verbose)`` (Analysis/EventRelated): an
    empty ``type`` does nothing; 'stimvolShift=n' shifts every stimvol by n volumes, 'tr=x' sets
    d.tr. MATLAB also runs a MATLAB function named by ``type`` (or 'run=fun(args)') on d: that
    cannot run here and raises NotImplementedError; any other text warns "Could not run pre process
    function" and fails (``failure`` 1), as MATLAB does for a name it cannot find. Returns
    ``(d, failure)``; the caller's d is not changed."""
    if type_ is None or (isinstance(type_, str) and type_ == "") or is_empty(type_):
        return d, 0
    type_ = str(type_)
    failure = 0
    is_run_function_name = True
    d = d.copy(deep=False)

    def fieldstr(name):
        k = type_.find(name + "=")
        if k < 0:
            return ""
        val = type_[k:]
        val = val[val.find("=") + 1:]
        if " " in val:
            val = val[:val.find(" ")]
        return val

    shift = str2num(fieldstr("stimvolShift")) if fieldstr("stimvolShift") else None
    if shift is not None:
        mlr.disp("Shifting by %i volumes" % int(_num(shift)))
        d.stimvol = [np.asarray(s, dtype=float) + _num(shift) for s in _cell_list(d.stimvol)]
        is_run_function_name = False
    tr = str2num(fieldstr("tr")) if fieldstr("tr") else None
    if tr is not None:
        mlr.disp("Setting TR to %0.2f" % _num(tr))
        d.tr = _num(tr)
        is_run_function_name = False
    run_name = fieldstr("run")
    if not run_name and re.fullmatch(r"[A-Za-z]\w*(\.m)?", type_.strip()):
        run_name = type_.strip()                    # `exist(type,'file')`: a MATLAB function
    if is_run_function_name and not run_name:
        mlr.warn(f"(eventRelatedPreProcess) Could not run pre process function {type_}")
        failure = 1
    if run_name:
        raise NotImplementedError(f"(eventRelatedPreProcess) running the MATLAB pre-processing "
                                  f"function '{run_name}' is not ported")
    return d, failure


def try_pre_process(scan_params, d, matlab_stimvol=False):
    """``preprocess = tryPreProcess(scanParams, d)`` (getGlmScanParamsGUI.m:283-295), the scan
    dialog's callback for its preprocess field: runs getStimvol (MATLAB's with
    ``matlab_stimvol``) and the pre-processing on ``d`` with the dialog's current params and
    warns if that fails (then returns None, MATLAB's []; otherwise nothing, as MATLAB leaves the
    output unset)."""
    failure = 0
    if not _not_defined(scan_params, "preprocess"):
        try:
            d = get_stimvol(d, scan_params, matlab=_stimvol_mode(matlab_stimvol))
            d, failure = event_related_pre_process(d, scan_params.preprocess)
        except (NotImplementedError, ValueError) as e:
            mlr.warn(f"(getScanParamsGUI) {e}")
            failure = 1
    if failure:
        mlr.warn("(getScanParamsGUI) There was a problem running pre-processing function "
                 f"{scan_params.preprocess}")
        return None
    return None


def _stimvol_mode(matlab_stimvol):
    """get_stimvol's ``matlab``: True for MATLAB's getStimvol, None (stimvol.py's defaults and
    module switches) otherwise."""
    return True if matlab_stimvol else None


def _preprocess_callback(params_info_ref, d, values, matlab_stimvol=False):
    """The preprocess field's callback: MATLAB calls tryPreProcess(mrParamsGet(vars), d) with the
    dialog's parsed entries (gParams.vars)."""
    try_pre_process(mr_params_get(params_info_ref[0], values, parsed_info=True), d,
                    matlab_stimvol)


# ==============================================================================================
# glmAnalysisGUI.m
# ==============================================================================================
def glm_analysis_gui(v=None, params=None, *, group_name=None, scan_list=None,
                     default_params=False, fix_contingent_popups=True, matlab=False,
                     matlab_stimvol=None, save_name=None):
    """``params = glmAnalysisGUI('thisView',v,'params',params,'groupName',groupName,
    'scanList',scanList,'defaultParams',defaultParams)``: the GLM analysis' parameters, asked in
    MATLAB's order -- the analysis dialog 'GLM parameters', the HRF model's own dialog, the scans
    (selectInList, when the group has several and ``scan_list`` is not given), 'Set Scan
    Parameters' per scan, 'Set design parameters', the statistics menu and, if asked for there,
    the advanced statistics menu. Returns the params (module docstring) or None (cancelled).

    ``fix_contingent_popups`` (passed to every dialog's mrParamsDefault, core/paramsinfo.py
    mr_params_default): with ``default_params`` a popup contingent on another field -- the scan
    dialog's phaseNum by taskNum -- answers as the dialog shows it, the first entry of its
    control's list (the stored phase); False reproduces MATLAB's mrParamsDefault, the first
    entry of the *first* list (docs/differences.md; glmAnalysis' ``matlab=True`` passes False).
    ``matlab`` / ``matlab_stimvol``: the statistics the analysis gets, for Show Design and
    getStimvol (module docstring); ``matlab`` also gives MATLAB's saveName and the statistics
    menu's silence (below).

    saveName (FIX, the user's decision of 2026-12-06): a saveName given in ``params`` is kept
    -- MATLAB replaces it by the view's current analysis' name (glmAnalysisGUI.m:37-41), '' in a
    view without one (the whole computation then runs before saveAnalysis fails on the name) and
    an erAnal's name when one is current (the GLM replaces it in the view); ``matlab=True``
    keeps MATLAB's replacement. ``save_name``: the name to start from whatever ``params`` say --
    View/Modify Params & Recompute passes the analysis' own name (ignored with ``matlab``: MATLAB's
    replacement gives the current analysis' name there). Without either: 'GLM'. A name that is
    not a MATLAB variable name (:data:`SAVE_NAME_RULE`) is refused: in a dialog with a warning
    and the dialog again; in script mode the driver refuses it before computing (analysis.py)."""
    from ...core.view import new_view
    from .design import convert_old_glm_params

    default_params = bool(default_params)                               # glmAnalysisGUI.m:14
    fix_popups = bool(fix_contingent_popups)
    matlab = bool(matlab)
    matlab_stimvol = matlab if matlab_stimvol is None else bool(matlab_stimvol)
    if v is None:
        v = new_view()                                                  # :15
    if params is None or (not isinstance(params, (MatStruct, MatStructArray, dict))
                          and is_empty(params)):
        params = MatStruct()                                            # :16
    params = _struct(params)
    if group_name is None or is_empty(group_name):
        group_name = view_get(v, "groupName")                           # :17
    scan_list = None if scan_list is None or is_empty(scan_list) else _scans(scan_list)

    params = convert_old_glm_params(params)                             # :20
    params = _struct(params)
    if "tseriesFile" in params:                                         # :23-25
        params = mr_params_remove_field(params, "tseriesFile")

    if "hrfParams" not in params:                                       # :28-30
        params.hrfParams = MatStruct()
    if _not_defined(params, "groupName"):                               # :31-33
        params.groupName = group_name
    if _not_defined(params, "scanNum"):                                 # :34-36
        params.scanNum = None
    if save_name is not None and not matlab:
        params.saveName = save_name                     # (Recompute: the analysis' own name)
    elif _not_defined(params, "saveName"):                              # :37-41
        params.saveName = "GLM"
    elif matlab:
        # MATLAB's (matlab=True): a saveName given is replaced by the current analysis' name
        params.saveName = view_get(v, "analysisName")
    # (otherwise -- FIX -- a saveName given is kept)
    if _not_defined(params, "hrfModel"):                                # :42-44
        params.hrfModel = "hrfDoubleGamma"
    n_rois = int(view_get(v, "numberOfRois") or 0)                      # :45
    n_visible_rois = len(_cell_list(view_get(v, "visibleRois")))        # :46
    if _not_defined(params, "analysisVolume"):                          # :47-62
        params.analysisVolume = "Whole volume"
    else:
        if params.analysisVolume == "Loaded ROI(s)" and not n_rois:
            mlr.warn("(glmAnalysisGUI) No ROI loaded, switching to Whole Volume")
            params.analysisVolume = "Whole volume"
        if params.analysisVolume == "Visible ROI(s)" and not n_visible_rois:
            mlr.warn("(glmAnalysisGUI) No ROI is visible, switching to Whole Volume")
            params.analysisVolume = "Whole volume"
    if _not_defined(params, "spatialSmoothing"):                        # :63-68
        params.spatialSmoothing = 0.0
    if _not_defined(params, "smoothingPlane"):
        params.smoothingPlane = "Axial"
    if _not_defined(params, "covCorrection"):                           # :70-75
        params.covCorrection = 0.0
    if _not_defined(params, "covEstimationAreaSize"):
        params.covEstimationAreaSize = 20.0
    roi_names = _cellstr(view_get(v, "roinames"))                       # :76
    if _not_defined(params, "covEstimationPlane"):                      # :77-79
        params.covEstimationPlane = "Axial"
    if _not_defined(params, "covEstimationBrainMask"):                  # :80-85
        params.covEstimationBrainMask = "None"
    elif str(params.covEstimationBrainMask) not in roi_names:
        # (MATLAB quirk kept: also says so for 'None', which is not an ROI name)
        mlr.warn("(glmAnalysisGUI) covariance estimation ROI mask "
                 f"{params.covEstimationBrainMask} is not loaded, switching to no brain mask")
        params.covEstimationBrainMask = "None"
    if _not_defined(params, "nonLinearityCorrection"):                  # :87-92
        params.nonLinearityCorrection = 0.0
    if _not_defined(params, "saturationThreshold"):
        params.saturationThreshold = 2.0

    ask_for_params = True                                               # :94
    group_names = _put_on_top(params.groupName, view_get(v, "groupNames"))          # :96
    hrf_model_menu = _put_on_top(params.hrfModel, HRF_MODEL_MENU)                   # :97
    analysis_volume_menu = ["Whole volume"]                                         # :98-106
    if n_rois:
        analysis_volume_menu.append("Loaded ROI(s)")
    if n_visible_rois:
        analysis_volume_menu.append("Visible ROI(s)")
    analysis_volume_menu.append("Subset box")
    analysis_volume_menu = _put_on_top(params.analysisVolume, analysis_volume_menu)
    smoothing_plane_menu = _put_on_top(params.smoothingPlane, ["Sagittal", "Axial", "Coronal", "3D"])
    cov_plane_menu = _put_on_top(params.covEstimationPlane, ["Sagittal", "Axial", "Coronal"])
    cov_mask_menu = _put_on_top(params.covEstimationBrainMask, ["None"] + roi_names)

    def script_mode():
        """MATLAB's loops would ask again with the same answer (or hang): give up instead."""
        return default_params or not _interactive()

    while ask_for_params:                                               # :112
        # the options not ported raise (rather than being reset) when no dialog can show the
        # reset: the caller asked for the defaults -- a script's params --, or nobody is asked
        strict = script_mode()
        params_info = [                                                 # :114-127
            ["groupName", list(group_names), "type=popupmenu",
             "Name of the group of scans on which to perform the analysis"],
            ["saveName", params.saveName, "File name to try to save the analysis as"],
            ["hrfModel", list(hrf_model_menu), "type=popupmenu",
             "Name of the function that defines the Hemodynamic Response Function model that "
             "will be convolved with the design matrix"],
            ["analysisVolume", list(analysis_volume_menu), "type=popupmenu",
             "The analysis can be performed either on the whole scan volume, or only in the ROIs "
             "currently loaded/visible in the view, or only in a cubic subset of voxels, the "
             "coordinates of which will have to be specified in the scan parameter menu."],
            ["spatialSmoothing", params.spatialSmoothing, "minmax=[0 inf]",
             "Width at half-maximum in voxels of a 2D/3D gaussian kernel that will be convolved "
             "with each slice at each time-point. If 0, no spatial smoothing is applied"],
            ["smoothingPlane", list(smoothing_plane_menu),
             "Plane in which to perform 2D spatial smoothing. If '3D', a 3D Gaussian kernel is "
             "used."],
            ["covCorrection", params.covCorrection, "type=checkbox",
             "(EXPERIMENTAL) Correction for temporally-correlated noise. Correcting for noise "
             "correlation is important for single-subject level statistics but significantly "
             "increases analysis time. Uncorrected correlated noise biases statistical "
             "significance of contrasts/F-tests but should not affect parameter estimates "
             "(contrasts values)."],
            ["covEstimationAreaSize", params.covEstimationAreaSize, "minmax=[1 inf]",
             "contingent=covCorrection", "round=1",
             "For correlated-noise correction: dimensions in voxels of a square spatial window "
             "around each voxel on which the noise covariance is estimated"],
            ["covEstimationPlane", list(cov_plane_menu), "contingent=covCorrection",
             "Plane in which voxel timeseries are averaged for covariance estimation."],
            ["covEstimationBrainMask", list(cov_mask_menu), "contingent=covCorrection",
             "For correlated-noise correction: voxels outside this ROI mask will be excluded "
             "from noise covariance estimation."],
            ["nonLinearityCorrection", params.nonLinearityCorrection, "visible=0", "type=checkbox",
             "Correction for non linearity. if Yes, the response saturates when it reaches some "
             "value defined below"],
            ["saturationThreshold", params.saturationThreshold, "visible=0", "minmax=[1 inf]",
             "contingent=nonLinearityCorrection",
             "Saturation threshold, expressed in terms of the maximum amplitude of the model HRF "
             "(e.g. 2 means that the response saturates when it reaches twice the maximum of the "
             "model HRF "],
        ]
        temp = _ask(params_info, "GLM parameters", default_params, fix_popups)     # :130-134
        if _empty(temp):                                                # :137-140
            return None

        previous_model = params.hrfModel
        previous_description = params.hrfParams.get("description") \
            if isinstance(params.hrfParams, MatStruct) else None
        hrf_model_menu = _put_on_top(temp.hrfModel, hrf_model_menu)     # :143-146
        analysis_volume_menu = _put_on_top(temp.analysisVolume, analysis_volume_menu)
        smoothing_plane_menu = _put_on_top(temp.smoothingPlane, smoothing_plane_menu)
        cov_plane_menu = _put_on_top(temp.covEstimationPlane, cov_plane_menu)
        if params.hrfModel != temp.hrfModel:                            # :149-151
            hp = _struct(params.hrfParams)
            hp.description = ""
            params.hrfParams = hp
        params = _copy_fields(temp, params)                             # :152

        # the options not ported: warn and show the dialog again with the choice reset
        refused = False
        if params.hrfModel == "hrfFslFlobs":
            if strict:
                raise NotImplementedError("(glmAnalysisGUI) hrfFslFlobs is not ported yet")
            mlr.warn("(glmAnalysisGUI) The HRF model hrfFslFlobs (FSL's FLOBS) is not ported yet")
            back = previous_model if previous_model != "hrfFslFlobs" else "hrfDoubleGamma"
            params.hrfModel = back
            hrf_model_menu = _put_on_top(back, hrf_model_menu)
            if back == previous_model and isinstance(params.hrfParams, MatStruct):
                hp = _struct(params.hrfParams)
                if previous_description is None:
                    hp.rmfield("description")
                else:
                    hp.description = previous_description
                params.hrfParams = hp
            refused = True
        params, refused_options = _refuse(_MAIN_REFUSED, params, "glmAnalysisGUI", strict)
        refused = refused or refused_options
        # FIX: a name the analysis cannot be saved under, asked again (MATLAB computes the whole
        # analysis, then saveAnalysis fails on it; in script mode the driver refuses it)
        bad_name = None if (matlab or strict) else save_name_problem(params.saveName)

        in_rois = params.analysisVolume in ("Loaded ROI(s)", "Visible ROI(s)")
        if refused:
            pass                                                        # (the dialog again)
        elif bad_name is not None:
            mlr.warn(f"(glmAnalysisGUI) The analysis cannot be saved under the name "
                     f"{params.saveName!r}: {bad_name} -- {SAVE_NAME_RULE}")
        elif _true(params.covCorrection) and params.covEstimationBrainMask != "None" \
                and not in_rois:                                        # :155-156
            mlr.warn("(glmAnalysisGUI) Noise covariance estimation mask can only be used with "
                     "ROI(s) analysis")
            if script_mode():
                return None                         # (MATLAB asks again, for ever, by default)
        elif not in_rois and ((_true(params.spatialSmoothing) and params.smoothingPlane != "Axial")
                              or (_true(params.covCorrection)
                                  and params.covEstimationPlane != "Axial")):        # :157-159
            mlr.warn("(glmAnalysisGUI) Smoothing or covariance estimation planes other than "
                     "'Axial' can only be used with ROI(s) analysis")
            if script_mode():
                return None
        else:
            while ask_for_params:                   # :163 get hrf model parameters
                # the first chosen scan's frame period (or the group's first scan's), and the
                # acquisition at half the frame period
                scan_num = _scans(params.scanNum)[0] if not _not_defined(params, "scanNum") else 1
                frame_period = _num(view_get(v, "framePeriod", scan_num,
                                             view_get(v, "groupNum", params.groupName)))
                reset_dialog_end()
                hrf_params, _ = _feval_hrf(params.hrfModel, params.hrfParams, frame_period,
                                           frame_period / 2, default_params, nargout=1)  # :174
                if hrf_params is None:                                  # :176-183
                    if last_dialog_end() == DIALOG_CLOSED:
                        return None                 # the window's close button
                    break                           # Cancel: back to the analysis dialog
                params.hrfParams = hrf_params                           # :184-187
                if "description" not in params.hrfParams:
                    hp = _struct(params.hrfParams)
                    hp.description = params.hrfModel
                    params.hrfParams = hp

                while ask_for_params:               # :189 get the scan numbers
                    group_num = view_get(v, "groupnum", params.groupName)
                    n_scans = int(view_get(v, "nScans", group_num))
                    if n_scans == 1:
                        params.scanNum = _row([1])
                    elif scan_list is not None:
                        params.scanNum = _row(scan_list)
                    elif default_params:
                        params.scanNum = _row(range(1, n_scans + 1))
                    elif n_scans > 1:                                   # :198
                        if _not_defined(params, "scanNum"):
                            if group_num == view_get(v, "curGroup"):
                                params.scanNum = _row([_num(view_get(v, "curscan"))])
                            else:
                                params.scanNum = _row([_num(view_get(v, "groupScanNum",
                                                                     group_num))])
                        scan_nums = _select_scans(v, "Select scans to analyse",
                                                  _scans(params.scanNum), group_num)    # :206
                        if _empty(scan_nums) or (isinstance(scan_nums, list) and not scan_nums):
                            if scan_nums is CLOSED:     # the top close button
                                return None
                            ask_for_params = True
                            break
                        params.scanNum = _row(scan_nums)

                    scans = _scans(params.scanNum)
                    frame_period = _num(view_get(v, "framePeriod", scans[0], group_num))    # :220
                    stimfile = view_get(v, "stimfile", scans[0], group_num)
                    if is_empty(stimfile):                                  # :222-226
                        mlr.warn("(glmAnalysisGUI) No stim file linked to scan.")
                        return None
                    # check that all stim files are identical within a (concatenated) scan
                    stimfiles = _cell_list(stimfile)
                    stimfile_type = str(stimfiles[0].filetype)
                    for sf in stimfiles[1:]:                                # :229-235
                        if str(sf.filetype) != stimfile_type:
                            mlr.warn("(glmAnalysisGUI) All stim file types must be the same type "
                                     "within a concatenated scan.")
                            return None
                    for i_scan in scans[1:]:                                # :236-252
                        # MATLAB quirk kept: the frame period of scan iScan of the *current*
                        # group (no group argument)
                        fp = view_get(v, "framePeriod", i_scan)
                        if fp is not None and not is_empty(fp) and _num(fp) != frame_period:
                            mlr.warn("(glmAnalysisGUI) GLM analysis cannot be performed on scans "
                                     "with different frame periods. Copy scans in different "
                                     "groups.")
                            return None
                        for sf in _cell_list(view_get(v, "stimfile", i_scan, group_num)):
                            if str(sf.filetype) != stimfile_type:
                                mlr.warn("(glmAnalysisGUI) GLM analysis cannot be performed on "
                                         "scans with different stim file types")
                                return None

                    while ask_for_params:           # :254 the parameters of each scan
                        scan_params, params = get_glm_scan_params_gui(
                            v, params, default_params, fix_contingent_popups=fix_popups,
                            matlab_stimvol=matlab_stimvol)
                        if _empty(scan_params):
                            if scan_params is CLOSED or script_mode():
                                return None         # (by default MATLAB would loop for ever)
                            ask_for_params = True
                            break
                        params.scanParams = scan_params                     # :265

                        while ask_for_params:       # :268 the stim to EV matrices of each scan
                            scan_params, params = get_glm_ev_params_gui(
                                v, params, default_params, fix_contingent_popups=fix_popups,
                                matlab=matlab, matlab_stimvol=matlab_stimvol)
                            if _empty(scan_params):
                                if scan_params is CLOSED or script_mode():
                                    return None
                                ask_for_params = True
                                break
                            params.scanParams = scan_params                 # :279
                            if not _true(params.numberContrasts) and not _true(params.numberFtests):
                                default_params = True                       # :280-282 (sticky)

                            while ask_for_params:   # :284 the test params
                                # (defaultParams may have turned on just above: then no dialog
                                # follows, and an option not ported must raise, not be reset)
                                temp_params = get_glm_test_params_gui(
                                    v, params, default_params,
                                    refuse_raises=strict or default_params,
                                    fix_contingent_popups=fix_popups, matlab=matlab,
                                    say_changes=strict)
                                if _empty(temp_params):
                                    if temp_params is CLOSED or script_mode():
                                        return None
                                    ask_for_params = True
                                    break
                                params = temp_params                        # :296-300
                                params.numberContrasts = float(_shape(params.contrasts)[0]) \
                                    if not is_empty(params.contrasts) else 0.0
                                params.numberFtests = float(_numel(params.restrictions))
                                ask_for_params = False
                    if n_scans == 1 or scan_list is not None or default_params:     # :305-307
                        break

    # set the scan number                                               # :313-316
    scan_params = _scan_params_list(params)
    for s in _scans(params.scanNum):
        sp = _struct(scan_params[s - 1])
        sp.scanNum = float(s)
        scan_params[s - 1] = sp
    params.scanParams = cell_row(scan_params)
    return params


def _select_scans(v, title, preselected, group_num):
    """``selectInList(thisView,'scans',title,preselected,groupNum)`` (core/selectinlist.py):
    '<n>:<description> (<tseries file>)' for every scan of the group, 'All' last when there are
    several, the preselected scans ticked (none unless all of them are numbers > 0: ``if
    ~nnz(~preselected)``). The scans chosen ('All': every scan), [] when OK was pressed with
    none, None for Cancel, :data:`CLOSED` for the window's close button. Without a GUI: the
    preselected scans."""
    return select_in_list(v, "scans", title, list(preselected or []), group_num,
                          default=PRESELECTED, closed=CLOSED)


# ==============================================================================================
# getGlmScanParamsGUI.m
# ==============================================================================================
def get_glm_scan_params_gui(v, params, use_default=False, *, fix_contingent_popups=True,
                            matlab_stimvol=False):
    """``[scanParams, params] = getGlmScanParamsGUI(thisView, params, useDefault)``: the dialog
    'Set Scan Parameters' for each scan of ``params.scanNum`` -- description, preprocess, the
    subset box (hidden for an ROI analysis, read-only for the whole volume), for mgl stimfiles
    the task, phase, segment and variable(s) to analyse, for a concatenation the high-pass and
    projection options, and 'Use the same parameters for all scans'. Returns the scan params (a
    list as long as the group: a MatStruct per scan analysed) -- None for Cancel or when a scan
    has no stimfile, :data:`CLOSED` for the window's close button -- and ``params``.
    ``fix_contingent_popups``: mrParamsDefault's (:func:`glm_analysis_gui`);
    ``matlab_stimvol``: the preprocess field's getStimvol as MATLAB's."""
    from ..eventrelated import load_scan
    from ..stimvol import get_task_varnames

    use_default = bool(use_default)
    script_mode = use_default or not _interactive()
    keep_asking = True
    params = _struct(params)
    group_num = view_get(v, "groupNum", params.groupName)                  # :13
    n_scans = int(view_get(v, "nScans", group_num))
    if _not_defined(params, "scanNum"):                                     # :15-17
        params.scanNum = _row(range(1, n_scans + 1))
    if "scanParams" in params:                                              # :18-28
        sp_all = _scan_params_list(params)
        scan_params = sp_all[:n_scans] if len(sp_all) >= n_scans else sp_all + [None] * (n_scans - len(sp_all))
    else:
        scan_params = [None] * n_scans
    scans = _scans(params.scanNum)

    while keep_asking:                                                      # :30
        for i_scan in scans:                                                # :33
            sp = _struct(scan_params[i_scan - 1])
            if "scan" not in sp:                                            # :35-57
                sp.scan = "%i: %s" % (i_scan, view_get(v, "description", i_scan, group_num))
            if "description" not in sp:
                sp.description = "GLM analysis of %s: %i" % (params.groupName, i_scan)
            if "preprocess" not in sp:
                sp.preprocess = ""
            if "subsetBox" not in sp or params.analysisVolume != "Subset box":
                sp.subsetBox = _subset_box_text(view_get(v, "dims", i_scan, group_num))
            if "sameForNextScans" not in sp or is_empty(sp.sameForNextScans):
                sp.sameForNextScans = i_scan == scans[0]
            if _not_defined(sp, "highpassDesign"):
                sp.highpassDesign = 1.0
            if _not_defined(sp, "projectOutGlobalComponent"):
                sp.projectOutGlobalComponent = 1.0
            scan_params[i_scan - 1] = sp

            subset_visible, subset_editable = "visible=1", "editable=1"     # :60-66
            if params.analysisVolume in ("Loaded ROI(s)", "Visible ROI(s)"):
                subset_visible = "visible=0"
            elif params.analysisVolume == "Whole volume":
                subset_editable = "editable=0"
            subset_help = ("Subset of voxels on which to perform the analysis, in the form "
                           "[X1 X2;Y1 Y2;Z1 Z2] (Zs are optional).")
            if _true(params.covCorrection):                                 # :68-70
                subset_help = ("%s In order to estimate the noise covariance matrix for voxels of "
                               "interest, this box should also include margins of %d voxels of no "
                               "interest on both sides of the X and Y dimensions." %
                               (subset_help, int(np.floor(_num(params.covEstimationAreaSize) / 2))))

            d = load_scan(v, i_scan, group_num, 0)                          # :72
            info_ref = [None]
            params_info = [                                                 # :74-80
                ["scan", sp.scan, "type=statictext",
                 "Description of scan to set parameters for (not editable)"],
                ["description", sp.description, "Event related analysis of [x...x]",
                 "Description of the analysis"],
                ["preprocess", sp.preprocess,
                 "String of extra commands for preprocessing. Normally you will not need to set "
                 "anything here, but this allows you to do corrections to the stimvols that are "
                 "calculated so that you can modify the analysis. (see wiki for details)",
                 "callback", functools.partial(_preprocess_callback, info_ref, d,
                                               matlab_stimvol=matlab_stimvol), "passParams=1"],
                ["subsetBox", sp.subsetBox, subset_visible, subset_editable, subset_help],
            ]

            stimfile = view_get(v, "stimfile", i_scan, group_num)          # :83-89
            if is_empty(stimfile):
                mlr.ui.info_dialog("No associated stimfile with scan %i in group %s"
                                   % (i_scan, params.groupName))
                return None, params
            sf = _cell_list(stimfile)[0]

            if "mgl" in str(sf.filetype):                                   # :94
                task = _task_list(sf.task)
                if "traces" in sf.myscreen and "segmentTrace" not in task[0][0]:
                    # the old style: the trace number of the stimulus (getStimvolFromTraces)
                    traces = np.atleast_2d(np.asarray(sf.myscreen.traces))
                    stimtrace = _num(sf.myscreen.stimtrace)
                    params_info.append(["stimtrace", stimtrace,
                                        "the trace number that contains the stimulus",
                                        "incdec=[-1 1]", "incdecType=plusMinus",
                                        "minmax=[%i %i]" % (int(stimtrace), traces.shape[0])])
                else:
                    varnames, varnames_str = get_task_varnames(sf.task)     # :108
                    task_num_list = [float(k) for k in range(1, len(task) + 1)]
                    if "taskNum" in sp:
                        task_num_list = _put_on_top(sp.taskNum, task_num_list)
                    if len(task) > 1:
                        params_info.append(["taskNum", cell_row(task_num_list),
                                            "The task you want to use"])
                    max_phase_num, max_seg_num = 0, 0                       # :119-130
                    phase_num_list = []
                    for t in task:
                        phase_num_list.append([float(k) for k in range(1, len(t) + 1)])
                        max_phase_num = max(max_phase_num, len(t))
                        for ph in t:
                            max_seg_num = max(max_seg_num, int(np.size(ph.segmin)))
                    if max_phase_num > 1:                                   # :131-141
                        first_task = int(_num(task_num_list[0]))
                        if "phaseNum" not in sp:
                            sp.phaseNum = phase_num_list[first_task - 1][0]
                        phase_num_list[first_task - 1] = _put_on_top(sp.phaseNum,
                                                                     phase_num_list[first_task - 1])
                        if len(task) == 1:
                            params_info.append(["phaseNum", cell_row(phase_num_list[0]),
                                                "The phase of the task you want to use"])
                        else:
                            params_info.append(["phaseNum",
                                                cell_row([cell_row(x) for x in phase_num_list]),
                                                "The phase of the task you want to use",
                                                "contingent=taskNum"])
                    if max_seg_num > 1:                                     # :145-150
                        if "segmentNum" not in sp:
                            sp.segmentNum = 1.0
                        params_info.append(["segmentNum", sp.segmentNum,
                                            "The segment of the task you want to use",
                                            "incdec=[-1 1]", "incdecType=plusMinus"])
                    if "varname" not in sp:                                 # :153-155
                        if not varnames:
                            raise ValueError("(getGlmScanParamsGUI) No varnames found in stimfile")
                        sp.varname = varnames[0]
                    varname = _cell_literal_text(sp.varname) if iscell(sp.varname) \
                        else sp.varname                                     # :156-173
                    params_info.append(["varname", varname,
                                        "Analysis variables: %s" % varnames_str])
                scan_params[i_scan - 1] = sp

            ci = d.get("concatInfo") if "concatInfo" in d else None         # :178-194
            if isinstance(ci, MatStruct):
                hp = ci.get("hipassfilter") if "hipassfilter" in ci else None
                if hp is not None and _cell_list(hp) and not is_empty(_cell_list(hp)[0]):
                    params_info.append(["highpassDesign", sp.highpassDesign, "type=checkbox",
                                        "For concatenated scans, applies to the design matrix the "
                                        "high-pass filter that has been applied to the individual "
                                        "scans." + HIGHPASS_DESIGN_HELP_ADDITION])
                pr = ci.get("projection") if "projection" in ci else None
                if pr is not None and _cell_list(pr) and not is_empty(_cell_list(pr)[0]):
                    # MATLAB quirk kept: its default is highpassDesign's
                    params_info.append(["projectOutGlobalComponent", sp.highpassDesign,
                                        "type=checkbox",
                                        "For concatenated scans, projects out the global activity "
                                        "estimated on an ROI from the design matrix."])
            if i_scan != scans[-1] and len(scans) > 1:                      # :197-199
                params_info.append(["sameForNextScans", sp.sameForNextScans, "type=checkbox",
                                    "Use the same parameters for all scans"])
            info_ref[0] = params_info

            temp = _ask(params_info, "Set Scan Parameters", use_default,
                        fix_contingent_popups)                              # :203-207
            if _empty(temp):                                                # :210-213
                return temp, params

            subset_box = str2num(str(temp.subsetBox))                       # :216 eval
            if subset_box is None:
                raise ValueError(f"(getGlmScanParamsGUI) cannot evaluate subsetBox "
                                 f"{temp.subsetBox!r}")

            # MATLAB parses `if a && b any(...)` as the condition `a && b` and `any(...)` as the
            # first statement of the branch (getGlmScanParamsGUI.m:219)
            if _true(params.covCorrection) and params.analysisVolume == "Subset box":
                mlr.warn("(getScanParamsGUI) subset box size is too small for covariance "
                         "estimation area size")
                scan_params[i_scan - 1] = None
            else:
                keep_asking = False
                if "varname" in temp and isinstance(temp.varname, str) and len(temp.varname) > 1 \
                        and temp.varname[0] == "{":                         # :228-233
                    temp = _struct(temp)
                    temp.varname = _eval_cell_literal(temp.varname)
                scan_params[i_scan - 1] = mr_params_copy_fields(temp, scan_params[i_scan - 1])
                if "sameForNextScans" in temp and _true(temp.sameForNextScans):     # :238-251
                    later = [s for s in scans if s > i_scan]
                    for j_scan in later:
                        sj = mr_params_copy_fields(temp, scan_params[j_scan - 1])
                        sj.scan = view_get(v, "description", j_scan, group_num)
                        description = scan_params[i_scan - 1].description
                        loc = description.find(str(params.groupName))
                        if loc >= 0:
                            # MATLAB quirk kept: description(1:groupNameLoc(1)) keeps the group
                            # name's first letter ('GLM analysis of CConcatenation: 2')
                            description = "%s%s: %i" % (description[:loc + 1], params.groupName,
                                                        j_scan)
                        sj.description = description
                        scan_params[j_scan - 1] = sj
                    break
                elif i_scan != scans[-1]:                                   # :253-260
                    next_scan = [s for s in scans if s > i_scan][0]
                    if scan_params[next_scan - 1] is None or is_empty(scan_params[next_scan - 1]):
                        nxt = scan_params[i_scan - 1]
                        nxt = mr_params_remove_field(nxt, "scan")
                        nxt = mr_params_remove_field(nxt, "description")
                        scan_params[next_scan - 1] = nxt

            if keep_asking and script_mode:     # :264-267 (no GUI: the answer cannot change)
                return None, params

        if params.analysisVolume != "Subset box":                           # :271-276
            for i_scan in scans:
                sp = _struct(scan_params[i_scan - 1])
                sp.subsetBox = _subset_box_text(view_get(v, "dims", i_scan, group_num))
                scan_params[i_scan - 1] = sp
    return scan_params, params


# ==============================================================================================
# getGlmEVParamsGUI.m
# ==============================================================================================
def _setdiff_stable(a, b):
    """``[c, ia] = setdiff(a, b)`` for cellstrs: the sorted unique names of ``a`` not in ``b``
    and the index (0-based) of each one's first occurrence in ``a``."""
    first = {}
    for k, name in enumerate(a):
        if name not in b and name not in first:
            first[name] = k
    names = sorted(first)
    return names, [first[n] for n in names]


def get_glm_ev_params_gui(v, params, use_default=False, *, fix_contingent_popups=True,
                          matlab=False, matlab_stimvol=None):
    """``[scanParams, params] = getGlmEVParamsGUI(thisView, params, useDefault)``: the dialog
    'Set design parameters' -- the number and names of the EVs, how much each stimulus type
    contributes to each EV (one row of numbers per stimulus: the stimToEVmatrix), the stimulus
    duration, the supersampling and acquisition delay, a Show Design button
    (:func:`plot_experimental_design`), the numbers of contrasts and F-tests, and whether to
    output the estimates. Asked again when the number of EVs changes or a check fails. Returns
    the scan params with stimToEVmatrix, stimNames and the timing fields (None for Cancel or when
    a scan has no stimulus, :data:`CLOSED` for the window's close button) and ``params`` with
    numberEVs, EVnames, numberContrasts, computeTtests, numberFtests, outputEstimatesAsOverlays.
    ``fix_contingent_popups``: mrParamsDefault's (:func:`glm_analysis_gui`); ``matlab``: Show
    Design draws the design of MATLAB's statistics; ``matlab_stimvol``: getStimvol as MATLAB's
    (None: as ``matlab``)."""
    from ..eventrelated import load_scan

    matlab_stimvol = bool(matlab) if matlab_stimvol is None else bool(matlab_stimvol)
    use_default = bool(use_default)
    script_mode = use_default or not _interactive()
    keep_asking = True
    params = _struct(params)
    group_num = view_get(v, "groupNum", params.groupName)                  # :13
    n_scans = int(view_get(v, "nScans", group_num))
    if _not_defined(params, "scanNum"):                                     # :15-17
        params.scanNum = _row(range(1, n_scans + 1))
    scans = _scans(params.scanNum)
    sp_all = _scan_params_list(params)
    if "scanParams" in params and len(sp_all) == n_scans:                   # :18-23
        scan_params = list(sp_all)
    else:
        scan_params = [None] * n_scans

    n_stims = np.zeros(n_scans, dtype=int)                                  # :25-35
    stim_names = [None] * n_scans
    for i_scan in scans:
        mlr.disp("Getting number of conditions from scan %d" % i_scan)
        d = load_scan(v, i_scan, group_num, 0)
        d = get_stimvol(d, scan_params[i_scan - 1], matlab=_stimvol_mode(matlab_stimvol))
        sp = scan_params[i_scan - 1]
        d, _ = event_related_pre_process(d, sp.get("preprocess") if isinstance(sp, MatStruct)
                                         else None)
        n_stims[i_scan - 1] = len(_cell_list(d.stimvol))
        mlr.disp("%d conditions found" % n_stims[i_scan - 1])
        stim_names[i_scan - 1] = _cellstr(d.stimNames)
    if not np.all(n_stims[[s - 1 for s in scans]]):                          # :36-42
        for i_scan in scans:
            mlr.warn("No stimulus found for scan %d" % i_scan)
        return None, params
    min_stims = int(np.min(n_stims[[s - 1 for s in scans]]))

    if _not_defined(params, "numberEVs"):                                   # :44-46
        params.numberEVs = float(min_stims)
    if _not_defined(params, "numberContrasts"):                             # :48-56
        if "contrasts" in params:
            params.numberContrasts = float(_shape(params.contrasts)[0])
        elif params.hrfModel == "hrfDeconvolution":
            params.numberContrasts = 0.0
        else:
            params.numberContrasts = params.numberEVs
    if _not_defined(params, "computeTtests"):                               # :57-59
        params.computeTtests = 0.0
    if _not_defined(params, "numberFtests"):                                # :60-66
        # (MATLAB looks for a field 'params', the old analyses' params)
        if "params" in params and "restrictions" in params:
            params.numberFtests = float(_numel(params.restrictions))
        else:
            params.numberFtests = 0.0
    if _not_defined(params, "outputEstimatesAsOverlays"):                   # :67-69
        params.outputEstimatesAsOverlays = 0.0

    while keep_asking:                                                      # :71
        if _num(params.numberEVs) > min_stims:                              # :74-77
            params.numberEVs = float(min_stims)
            mlr.warn("(getGlmEVParamsGUI) Number of EV cannot be greater the number of stimuli "
                     "in the stim file (%d)" % min_stims)
        number_evs = int(_num(params.numberEVs))
        # the stimToEV matrix of each scan, and one matrix with unique stim names  :79-102
        stim_to_ev = None
        unique_stim_names = []
        this_stim_to_ev = None
        for i_scan in scans:
            sp = scan_params[i_scan - 1]
            if _not_defined(sp, "stimToEVmatrix"):
                this_stim_to_ev = np.eye(n_stims[i_scan - 1], number_evs)
            else:
                # (a script's list of rows, or the cell such a list was saved as: the matrix;
                # ragged rows or text are refused with what was wrong -- numpy's error before)
                try:
                    this_stim_to_ev = numeric_matrix(
                        sp.stimToEVmatrix, f"params.scanParams{{{i_scan}}}.stimToEVmatrix")
                except ValueError as e:
                    raise ValueError(f"(getGlmEVParamsGUI) {e}") from None
            n = n_stims[i_scan - 1]
            if n > this_stim_to_ev.shape[0]:            # the number of stim names has changed
                this_stim_to_ev = np.vstack([this_stim_to_ev,
                                             np.zeros((n - this_stim_to_ev.shape[0],
                                                       this_stim_to_ev.shape[1]))])
            elif n < this_stim_to_ev.shape[0]:
                this_stim_to_ev = this_stim_to_ev[:n, :]
            if i_scan == scans[0]:
                unique_stim_names = list(stim_names[scans[0] - 1])
                stim_to_ev = this_stim_to_ev
            else:
                additional, indices = _setdiff_stable(stim_names[i_scan - 1], unique_stim_names)
                unique_stim_names = unique_stim_names + additional
                stim_to_ev = np.vstack([stim_to_ev, this_stim_to_ev[indices, :]])
        n_unique = len(unique_stim_names)

        if _not_defined(params, "EVnames"):                                 # :105-112
            ev_names = [" "] * number_evs
            if number_evs <= n_unique:
                ev_names = list(unique_stim_names[:number_evs])
            else:
                ev_names[:n_unique] = unique_stim_names
            params.EVnames = ev_names

        # if the number of EVs has changed                                   :115-126
        if number_evs > this_stim_to_ev.shape[1]:
            # (MATLAB pads the last scan's matrix, with rows counted from the combined one:
            # the same for one scan)
            stim_to_ev = np.hstack([this_stim_to_ev, np.zeros((stim_to_ev.shape[0],
                                                               number_evs - stim_to_ev.shape[1]))])
        elif number_evs < this_stim_to_ev.shape[1]:
            stim_to_ev = stim_to_ev[:, :number_evs]
        ev_names = list(_cell_list(params.EVnames))
        if number_evs > len(ev_names):
            # FIX: MATLAB's loop starts at size(params.EVnames)+1 -- a vector, whose first element
            # (2) older MATLABs used, blanking every name but the first; R2025a and later stop
            # with "Colon operands must be real scalars" -- the new EVs get empty names
            ev_names += [""] * (number_evs - len(ev_names))
        elif number_evs < len(ev_names):
            ev_names = ev_names[:number_evs]
        params.EVnames = ev_names

        params_info = [                                                     # :128-135
            ["numberEVs", float(number_evs), "minmax=[0 inf]", "incdec=[-1 1]",
             "incdecType=plusMinus",
             "Number of Explanatory Variables in the model = number of columns in the design "
             "matrix. If modifying the number of F-tests, press OK to redraw the dialog with the "
             "new number of F-tests"],
            ["EVnames", list(ev_names), "type=stringarray",
             "Name of the Explanatory Variables to be estimated. EVs that are set to 0 in all "
             "rows will be removed from the model."],
        ]
        for i_event in range(n_unique):
            name = fix_bad_chars(unique_stim_names[i_event])
            row = stim_to_ev[i_event, :]
            params_info.append([name, float(row[0]) if row.size == 1 else row.reshape(1, -1).copy(),
                                "incdec=[-1 1]", "incdecType=plusMinus", "minmax=[0 inf]",
                                "How much stimulus " + name + " contributes to each EV."])

        # timing parameters from the scan parameters                         :138-171
        frame_period = _num(view_get(v, "framePeriod", scans[0], group_num))
        supersampling_mode = "Set value"
        design_supersampling = 1.0
        estimation_supersampling = 1.0
        acquisition_delay = frame_period / 2
        stim_duration = None
        stim_duration_mode = "Event-related"
        duration_from_file = True
        stimfile = []
        for i_scan in scans:
            sp = scan_params[i_scan - 1]
            if not _not_defined(sp, "supersamplingMode"):
                supersampling_mode = sp.supersamplingMode
            if not _not_defined(sp, "designSupersampling"):
                design_supersampling = _num(sp.designSupersampling)
            if not _not_defined(sp, "estimationSupersampling"):
                estimation_supersampling = _num(sp.estimationSupersampling)
            if not _not_defined(sp, "acquisitionDelay"):
                acquisition_delay = _num(sp.acquisitionDelay)
            if not _not_defined(sp, "stimDurationMode"):
                stim_duration_mode = sp.stimDurationMode
            if not _not_defined(sp, "stimDuration"):
                stim_duration = _num(sp.stimDuration)
            # (MATLAB looks at the first scan's first stimfile only)
            stimfile = _cell_list(view_get(v, "stimfile", scans[0], group_num))
            for _sf in stimfile:
                first = stimfile[0]
                if str(first.filetype) != "eventtimes" or "mylog" not in first \
                        or "stimdurations_s" not in first.mylog:
                    duration_from_file = False
        if duration_from_file:                                              # :172-180
            stim_duration_mode_menu = ["Event-related", "Block", "Set value", "From file"]
        else:
            stim_duration_mode_menu = ["Event-related", "Block", "Set value"]
            if stim_duration_mode == "From file":
                stim_duration_mode = "Event-related"
        stim_duration_mode_menu = _put_on_top(stim_duration_mode, stim_duration_mode_menu)

        eventtimes = bool(stimfile) and str(stimfile[0].filetype) == "eventtimes"
        if params.hrfModel == "hrfDeconvolution":                           # :182-204
            canonical_visible = "visible=0"
            design_supersampling_option = "visible=0"
            if eventtimes:
                deconvolution_visible = "visible=1"
            else:
                estimation_supersampling = 1.0
                deconvolution_visible = "visible=0"
            design_supersampling = estimation_supersampling
            supersampling_mode_menu = ["Set value"]
        else:
            estimation_supersampling = 1.0
            canonical_visible = "visible=1"
            deconvolution_visible = "visible=0"
            if eventtimes:
                design_supersampling_option = "visible=1"
            else:
                design_supersampling_option = "visible=0"
                design_supersampling = 1.0
            supersampling_mode_menu = ["Set value", "Automatic"]
        if not eventtimes and stim_duration is not None:                    # :205-207
            # round the duration to a multiple of the frame period
            stim_duration = max(frame_period, frame_period * float(mround(stim_duration / frame_period)))
        if params.hrfModel != "hrfDeconvolution" and eventtimes:            # :208-212
            super_sampling_option = "visible=1"
        else:
            super_sampling_option = "visible=0"
        if supersampling_mode in supersampling_mode_menu:                   # :213-215
            supersampling_mode_menu = _put_on_top(supersampling_mode, supersampling_mode_menu)

        info_ref = [None]
        show_design = functools.partial(_show_design_callback, info_ref, params,
                                        list(scan_params), v, list(unique_stim_names),
                                        [list(s) if s is not None else None for s in stim_names],
                                        frame_period, matlab=matlab,
                                        matlab_stimvol=matlab_stimvol)
        params_info += [                                                    # :217-230
            ["stimDurationMode", list(stim_duration_mode_menu), canonical_visible,
             "How the duration of each stimulation is specified in the design matrix: "
             "'Event-related': each event has the minimum possible duration given the chosen "
             "supersampling (generally 1 TR); 'Block': each event lasts until an event of a "
             "different type is found; 'Set value': uses  the value specified in stimDuration "
             "parameter. 'From file': the stimulus durations are read from the stim files (only "
             "mylog file type)."],
            ["stimDuration", stim_duration, canonical_visible, "type=numeric",
             "incdec=[-%f %f]" % (frame_period, frame_period), "minmax=[.05 inf]",
             "incdecType=plusMinus",
             "Duration of the boxcar function that will be convolved with the HRF model at each "
             "stimulation event (in sec, resolution=0.05s). This is only used if StimDurationMode "
             "is set to 'Set value'. For MGL/AFNI files, the duration will be rounded to the "
             "closest multiple of the frame period (TR), excluding 0."],
            ["supersamplingMode", list(supersampling_mode_menu), super_sampling_option,
             "How the design matrix super-sampling is determined. 'Set value': supersampling "
             "value is set manually in the edit box below, usually to 1 (no super-sampling); "
             "'Automatic': supersampling is automatically chosen to accomodate the fine temporal "
             "resolution specified in the stim file (with a 20 Hz resolution limit)."],
            ["estimationSupersampling", estimation_supersampling, deconvolution_visible,
             "incdec=[-1 1]", "incdecType=plusMinus", "minmax=[1 inf]",
             "Supersampling factor of the deconvolution HRF model. Set this to more than 1 in "
             "order to resolve the estimated HDR at a temporal resolution that is less than the "
             "frame rate. This is only required if both the design and the acquisition have been "
             "designed to achieve subsample HDR estimation, and is not supported for MGL/AFNI "
             "stim files."],
            ["designSupersampling", design_supersampling, design_supersampling_option,
             "incdec=[-1 1]", "incdecType=plusMinus", "minmax=[1 inf]",
             "Supersampling factor of the GLM model. Set this to more than one in order to take "
             "into account stimulus times and duration that do not coincide with the frame "
             "period, or to round stimulus presentation times to the nearest sample onset. This "
             "is not supported for MGL/AFNI stim files."],
            ["acquisitionDelay", acquisition_delay, "minmax=[0 %f]" % (frame_period - 0.05),
             "Time (in sec) at which the signal is actually acquired, on average across slices. "
             "This is normally set to half the frame period. If slice motion correction has been "
             "used, change to reference slice acquisition time. You might also need to change "
             "this value for sparse imaging designs."],
            ["showDesign", 0, "type=pushbutton", "buttonString=Show Design",
             "Shows the experimental design (before convolution with an HRF model) and the design "
             "matrix.", "callback", show_design, "passParams=1"],
            ["numberContrasts", params.numberContrasts, "minmax=[0 inf]", "incdec=[-1 1]",
             "incdecType=plusMinus",
             "Number of contrasts on which to perform a T-test. Both contrast values and "
             "inference test outcomes will be ouput as overlays."],
            ["computeTtests", params.computeTtests, "type=checkbox", "visible=0",
             "Whether contrasts are tested for significance using T-tests"],
            ["numberFtests", params.numberFtests, "minmax=[0 inf]", "incdec=[-1 1]",
             "incdecType=plusMinus",
             "Number of F-tests to be computed and output as overlays. An F-test tests the overall "
             "significance of a collection of contrasts. A collection of contrast is defined by a "
             "restriction matrix (one contrast per row) "],
            ["outputEstimatesAsOverlays", params.outputEstimatesAsOverlays, "type=checkbox",
             "If this is checked, all model parameter estimates will be output as overlays in "
             "addition to any contrast estimate."],
        ]
        info_ref[0] = params_info

        temp = _ask(params_info, "Set design parameters", use_default,
                    fix_contingent_popups)                                  # :233-237
        if _empty(temp):                                                    # :240-243
            return temp, params

        current_number_evs = _num(params.numberEVs)                         # :245
        params, scan_params = convert_stim_to_ev_matrix(params, temp, scan_params,
                                                        unique_stim_names, stim_names,
                                                        frame_period)       # :247
        first_sp = scan_params[scans[0] - 1]
        temp_names = _cell_list(temp.EVnames) if temp.get("EVnames") is not None else []
        if _num(temp.numberEVs) != current_number_evs:                      # :249-261
            params.numberEVs = _num(temp.numberEVs)
            mlr.disp("User changed the number of EVs")
        elif first_sp.stimDurationMode == "Set value" and is_empty(first_sp.stimDuration):
            mlr.warn("Please set a stim duration value")
        elif len(temp_names) != _num(temp.numberEVs) or any(x is None for x in temp_names):
            # (a name left empty before the last one leaves [] in MATLAB's cell, on which its
            # next check, sort, errors: the same warning here)
            mlr.warn("Please enter a name for all the EVs")
        elif sorted(temp_names) != sorted(set(temp_names)):
            mlr.warn("All the EV names must be different")
        else:
            keep_asking = False

        if keep_asking and script_mode:     # :263-266 (no GUI: the answer cannot change)
            return None, params
    return scan_params, params


def _show_design_callback(info_ref, params, scan_params, v, unique_stim_names, stim_names,
                          frame_period, values, matlab=False, matlab_stimvol=None):
    """The Show Design button: ``plotExperimentalDesign(mrParamsGet(vars), params, scanParams,
    thisView, uniqueStimNames, stimNames, framePeriod)`` -- the dialog's parsed entries
    (gParams.vars) as paramInfo, params and scanParams as they were when the dialog was made
    (MATLAB puts them into the button's callback); ``matlab`` / ``matlab_stimvol``: the
    statistics the analysis gets (:func:`plot_experimental_design`)."""
    return plot_experimental_design(mr_params_get(info_ref[0], values, parsed_info=True), params,
                                    scan_params, v, unique_stim_names, stim_names, frame_period,
                                    matlab=matlab, matlab_stimvol=matlab_stimvol)


def convert_stim_to_ev_matrix(params, temp_params, scan_params, unique_stim_names, stim_names,
                              frame_period):
    """``[params, scanParams] = convertStimToEVmatrix(params, tempParams, scanParams,
    uniqueStimNames, stimNames, framePeriod)`` (getGlmEVParamsGUI.m:273-327): the design
    dialog's answer into the stimToEVmatrix (one row per stimulus, from its field), EVs that no
    stimulus feeds removed, the stimulus duration set from its mode, computeTtests from the number
    of contrasts; each scan's params get its rows of the matrix, its stimNames and the timing
    fields, ``params`` the rest. The inputs are not changed."""
    params = _struct(params)
    temp = _struct(temp_params)
    scan_params = list(scan_params)
    number_evs = int(_num(params.numberEVs))
    # form stimToEV matrix from fields                                     :275-279
    stim_to_ev = np.zeros((len(unique_stim_names), number_evs))
    for i_event, name in enumerate(unique_stim_names):
        field = fix_bad_chars(name)
        value = temp[field]
        if value is None or isinstance(value, str):     # (an empty row: '' in MATLAB)
            value = np.zeros((1, 0))
        stim_to_ev[i_event, :] = np.ravel(np.asarray(value, dtype=float))
        temp = mr_params_remove_field(temp, field)
    evs_to_remove = [k for k in range(stim_to_ev.shape[1]) if not np.any(stim_to_ev[:, k])]
    names = list(_cell_list(temp.EVnames)) if temp.get("EVnames") is not None else []
    for k in evs_to_remove:                                                 # :281-283
        name = names[k] if k < len(names) and names[k] is not None else ""
        mlr.disp("(getGlmEVParamsGUI) Removing EV '%s' because it is empty" % name)
    keep = [k for k in range(stim_to_ev.shape[1]) if k not in evs_to_remove]
    stim_to_ev = stim_to_ev[:, keep]                                        # :284-287
    temp.EVnames = [x for k, x in enumerate(names) if k not in evs_to_remove]
    temp.numberEVs = float(stim_to_ev.shape[1])

    if params.hrfModel == "hrfDeconvolution":                               # :289-291
        temp.designSupersampling = temp.estimationSupersampling
    design = _num(temp.designSupersampling)
    if params.hrfModel == "hrfDeconvolution" or (temp.stimDurationMode == "Event-related"
                                                 and temp.supersamplingMode != "Automatic"):
        temp.stimDuration = frame_period / design                           # :292-294
    elif temp.stimDurationMode in ("From file", "Block"):
        temp.stimDuration = None
    elif temp.stimDurationMode == "Set value":
        # round the duration to a multiple of the supersampled frame period  :297-299
        if temp.stimDuration is not None and not is_empty(temp.stimDuration):
            temp.stimDuration = max(frame_period / design,
                                    frame_period / design
                                    * float(mround(_num(temp.stimDuration) / frame_period * design)))

    temp.computeTtests = 1.0 if _true(temp.numberContrasts) else 0.0       # :302-306

    for i_scan in _scans(params.scanNum):                                   # :309-317
        names_scan = list(stim_names[i_scan - 1])
        which = [unique_stim_names.index(n) for n in names_scan]
        rows = stim_to_ev[which, :]
        new_params = mr_params_default([
            ["stimToEVmatrix", float(rows[0, 0]) if rows.size == 1 else (
                rows if rows.size else np.zeros((0, 0))),
             "Matrix forming EVs from combinations of stimulus types"],
            ["stimNames", cell_row(names_scan), "type=stringArray", "Names of stimulus types"]])
        sp = mr_params_copy_fields(new_params, scan_params[i_scan - 1])
        sp = mr_params_copy_fields(temp, sp, ["stimDurationMode", "stimDuration",
                                              "supersamplingMode", "designSupersampling",
                                              "estimationSupersampling", "acquisitionDelay"])
        scan_params[i_scan - 1] = sp

    for f in ("stimDurationMode", "stimDuration", "supersamplingMode", "designSupersampling",
              "estimationSupersampling", "acquisitionDelay", "showDesign"):    # :319-325
        temp = mr_params_remove_field(temp, f)
    params = mr_params_copy_fields(temp, params)                            # :327
    return params, scan_params


def plot_experimental_design(this_scan_params, params, scan_params, v, unique_stim_names,
                             stim_names, frame_period, *, show=True, matlab=False,
                             matlab_stimvol=None):
    """``plotExperimentalDesign(thisScanParams, params, scanParams, thisView, uniqueStimNames,
    stimNames, framePeriod)`` (getGlmEVParamsGUI.m:333-460), the design dialog's Show Design
    button: the design dialog's current values turned into the scans' params
    (convertStimToEVmatrix), then for each scan the stimuli of each EV over time
    (:func:`~mrpytools.analysis.glmv2.plotstims.plot_stims`, unused stimuli as a grey 'Not used'
    EV) and the design matrix (:func:`design_matrix_panel`), in two new figures,
    'plotExperimentalDesign' (a row per scan: the axes in the left seven eighths, their legend in
    the eighth right of them -- getSubplotPosition's [7 1] columns --, each axes as wide as its
    scan is long) and 'plotDesignMatrix' (a column per scan, the axes in the top seven eighths,
    the rotated column labels below them, the run transitions' legend under the colour bar).
    Returns ``(design_spec, matrix_spec)`` -- shown with ``mlr.ui.show_figure(spec, new=True)``
    unless ``show`` is False -- or None when the stimulus duration is missing (after a
    warning).

    The design drawn is the one the analysis will be computed with: makeDesignMatrix with the
    statistics switches of ``matlab`` (analysis.py statistics_switches: MATLAB's -- events
    spilling into the next run, no detrend -- with ``matlab=True``, the port's fixes otherwise;
    an old concatenation's filterType from its .mat params, eventrelated.py scan_filter_type),
    and getStimvol as MATLAB's with ``matlab_stimvol`` (None: as ``matlab``)."""
    import dataclasses
    from ...plot.figure import FigureSpec, Panel, Text
    from ..eventrelated import load_scan, scan_filter_type
    from .analysis import statistics_switches
    from .design import make_design_matrix, test_design_matrix
    from .plotstims import plot_stims, random_colors, stims_legend_panel, stims_panel

    switches = statistics_switches(matlab)
    matlab_stimvol = bool(matlab) if matlab_stimvol is None else bool(matlab_stimvol)
    params, scan_params = convert_stim_to_ev_matrix(params, this_scan_params, scan_params,
                                                    unique_stim_names, stim_names, frame_period)
    scans = _scans(params.scanNum)
    first = scan_params[scans[0] - 1]
    if first.stimDurationMode == "Set value" and is_empty(first.stimDuration):     # :338-341
        mlr.warn("Please set a stim duration value")
        return None

    n_scans = len(scans)
    params = _struct(params)
    all_scan_params = _scan_params_list(params, max(scans))
    ev_names_all = list(params.EVnames)
    group_num = view_get(v, "groupNum", params.groupName)
    axes_cols, legend_cols = DESIGN_GRID
    design_panels, legend_panels, matrix_panels, axis_length = [], [], [], []
    for c_scan, i_scan in enumerate(scans, start=1):                        # :351
        sp = _copy_fields(scan_params[i_scan - 1], all_scan_params[i_scan - 1])   # copyFields
        colors = random_colors(len(ev_names_all))
        stim_to_ev = _matrix(sp.stimToEVmatrix)
        unused = ~np.any(stim_to_ev, axis=1) if stim_to_ev.size else np.zeros(0, dtype=bool)
        if np.any(unused):                  # replace all unused stimuli by one EV   :355-359
            stim_to_ev = np.hstack([stim_to_ev, unused.reshape(-1, 1).astype(float)])
            sp.stimToEVmatrix = stim_to_ev
            ev_names_all.append("Not used")
            colors = np.vstack([colors, [.85, .85, .85]])       # last color for unused stims
        all_scan_params[i_scan - 1] = sp
        params.scanParams = list(all_scan_params)
        params.EVnames = list(ev_names_all)

        d = load_scan(v, i_scan, group_num, 0)                              # :361
        d = get_stimvol(d, sp, matlab=_stimvol_mode(matlab_stimvol))
        design = _num(d.designSupersampling) if "designSupersampling" in d else 1.0
        hrf_params, hrf = _feval_hrf(params.hrfModel, params.hrfParams, _num(d.tr) / design,
                                     _num(sp.acquisitionDelay), True, nargout=2)
        params.hrfParams = hrf_params
        d = d.copy(deep=False)
        d.hrf = hrf
        d, _ = event_related_pre_process(d, sp.get("preprocess"))
        d = make_design_matrix(d, params, 1, i_scan,                         # :365
                               fix_run_spill=switches["fix_run_spill"],
                               fix_detrend=switches["fix_detrend"],
                               filter_type=scan_filter_type(v, i_scan, group_num,
                                                            d.get("concatInfo")))
        n_hrf = int(_num(d.nHrfComponents))
        if ev_names_all[-1] == "Not used":                                  # :366-374
            scm = None if d.scm is None else np.asarray(d.scm)[:, :np.asarray(d.scm).shape[1] - n_hrf]
            ev_names = ev_names_all[:-1]
            n_hdr = int(_num(d.nhdr)) - 1
        else:
            scm = None if d.scm is None else np.asarray(d.scm)
            ev_names = list(ev_names_all)
            n_hdr = int(_num(d.nhdr))
        test_design_matrix(scm, n_hdr, n_hrf, ev_names)                     # :375

        description = view_get(v, "description", i_scan)    # (the current group, as MATLAB)
        full_scm = None if d.scm is None else np.asarray(d.scm)
        if full_scm is not None and full_scm.size and \
                full_scm.shape[1] == len(ev_names_all) * n_hrf:             # :379
            ev_matrix = np.asarray(d.EVmatrix)
            axis_length.append(ev_matrix.shape[0] / design * _num(d.tr))
            rt = None if is_empty(d.get("runTransitions")) else \
                np.atleast_2d(np.asarray(d.runTransitions, dtype=float))
            sp_plot = plot_stims(ev_matrix, d.get("stimDurations"), _num(d.tr) / design, colors,
                                 (0.0, 1.0), rt)                            # :385
            design_panels.append(stims_panel(sp_plot, c_scan - 1, 0, colspan=axes_cols,
                                             title=str(description), tag=f"design{i_scan}"))
            # its legend beside it, in the eighth of the width right of the axes   :388-396
            legend_panels.append(stims_legend_panel(sp_plot, ev_names_all, c_scan - 1, axes_cols,
                                                    colspan=legend_cols,
                                                    transition_label="Run Transitions",
                                                    tag=f"legend{i_scan}"))
            # the design matrix                                              :399-442
            last = i_scan == scans[-1]
            matrix_panels.append(design_matrix_panel(scm, ev_names, n_hrf, rt, design, c_scan - 1,
                                                     colorbar=last, tag=f"matrix{i_scan}"))
            if last and rt is not None and rt.shape[0] > 1:
                matrix_panels.append(design_matrix_legend(c_scan - 1))
        else:                                                               # :444-449
            axis_length.append(0.0)
            design_panels.append(Panel(c_scan - 1, 0, colspan=axes_cols, axis_off=True,
                                       xlim=(0.0, 1.0), ylim=(0.0, 1.0),
                                       texts=[Text(.5, .5, "%s\nNumber of EVs does not match\n"
                                                   "Change the stimToEV matrix for this scan"
                                                   % description, halign="center")],
                                       tag=f"design{i_scan}"))

    # resize the axes according to the length of each sequence              :452-460
    # (MATLAB shortens each axes from its left edge by its scan's length over the longest; here
    # the grid is cut finer -- 3 columns an eighth -- and the axes span their share of the seven)
    max_len = max(axis_length) if axis_length else 0.0
    per_part = 1
    if n_scans > 1 and max_len > 0 and len({round(x, 9) for x in axis_length if x}) > 1:
        per_part = 3
        resized = []
        for p, length in zip(design_panels, axis_length):
            full = axes_cols * per_part
            span = max(1, int(mround(full * length / max_len))) if length else full
            resized.append(dataclasses.replace(p, colspan=span))
        design_panels = resized
        legend_panels = [dataclasses.replace(p, col=axes_cols * per_part,
                                             colspan=legend_cols * per_part)
                         for p in legend_panels]
    design_spec = FigureSpec("plotExperimentalDesign", n_scans,
                             (axes_cols + legend_cols) * per_part, design_panels + legend_panels)
    matrix_spec = design_matrix_figure(matrix_panels, n_scans)
    if show:
        mlr.ui.show_figure(design_spec, new=True)
        mlr.ui.show_figure(matrix_spec, new=True)
    return design_spec, matrix_spec


#: plotExperimentalDesign's grids: getSubplotPosition's ``[7 1]`` -- the design's axes take
#: seven parts of the width and their legend the eighth (getGlmEVParamsGUI.m:385, :395); the
#: design matrix' axes take seven parts of the height and the rotated column labels hang into
#: the eighth below (:399)
DESIGN_GRID = (7, 1)


def design_matrix_panel(scm, ev_names, n_hrf, run_transitions=None, design_supersampling=1.0,
                        col=0, *, colorbar=False, tag=""):
    """One scan's axes of plotExperimentalDesign's 'plotDesignMatrix' figure
    (getGlmEVParamsGUI.m:398-430), at column ``col`` of the figure's grid, in its top seven
    rows of eight (``getSubplotPosition(cScan, 1, ones(nScans,1), [7 1], 0, .05)``): the design
    matrix ``scm`` as a grey image (pcolor's padding row and column of zeros widen the colour
    range to include 0), y reversed, 'Scans'; its columns labelled '<EV name> - Component <j>'
    (``ev_names`` x ``n_hrf``) by text turned 45 degrees at the axes' bottom -- the ticks' own
    labels blank (``set(designMatrixAxes(cScan),'XTickLabel','')``) -- which hangs into the
    eighth row below; the run transitions (n x 2, first frames in column 1) as dashed red lines
    ('--r') at their first frame over ``design_supersampling``; the colour bar for the last scan
    (``colorbar``). Returns a :class:`~mrpytools.plot.figure.Panel`."""
    from ...plot.figure import RED, Colorbar, Image, Panel, Text
    m = np.zeros((0, 0)) if scm is None else np.asarray(scm, dtype=float)
    lo, hi = min(0.0, float(np.min(m))) if m.size else 0.0, \
        max(0.0, float(np.max(m))) if m.size else 1.0        # (pcolor's padding row of 0s)
    labels = [f"{name} - Component {j}" for name in ev_names for j in range(1, int(n_hrf) + 1)]
    texts = [Text(float(k + 1), m.shape[0] + 0.5, lab, halign="right", valign="top", rotation=45)
             for k, lab in enumerate(labels)]
    hlines = []
    rt = None if run_transitions is None or np.size(run_transitions) == 0 else \
        np.atleast_2d(np.asarray(run_transitions, dtype=float))
    if rt is not None:
        for i_run in range(1, rt.shape[0]):
            hlines.append((float(rt[i_run, 0]) / float(design_supersampling), RED, "--"))
    n_columns = m.shape[1] if m.ndim == 2 else 0
    return Panel(0, col, rowspan=DESIGN_GRID[0], ylabel="Scans",
                 image=Image(m, cmap="gray", clim=(lo, hi) if hi > lo else None),
                 ydir="reverse", texts=texts, hlines=hlines,
                 xticks=list(range(1, n_columns + 1)), xticklabels=[""] * n_columns,
                 colorbar=Colorbar("eastoutside") if colorbar else None, tag=tag)


def design_matrix_legend(col=0, tag="matrixLegend"):
    """The design matrix' run-transitions legend (getGlmEVParamsGUI.m:431-441): its dashed red
    line ('--r') labelled 'Run transitions', in a panel of its own in the eighth row, under the
    column of the last scan -- MATLAB places it below the colour bar, 'box','off'."""
    from ...plot.figure import RED, Trace
    from .plotstims import legend_panel
    return legend_panel([Trace(np.array([np.nan]), np.array([np.nan]), "line", RED,
                               label="Run transitions", linestyle="--")],
                        sum(DESIGN_GRID) - 1, col, tag=tag)


def design_matrix_figure(panels, n_scans):
    """The 'plotDesignMatrix' figure of :func:`design_matrix_panel` s (and
    :func:`design_matrix_legend`): a column per scan, eight rows (the axes take the top seven:
    the eighth, blank, is where the rotated labels hang)."""
    from ...plot.figure import FigureSpec
    return FigureSpec("plotDesignMatrix", sum(DESIGN_GRID), max(1, int(n_scans)), list(panels))


# ==============================================================================================
# getGlmTestParamsGUI.m
# ==============================================================================================
def _ftest_name(k) -> str:
    """``sprintf('fTest%2d', k)``."""
    return "fTest%2d" % k


def _column_cell(items) -> np.ndarray:
    """MATLAB's ``restrictions{k,1} = ...``: an n x 1 cell ({} when empty)."""
    out = np.empty((len(items), 1) if items else (0, 0), dtype=object)
    for k, x in enumerate(items):
        out[k, 0] = x
    return out


def _off_diagonal_nonzero(m) -> bool:
    """``dotProducts = m*m'; any(dotProducts(~diag(ones(length(dotProducts),1))))``."""
    m = _matrix(m)
    if m.size == 0:
        return False
    dots = m @ m.T
    off = ~np.eye(dots.shape[0], dtype=bool)
    return bool(np.any(dots[off]))


def _contrasts_replaced_text(contrasts, number_contrasts, number_evs) -> str:
    """The script-mode warning when MATLAB's rule (getGlmTestParamsGUI.m:19-22) replaces given
    contrasts by eye(numberContrasts, numberEVs)."""
    if isinstance(contrasts, str):
        why = f"is text ({contrasts!r})"
    elif not _isnumeric(contrasts):
        why = "is not a matrix of numbers (rows of different lengths, or values that are not " \
              "numbers)"
    else:
        why = f"has {_shape(contrasts)[1]} columns for {number_evs} EVs"
    return (f"(getGlmTestParamsGUI) params.contrasts {why}: replaced by "
            f"eye({number_contrasts},{number_evs}), each of the first EVs alone (MATLAB's rule, "
            "getGlmTestParamsGUI.m:19-22). Give a row of numbers per contrast with one column per "
            f"EV ({number_evs} here)")


def _restrictions_replaced_text(restrictions, number_ftests, number_evs) -> str:
    """The script-mode warning when MATLAB's rule (getGlmTestParamsGUI.m:40-46) replaces given
    restrictions by numberFtests empty matrices (discarded afterwards)."""
    n = len(restrictions)
    if n != number_ftests:
        why = f"holds {n} F-test{'s' if n != 1 else ''} but numberFtests is {number_ftests}"
    else:
        why = f"has {_shape(restrictions[0])[1]} columns in its first matrix for {number_evs} EVs"
    what = "the F-tests are dropped" if not number_ftests else \
        (f"replaced by {number_ftests} empty restriction matri"
         f"{'x, which is' if number_ftests == 1 else 'ces, which are'} discarded")
    return (f"(getGlmTestParamsGUI) params.restrictions {why}: {what} (MATLAB's rule, "
            "getGlmTestParamsGUI.m:40-46). params.restrictions holds one restriction matrix per "
            "F-test -- a list of matrices, a row per contrast tested; a 2-D numpy array alone is "
            "one F-test: one F-test of the rows [1, -1, 0] and [0, 1, -1] is "
            "[[[1, -1, 0], [0, 1, -1]]] --, and numberFtests says how many there are")


def get_glm_test_params_gui(v, params, use_default=False, *, refuse_raises=None,
                            fix_contingent_popups=True, matlab=False, say_changes=None):
    """``params = getGlmTestParamsGUI(thisView, params, useDefault)``: the dialog 'Statistics Menu
    (Contrasts, parametricT-tests and F-tests)' -- the contrasts matrix (a row per contrast, a
    column per EV), the T-tests' side, each F-test's name and restriction matrix, the HRF
    components to test and how to combine them, FDR / FWE adjustments, the contrast overlays'
    alpha, the threshold and whether to show the advanced menu; then
    :func:`get_glm_advanced_statistic_params_gui` (``refuse_raises`` and
    ``fix_contingent_popups`` go to it). Empty contrasts and F-tests are discarded (with a
    warning). Returns the params, None for Cancel (or a failed check in script mode),
    :data:`CLOSED` for a window's close button.

    MATLAB's rules for given values that do not fit (getGlmTestParamsGUI.m:19-22, 40-46, 54-56)
    are kept -- contrasts that are not a matrix of numbers with a column per EV become
    eye(numberContrasts, numberEVs), restrictions whose number differs from numberFtests (or whose
    first matrix has another number of columns) empty matrices, which are discarded,
    componentsToTest of another length ones --; in script mode, where no dialog shows the change,
    each says so in a warning (the port's; none with ``matlab``, as MATLAB's silence).
    ``say_changes`` decides it instead (glmAnalysisGUI passes its own script mode: a design
    without contrasts and F-tests turns defaultParams on for this dialog in a GUI session too,
    glmAnalysisGUI.m:280, where the user chose the numbers)."""
    use_default = bool(use_default)
    script_mode = use_default or not _interactive()
    say_changes = (script_mode and not bool(matlab)) if say_changes is None \
        else bool(say_changes) and not bool(matlab)
    keep_asking = True
    params = _struct(params)
    # a script's contrasts given as Python lists (rows of numbers) are the matrix MATLAB holds:
    # without this, MATLAB's isnumeric test below (meant for eventRelatedGlm's text contrasts
    # 'None' / 'All') replaced them by eye(numberContrasts, numberEVs) without a word; so are the
    # cells such lists were saved as before 2026-12-06, and the restrictions' cells of cells
    params = _numeric_sequence_as_matrix(params, "contrasts")
    if "restrictions" in params and iscell(params.restrictions):
        try:
            params.restrictions = restriction_cell(params.restrictions)
        except ValueError:                            # (text, ragged rows: MATLAB's rule below)
            pass

    while keep_asking:                                                      # :14
        number_evs = int(_num(params.numberEVs))
        if "contrasts" in params and isinstance(params.contrasts, str) and params.contrasts == "all":
            params.numberContrasts = params.numberEVs                       # :16-18
        number_contrasts = int(_num(params.numberContrasts))
        if _not_defined(params, "contrasts") or not _isnumeric(params.contrasts) or \
                _shape(params.contrasts)[1] != number_evs:                  # :19-22
            if say_changes and not _not_defined(params, "contrasts") and \
                    not (isinstance(params.contrasts, str) and params.contrasts == "all"):
                mlr.warn(_contrasts_replaced_text(params.contrasts, number_contrasts, number_evs))
            params.contrasts = np.eye(number_contrasts, number_evs)
        contrasts = _matrix(params.contrasts)
        if number_contrasts > contrasts.shape[0]:                           # :24-28
            contrasts = np.vstack([contrasts, np.zeros((number_contrasts - contrasts.shape[0],
                                                        contrasts.shape[1]))])
        elif number_contrasts < contrasts.shape[0]:
            contrasts = contrasts[:number_contrasts, :]
        params.contrasts = contrasts
        if _not_defined(params, "tTestSide"):                               # :29-31
            params.tTestSide = "Both"

        number_ftests = int(_num(params.numberFtests))
        if _not_defined(params, "fTestNames") or _numel(params.fTestNames) != number_ftests:
            params.fTestNames = [_ftest_name(k) for k in range(1, number_ftests + 1)]   # :33-39
        restrictions = _cell_list(params.restrictions) if "restrictions" in params else []
        if _not_defined(params, "restrictions") or len(restrictions) != number_ftests or \
                _shape(restrictions[0])[1] != number_evs:                   # :40-46
            if say_changes and not _not_defined(params, "restrictions") and restrictions:
                mlr.warn(_restrictions_replaced_text(restrictions, number_ftests, number_evs))
            params.restrictions = [np.zeros((number_evs - 1, number_evs))
                                   for _ in range(number_ftests)]

        # the model HRF, for the number of components per EV (all scans are assumed to have the
        # same sampling: needed for the deconvolution case)                 :48-53
        scans = _scans(params.scanNum)
        frame_period = _num(view_get(v, "framePeriod", scans[0],
                                     view_get(v, "groupNum", params.groupName)))
        sp_first = _scan_params_list(params)[scans[0] - 1]
        _hp, hrf = _feval_hrf(params.hrfModel, params.hrfParams,
                              frame_period / _num(sp_first.estimationSupersampling), None, True,
                              nargout=2)
        n_components = int(np.atleast_2d(np.asarray(hrf, dtype=float)).shape[1]) \
            if np.ndim(hrf) >= 2 else (1 if np.size(hrf) else 0)
        if _not_defined(params, "componentsToTest") or \
                _numel(params.componentsToTest) != n_components:            # :54-56
            if say_changes and not _not_defined(params, "componentsToTest"):
                mlr.warn(f"(getGlmTestParamsGUI) params.componentsToTest has "
                         f"{_numel(params.componentsToTest)} entries for the {n_components} "
                         f"component{'s' if n_components != 1 else ''} of each EV "
                         f"({params.hrfModel}): replaced by "
                         f"ones(1,{n_components}), every component tested (MATLAB's rule, "
                         "getGlmTestParamsGUI.m:54-56)")
            params.componentsToTest = np.ones((1, n_components))
        if _not_defined(params, "componentsCombination"):                   # :57-74
            params.componentsCombination = "Or"
        if _not_defined(params, "fweAdjustment"):
            params.fweAdjustment = 0.0
        if _not_defined(params, "fdrAdjustment"):
            params.fdrAdjustment = 1.0
        if _not_defined(params, "alphaContrastOverlay"):
            params.alphaContrastOverlay = "FDR"
        if _not_defined(params, "statisticalThreshold"):
            params.statisticalThreshold = .05
        if _not_defined(params, "showAdvancedStatisticMenu"):
            params.showAdvancedStatisticMenu = 0.0

        t_test_side_menu = _put_on_top(params.tTestSide, ["Both", "Right", "Left"])      # :76-78
        combination_menu = _put_on_top(params.componentsCombination, ["Add", "Or"])
        alpha_menu = _put_on_top(params.alphaContrastOverlay, ["FDR", "FWE", "Uncorrected", "None"])

        contrast_visible = "visible=1" if number_contrasts else "visible=0"  # :80-99
        t_test_visible = "visible=1" if _true(params.computeTtests) else "visible=0"
        f_test_visible = "visible=1" if number_ftests else "visible=0"
        test_visible = "visible=1" if (_true(params.computeTtests) or number_ftests) else "visible=0"
        component_visible = "visible=1" if ((_true(params.computeTtests) or number_ftests)
                                            and n_components > 1) else "visible=0"

        ftest_names = list(_cell_list(params.fTestNames))
        restrictions = list(_cell_list(params.restrictions))
        params_info = [                                                     # :101-107
            ["EVnames", list(_cellstr(params.EVnames)), "type=stringarray", "editable=0",
             "Name of the EVs"],
            ["contrasts", _value_for_dialog(params.contrasts), contrast_visible, "incdec=[-1 1]",
             "incdecType=plusMinus",
             "Each row is a linear combination of EVs that defines a contrast of interest. Each "
             "contrast will be output as an overlay."],
            ["tTestSide", list(t_test_side_menu), t_test_visible, "type=popupmenu",
             "Sidedness of contrast T-tests (Both = two-sided, Right = one-sided positive, Left = "
             "one-sided negative)"],
        ]
        for k in range(1, number_ftests + 1):                               # :108-113
            params_info.append([fix_bad_chars(_ftest_name(k)), ftest_names[k - 1], f_test_visible,
                                "Name of F-test " + num2str(k)])
            params_info.append([fix_bad_chars("restriction%2d" % k),
                                _value_for_dialog(restrictions[k - 1]), f_test_visible,
                                "incdec=[-1 1]", "incdecType=plusMinus",
                                "Restriction matrix defining F-test " + num2str(k) + "."])
        params_info += [                                                    # :114-123
            ["componentsToTest", _value_for_dialog(params.componentsToTest), component_visible,
             "Vector defining which HRF component of each EV are tested for significance. Put "
             "zeros to exclude components or a non-zero weight to include them. "],
            ["componentsCombination", list(combination_menu), component_visible, "type=popupmenu",
             "How to combine EV components. 'Add' adds the weighted components into a single EV "
             "for contrasts/F-test. 'Or' ignores the weights and tests contrasts/F-tests at any "
             "component that is not 0. Note that 'Or' is not compatible with one-sided T-tests"],
            ["fdrAdjustment", params.fdrAdjustment, test_visible, "type=checkbox",
             "Adjusts test outcomes for false discovery rate control (see advanced menu to change "
             "the method; default is the adaptive step-up method)"],
            ["fweAdjustment", params.fweAdjustment, test_visible, "type=checkbox",
             "Adjusts test outcomes for familywise error rate control by Bonferroni-type methods "
             "(see advanced menu to change the method; default is the adaptive step-down method)"],
            ["alphaContrastOverlay", list(alpha_menu), test_visible, "type=popupmenu",
             "Sets alpha overlay of contrast overlay(s) to one of the computed significance "
             "values."],
            ["statisticalThreshold", params.statisticalThreshold, test_visible, "minmax=[0 1]",
             "Threshold (expressed as a p-value) that will be applied to the statistical maps. "
             "The threshold is not applied to the data themselves but to the range property of "
             "the overlay and can therefore be modified after running the analysis. The "
             "threshold p-value is automatically converted to the corresponding Z or -log10(P) "
             "value."],
            ["showAdvancedStatisticMenu", params.showAdvancedStatisticMenu, test_visible,
             "type=checkbox",
             "Advanced settings for correlated noise correction, test outputs, FDR/FWE "
             "corrections, bootstrap/permutation tests and confidence intervals."],
        ]

        temp = _ask(params_info, "Statistics Menu (Contrasts, parametricT-tests and F-tests)",
                    use_default, fix_contingent_popups)                     # :125-129
        if _empty(temp):                                                    # :132-135
            return temp

        params = mr_params_copy_fields(temp, params)                        # :137
        # check that contrasts are not empty                                 :139-153
        actual_contrasts = 0
        if is_empty(params.contrasts):
            params.contrasts = None         # (mrParamsDialog returns '' for an empty array)
        else:
            c = _matrix(params.contrasts)
            kept = []
            for k in range(number_contrasts):
                if not np.any(c[k, :]):
                    mlr.warn("(getGlmTestParamsGUI) Discarding empty contrast")
                else:
                    actual_contrasts += 1
                    kept.append(c[k, :])
            params.contrasts = np.vstack(kept) if kept else np.zeros((0, c.shape[1]))
        params.numberContrasts = float(actual_contrasts)
        if not actual_contrasts:                                            # :154-156
            params.computeTtests = 0.0

        all_contrasts = _matrix(params.contrasts)                           # :158-163
        if _off_diagonal_nonzero(all_contrasts):
            mlr.warn("(getGlmTestParamsGUI) Contrasts are not pairwise orthogonal.")

        # check that F-tests are not empty                                   :166-181
        kept_restrictions, kept_names = [], []
        actual_ftests = 0
        for k in range(1, number_ftests + 1):
            rname = fix_bad_chars("restriction%2d" % k)
            this = params[rname]
            params = mr_params_remove_field(params, rname)
            m = None if (this is None or isinstance(this, str)) else _matrix(this)
            if m is None or not np.any(m):
                mlr.warn("(getGlmTestParamsGUI) Discarding F-test with empty restriction matrix.")
            else:
                actual_ftests += 1
                kept_names.append(params[fix_bad_chars(_ftest_name(k))])
                kept_restrictions.append(m)
                all_contrasts = m if all_contrasts.size == 0 else np.vstack([all_contrasts, m])
            params = mr_params_remove_field(params, fix_bad_chars(_ftest_name(k)))
        restrictions_cell = _column_cell(kept_restrictions)
        names_cell = cell_row(kept_names, empty=(0, 0))       # ({} when there is none)
        params = mr_params_copy_fields(mr_params_default([                  # :182-187
            ["fTestNames", names_cell, "Self-explanatory"],
            ["restrictions", restrictions_cell,
             "Restrictions matrix defining F-tests. Each line of each matrix defines a contrast "
             "of EVs."]]), params)
        params.restrictions = restrictions_cell   # (mrParamsDefault changed these two values)
        params.fTestNames = names_cell

        orthogonal = True                                                   # :190-197
        for k, r in enumerate(kept_restrictions, start=1):
            if _off_diagonal_nonzero(r):
                mlr.warn("(getGlmTestParamsGUI) Contrasts for restriction matrix %i are not "
                         "pairwise orthogonal." % k)
                orthogonal = False

        # the correction (FDR or FWE) of the chosen alpha overlay            :200-207
        if _true(params.computeTtests) and params.alphaContrastOverlay == "FDR" \
                and not _true(params.fdrAdjustment):
            params.fdrAdjustment = 1.0
            mlr.warn("(getTestParamsGUI) setting params.fdrAdjustment to Yes because it is the "
                     "selected contrast overlay alpha")
        if _true(params.computeTtests) and params.alphaContrastOverlay == "FWE" \
                and not _true(params.fweAdjustment):
            params.fweAdjustment = 1.0
            mlr.warn("(getTestParamsGUI) setting params.fweAdjustment to Yes because it is the "
                     "selected contrast overlay alpha")

        # consistency of parameters                                          :210-230
        if _true(params.numberContrasts) and _true(params.computeTtests) and \
                params.tTestSide != "Both" and \
                int(np.count_nonzero(np.asarray(params.componentsToTest, dtype=float))) > 1 and \
                params.componentsCombination == "Or":
            mlr.warn("(getTestParamsGUI) One-sided T-tests on several EV components with 'Or' "
                     "combination are not implemented")
        elif not orthogonal:
            pass
        else:
            params.numberFtests = float(actual_ftests)
            params.numberContrasts = float(actual_contrasts)
            temp = get_glm_advanced_statistic_params_gui(
                v, params, use_default, refuse_raises=refuse_raises,
                fix_contingent_popups=fix_contingent_popups)
            if _empty(temp):                    # Cancel: this dialog again
                if temp is CLOSED:
                    return temp
                keep_asking = True
            else:
                params = temp
                keep_asking = False
        if keep_asking and script_mode:         # :231-234
            return None
    return params


def _value_for_dialog(x):
    """A numeric default for a paramsInfo row as MATLAB passes it: a number for a scalar, a 2-D
    array otherwise, an empty array (which the dialog shows as an empty string)."""
    if x is None or (isinstance(x, str) and x == ""):
        return np.zeros((0, 0))
    if isinstance(x, str):
        return x
    a = _matrix(x)
    if a.size == 1:
        return float(a[0, 0])
    return a.copy()


# ==============================================================================================
# getGlmAdvancedStatisticParamsGUI.m
# ==============================================================================================
def get_glm_advanced_statistic_params_gui(v, params, use_default=False, *, refuse_raises=None,
                                          fix_contingent_popups=True):
    """``params = getGlmAdvancedStatisticParamsGUI(thisView, params, useDefault)``: the dialog
    'Advanced Statistics Menu' -- noise-correlation correction, the test output (P, Z or
    -log10(P): the 'statisticalTestOutput' preference by default), parametric tests, the FWE and
    FDR methods, true-null estimation, the bootstrap/permutation options and TFCE (disabled when
    the 'fslPath' preference says FSL is not installed) -- shown only when
    ``params.showAdvancedStatisticMenu`` is set; otherwise its defaults are taken. Returns the
    params, None for Cancel (or a failed check in script mode, or when the menu was not shown:
    MATLAB would then ask again with the same answer for ever -- the statistics menu comes back),
    :data:`CLOSED` for the window's close button.

    Options that are not ported are refused. When a dialog can show the reset -- someone is asked
    and the defaults were not asked for -- each is warned about and reset, and the dialog comes
    back with the choices reset: also when the statistics menu did not ask for it (params that
    ask for bootstrap tests with showAdvancedStatisticMenu off, a Recompute of a MATLAB analysis),
    so that the analysis never silently runs without an option the params ask for. Otherwise
    (``use_default``, no GUI, or ``refuse_raises``) NotImplementedError.
    ``fix_contingent_popups``: mrParamsDefault's (:func:`glm_analysis_gui`)."""
    use_default = bool(use_default)
    refuse_raises = bool(refuse_raises) or use_default or not _interactive()
    show_anyway = False                     # (a refusal must be seen: the dialog is shown)
    keep_asking = True
    params = _struct(params)

    while keep_asking:                                                      # :14
        defaults = (("covCorrectionMethod", "generalizedLeastSquares"),     # :16-86
                    ("covEstimation", "singleTukeyTapers"), ("covFactorization", "Cholesky"),
                    ("outputStatistic", 0.0), ("testOutput", None), ("bootstrapIntervals", 0.0),
                    ("alphaConfidenceIntervals", 0.05), ("TFCE", 0.0), ("parametricTests", 1.0),
                    ("bootstrapTests", 0.0), ("permutationTests", 0.0), ("nResamples", 10000.0),
                    ("bootstrapFweAdjustment", 0.0), ("permutationFweAdjustment", 0.0),
                    ("resampleFweMethod", "Adaptive Step-down"), ("fweAdjustment", 0.0),
                    ("fweMethod", "Adaptive Step-down"), ("fdrAdjustment", 0.0),
                    ("fdrAssumption", "Independence/Positive dependence"),
                    ("fdrMethod", "Adaptive Step-up"), ("trueNullsEstimationMethod", "Least Squares"),
                    ("trueNullsEstimationThreshold", .05), ("noDoubleBootstrap", 0.0))
        for name, value in defaults:
            if _not_defined(params, name):
                params[name] = get_pref("statisticalTestOutput") if name == "testOutput" else value

        if str(get_pref("fslPath")) == "FSL not installed":                 # :88-93
            params.TFCE = 0.0
            tfce_option = "enable=0"
        else:
            tfce_option = "visible=1"

        cov_method_menu = _put_on_top(params.covCorrectionMethod,           # :95-103
                                      ["varianceCorrection", "preWhitening",
                                       "generalizedLeastSquares"])
        cov_estimation_menu = _put_on_top(params.covEstimation,
                                          ["singleTukeyTapers", "dampenedOscillator"])
        cov_factorization_menu = _put_on_top(params.covFactorization, ["Cholesky"])
        test_output_menu = _put_on_top(params.testOutput, ["P value", "Z value", "-log10(P) value"])
        resample_fwe_menu = _put_on_top(params.resampleFweMethod,
                                        ["Single-step", "Adaptive Single-step", "Step-down",
                                         "Adaptive Step-down"])
        fdr_assumption_menu = _put_on_top(params.fdrAssumption,
                                          ["Independence/Positive dependence", "None"])
        fwe_method_menu = _put_on_top(params.fweMethod,
                                      ["Single-step (Bonferroni)", "Adaptive Single-step",
                                       "Step-down (Holm)", "Adaptive Step-down",
                                       "Step-up (Hochberg)", "Hommel"])
        fdr_method_menu = _put_on_top(params.fdrMethod,
                                      ["Step-up", "Adaptive Step-up", "Two-stage Step-up",
                                       "Multiple-stage Step-down", "Multiple-stage Step-up"])
        true_nulls_menu = _put_on_top(params.trueNullsEstimationMethod,
                                      ["Lowest Slope", "Raw P-values Cut-off", "Least Squares"])

        params_info = [                                                     # :105-130
            ["covCorrection", params.covCorrection, "type=checkbox",
             "(EXPERIMENTAL) Correction for temporally-correlated noise. Correcting for noise "
             "correlation is important for single-subject level statistics but significantly "
             "increases analysis time. Uncorrected correlated noise biases statistical "
             "significance of contrasts/F-tests but should not affect parameter estimates "
             "(contrasts values)."],
            ["covCorrectionMethod", list(cov_method_menu), "type=popupmenu",
             "contingent=covCorrection",
             "Type of noise correlation correction. Generalized least square is the preferred "
             "method, but pre-whitening gives identical results and is more efficient in "
             "conjunction with bootstrap/permutation statistics. Variance correction is less "
             "conservative but faster (see Wiki for the different algorithms and computing time "
             "comparison)."],
            ["covEstimation", list(cov_estimation_menu), "visible=0", "type=popupmenu",
             "contingent=covCorrection", "Type of Estimation of the noise covariance matrix"],
            ["covFactorization", list(cov_factorization_menu), "visible=0", "type=popupmenu",
             "contingent=covCorrection",
             "Type of factorization of the covariance matrix for the computation of the "
             "pre-whitening filter"],
            ["outputStatistic", params.outputStatistic, "type=checkbox",
             "Outputs the statistic (T/F) as an overlay in addition to the Z-transform/P value"],
            ["testOutput", list(test_output_menu), "type=popupmenu",
             "Type of statistics for output overlay.  P: outputs the probability value associated "
             "with the T/F statistic. Z: outputs standard normal values associated with "
             "probability p. Default output can be set using mrSetPref. P-values less than 1e-16 "
             "will be replaced by 0, corresponding Z values by +/-8.209536145151493, and "
             "corresponding -10log(P) values by 15.653559774527022"],
            ["parametricTests", params.parametricTests, "type=checkbox",
             "Performs parametric T-tests on contrasts and parametric F-tests. Disable this if you "
             "only want bootstrap or permutation-based T/F-tests."],
            ["fweAdjustment", params.fweAdjustment, "type=checkbox",
             "Whether to perform adjustments for Bonferroni-type familywise error rate (FWER) "
             "control"],
            ["fweMethod", list(fwe_method_menu), "contingent=fweAdjustment", "type=popupmenu",
             "Bonferroni-type FWER control method. Hommel method is the most powerful of "
             "non-adaptive methods. Adaptive methods estimate the number of true Null hypotheses "
             "from the raw p-values, making the procedure more powerful, but are only implemented "
             "for single-step and step-up methods."],
            ["fdrAdjustment", params.fdrAdjustment, "type=checkbox",
             "Whether to perform adjustments for false discovery rate (FDR) control"],
            ["fdrAssumption", list(fdr_assumption_menu), "contingent=fdrAdjustment",
             "type=popupmenu",
             "Distributional assumption for the FDR adjustment methods. Most FDR methods assume "
             "that tests are independent or positively correlated, although some have a "
             "correcting factor in case no such assumption is made"],
            ["fdrMethod", list(fdr_method_menu), "contingent=fdrAdjustment", "type=popupmenu",
             "Type of FDR control adjustment method. The multistep adaptive method is supposedly "
             "the most powerful"],
            ["trueNullsEstimationMethod", list(true_nulls_menu), "type=popupmenu",
             "Method to estimate the number of true null outcomes for adaptive adjustment "
             "methods"],
            ["trueNullsEstimationThreshold", params.trueNullsEstimationThreshold,
             "Raw p-values cutoff for true nulls estimation"],
            ["bootstrapTests", params.bootstrapTests, "type=checkbox",
             "(EXPERIMENTAL) Performs non-parametric residual bootstrap tests on T/F values. "
             "Bootstrapping consists in resampling the residuals with replacement after OLS/GLS "
             "fit, using these bootstrapped residuals as the new time-series for OLS/GLS fitting "
             "and estimating the null-hypothesis distributions for nResamples resamplings."],
            ["permutationTests", params.permutationTests, "type=checkbox",
             "(EXPERIMENTAL) Performs non-parametric permutation tests on contrasts/F values. "
             "Permutations constist in shuffling stimulus event labels, re-fitting the GLM using "
             "OLS/GLS and estimating the null-hypothesis distribution for each statistic for "
             "nResamples permutations."],
            ["nResamples", params.nResamples, "minmax=[10 inf]",
             "Number of iterations for bootstrap/permutation tests."],
            ["bootstrapIntervals", params.bootstrapIntervals, "type=checkbox",
             "(EXPERIMENTAL) Whether to compute bootstrap confidence intervals for contrasts and "
             "parameter estimates"],
            ["alphaConfidenceIntervals", params.alphaConfidenceIntervals,
             "contingent=bootstrapIntervals", "minmax=[0 1]",
             "Confidence Intervals will be computed as quantiles [alpha/2 1-alpha/2] of the "
             "bootstrap-estimated null distribution"],
            ["bootstrapFweAdjustment", params.bootstrapFweAdjustment, "type=checkbox",
             "(EXPERIMENTAL) Adjusts P-values for familywise error rate control by residuals "
             "bootstrapping."],
            ["permutationFweAdjustment", params.permutationFweAdjustment, "type=checkbox",
             "(EXPERIMENTAL) Adjusts P-values for familywise error rate control by permutations."],
            ["resampleFweMethod", list(resample_fwe_menu), "type=popupmenu",
             "Bootstrap/permutation-based family-wise error control method. Adaptive methods "
             "estimate the number of true Null hypotheses form the raw p-values. Adaptive "
             "Step-down is the most powerful"],
            ["noDoubleBootstrap", params.noDoubleBootstrap, "type=checkbox",
             "Prevents boostrap-based FWER control adjustment on bootstrap P-value to spare "
             "memory"],
            ["TFCE", params.TFCE, tfce_option, "type=checkbox",
             "Performs Threshold Free Cluster Enhancement on T/F maps using fslmaths. This option "
             "is only enabled if a path is specified for FSL by running "
             "mrSetPref('fslPath','yourpath'). In addition it can only be used in conjonction "
             "with bootstrap/permutation tests or resample-based FWER control adjustment."],
        ]

        dialog_shown = (_true(params.showAdvancedStatisticMenu) or show_anyway) and not use_default
        temp = _ask(params_info, "Advanced Statistics Menu", not dialog_shown,
                    fix_contingent_popups)                                  # :132-136
        if _empty(temp):                                                    # :139-142
            return temp
        # no dialog shown (or nobody to ask): asking again gives the same answer
        script_mode = not dialog_shown or not _interactive()

        params = mr_params_copy_fields(temp, params)                        # :144
        if is_empty(params.TFCE):           # (mrParamsGet empties disabled fields)  :146-148
            params.TFCE = 0.0

        params, refused = _refuse(_ADVANCED_REFUSED, params, "getGlmAdvancedStatisticParamsGUI",
                                  refuse_raises)
        in_rois = params.analysisVolume in ("Loaded ROI(s)", "Visible ROI(s)")
        any_tests = _true(params.computeTtests) or _true(params.numberFtests)
        resample_fwe = _true(params.bootstrapFweAdjustment) or \
            _true(params.permutationFweAdjustment)
        first_sp = _scan_params_list(params)[_scans(params.scanNum)[0] - 1]
        if refused:
            show_anyway = True                      # the dialog again, with the choices reset
            continue
        elif any_tests and _true(params.permutationTests) and \
                first_sp.stimDurationMode in ("From file", "Block"):        # :151-152
            mlr.warn("(getTestParamsGUI) Permutation tests are not compatible with stimulus "
                     "duration from log file or block mode")
        elif _true(params.TFCE) and _true(params.parametricTests) and resample_fwe and \
                params.resampleFweMethod in ("Step-down", "Adaptive Step-down"):
            mlr.warn("(getTestParamsGUI) Step-down resample-based FWE adjustment is not "
                     "implemented for TFCE-transformed data")
        elif _true(params.TFCE) and _true(params.parametricTests) and resample_fwe and \
                params.resampleFweMethod == "Adaptive Single-step":
            mlr.warn("(getTestParamsGUI) Adaptive resample-based FWE adjustment is not "
                     "implemented for TFCE-transformed data")
        elif _true(params.fdrAdjustment) and params.fdrAssumption == "None" and \
                params.fdrMethod in ("Adaptive Step-down", "Multiple-stage Adaptive Step-up"):
            mlr.warn("(getTestParamsGUI) Multi-stage and Step-down adaptive FDR adjustments "
                     "require the assumption that voxel are independent or positively correlated")
        elif _true(params.bootstrapTests) and not in_rois:
            mlr.warn("(getTestParamsGUI) Bootstrap tests are currently only allowed for ROI(s) "
                     "analyses")
        elif _true(params.bootstrapFweAdjustment) and _true(params.bootstrapTests) and not in_rois:
            mlr.warn("(getTestParamsGUI) Resampled-based FWE adjustments are currently only "
                     "allowed for ROI(s) analyses")
        elif _true(params.permutationTests):
            # MATLAB's check reads allContrasts, which getGlmTestParamsGUI does not pass here:
            # "Undefined function or variable" (permutation tests are refused above anyway)
            raise NameError("Undefined function or variable 'allContrasts'.")
        elif _true(params.TFCE) and not (_true(params.bootstrapTests) or resample_fwe
                                          or _true(params.permutationTests)):
            mlr.warn("(getTestParamsGUI) TFCE requires resampling tests (bootstrap, permutation "
                     "or resample-based FWE control)")
        elif _true(params.permutationTests) and _true(params.permutationFweAdjustment) and \
                not _true(params.parametricTests):
            mlr.warn("(getTestParamsGUI) permutation-based adjustment for permutation tests is "
                     "not implemented")
        elif _true(params.bootstrapFweAdjustment) and not (_true(params.bootstrapTests)
                                                           or _true(params.parametricTests)):
            mlr.warn("(getTestParamsGUI) bootstrap-based FWE adjustments must be performed on "
                     "bootsrap or parametric tests")
        elif _true(params.permutationFweAdjustment) and not (_true(params.permutationTests)
                                                             or _true(params.parametricTests)):
            mlr.warn("(getTestParamsGUI) permutation-based FWE adjustments must be performed on "
                     "permutation or parametric tests")
        elif (_true(params.fweAdjustment) or _true(params.fdrAdjustment)) and \
                not (_true(params.permutationTests) or _true(params.parametricTests)
                     or _true(params.bootstrapTests)):
            mlr.warn("(getTestParamsGUI) FWE/FDR adjustments must be performed on "
                     "bootstrap/permutation/parametric tests")
        else:
            keep_asking = False
        if keep_asking and (use_default or script_mode):   # :178-181
            return None
    return params
