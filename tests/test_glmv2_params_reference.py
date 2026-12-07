"""GLM_v2's dialogs against MATLAB: glmAnalysisGUI with defaultParams on the 7T session, as
validation/glmv2_check.m called it (suite 'glmv2' of tests/_reference.py; the tests skip while
validation/reference_glmv2.mat is missing).

The script records every dialog call in ``ref.defaultParams`` (1 x N: name, run, dialog --
'glmAnalysisGUI', or 'getGlmTestParamsGUI' for the two settings the statistics dialog refuses,
which through glmAnalysisGUI with defaultParams loop for ever in MATLAB --, preset -- the params
given --, input -- getGlmTestParamsGUI's params: an accepted variant's glmAnalysisGUI output
with the refused setting made --, output -- the params the dialog returned, [] when its checks
refused the settings --, log -- the command-window text, the dialogs' warnings among it --,
error, seconds), on the Concatenation group with scan 1 current; the last cases (the ROI runs
and visibleRoiWithoutSelection) after two ROIs were made in memory (``ref.rois``). Each run's
``ref.runs(k).params`` is what glmAnalysis got and ``ref.runs(k).analysis.params`` what it stored.
The comparisons: every field of every output (paramInfo entry by entry, the callbacks aside --
MATLAB's are described as text in the file), the dialogs' warnings, and Recompute -- a stored
analysis' params through glmAnalysisGUI again give the params of its run."""

import re

import numpy as np
import pytest

from _reference import reference
from mrpytools.analysis.glmv2.dialogs import HIGHPASS_DESIGN_HELP_ADDITION, glm_analysis_gui
from mrpytools.core.mlr import close_session, open_session
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.io.matfile import MatOpaque, MatStruct, MatStructArray, is_empty
from mrpytools.mlab import cell_items, iscell

pytestmark = pytest.mark.matlab_reference("glmv2")

ROI_VOLUMES = ("Loaded ROI(s)", "Visible ROI(s)")


@pytest.fixture(scope="module")
def ref():
    return reference("glmv2")


@pytest.fixture
def ref_view(ref, er_session_dir):
    """The view glmv2_check.m used: the Concatenation group, scan 1 current; and the preferences
    the dialogs read as MATLAB had them (ref.prefs: testOutput's default, TFCE's row without FSL,
    the largest array a dialog shows), in memory for the test."""
    from mrpytools.core.prefs import set_pref
    prefs = ref.get("prefs") if isinstance(ref.get("prefs"), MatStruct) else MatStruct()
    for name in ("statisticalTestOutput", "fslPath", "maxArrayWidthForParamsDialog",
                 "maxArrayHeightForParamsDialog"):
        if name in prefs and not _empty(prefs[name]):
            set_pref(name, prefs[name])
    open_session(er_session_dir)
    v = new_view()
    view_set(v, "curGroup", view_get(v, "groupNum", "Concatenation"))
    view_set(v, "curScan", 1)
    yield v
    close_session()


def _items(x) -> list:
    if x is None:
        return []
    if isinstance(x, MatStructArray):
        return list(x)
    if isinstance(x, MatStruct):
        return [x]
    return [e for e in cell_items(x)] if iscell(x) else [x]


def _text(x) -> str:
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    if isinstance(x, np.ndarray) and x.dtype.kind in "US":
        return "\n".join(str(s) for s in np.ravel(x))
    return str(x)


def _empty(x) -> bool:
    if isinstance(x, (MatStruct,)):
        return False
    try:
        return is_empty(x) or (isinstance(x, np.ndarray) and x.size == 0)
    except Exception:  # noqa: BLE001
        return False


def _num(x):
    if isinstance(x, (bool, np.bool_)):
        return np.array([[float(x)]])
    a = np.asarray(x, dtype=float)
    return a.reshape(1, -1) if a.ndim < 2 else a


def _isnum(x) -> bool:
    if isinstance(x, (bool, np.bool_, int, float, np.integer, np.floating)):
        return True
    return isinstance(x, np.ndarray) and x.dtype.kind in "biuf"


def compare(py, ml, path, out, *, callbacks=False):
    """Differences between the Python value and MATLAB's (as the file holds it), appended to
    ``out`` as 'path: ...'. Empties ([] / '' / {}) are equal; numbers within 1e-12 (relative);
    cells element by element (a list and an object array alike); in a paramInfo entry the value
    after 'callback' / 'callbackArg' is not compared (MATLAB's is described as text), and the
    help of the highpassDesign row is MATLAB's with the port's documented addition
    (dialogs.HIGHPASS_DESIGN_HELP_ADDITION: the switch also applies the model detrend,
    docs/differences.md "The model detrended like the data")."""
    if isinstance(ml, MatStructArray) and ml.size == 1:
        ml = ml[0]
    if _empty(ml) and _empty(py):
        return
    if isinstance(ml, MatStruct):
        if not isinstance(py, MatStruct):
            out.append(f"{path}: Python has {type(py).__name__}, MATLAB a struct")
            return
        missing = [k for k in ml.keys() if k not in py]
        extra = [k for k in py.keys() if k not in ml]
        if missing or extra:
            out.append(f"{path}: fields missing in Python {missing}, extra {extra}")
        for k in ml.keys():
            if k in py:
                compare(py[k], ml[k], f"{path}.{k}", out, callbacks=(k == "paramInfo") or callbacks)
        return
    if isinstance(ml, str) or isinstance(py, str):
        if _text(ml) != _text(py):
            out.append(f"{path}: Python {py!r}, MATLAB {ml!r}")
        return
    if iscell(ml) or (iscell(py) and not _isnum(ml)):
        a = _items(py) if not isinstance(py, (MatStruct,)) else [py]
        b = _items(ml)
        if len(a) != len(b):
            out.append(f"{path}: {len(a)} elements in Python, {len(b)} in MATLAB")
            return
        skip = False
        port_help = callbacks and bool(b) and isinstance(b[0], str) and b[0] == "highpassDesign"
        for k, (x, y) in enumerate(zip(a, b)):
            if skip:
                skip = False
                continue
            if callbacks and isinstance(y, str) and y.lower() in ("callback", "callbackarg"):
                skip = True
            if callbacks and (isinstance(x, MatOpaque) or callable(x)):
                continue
            if port_help and isinstance(x, str) and x.endswith(HIGHPASS_DESIGN_HELP_ADDITION):
                x = x[:-len(HIGHPASS_DESIGN_HELP_ADDITION)]
            compare(x, y, f"{path}{{{k + 1}}}", out, callbacks=callbacks)
        return
    if _isnum(ml) or isinstance(ml, (bool, np.bool_)):
        if not (_isnum(py) or isinstance(py, (bool, np.bool_))):
            out.append(f"{path}: Python {py!r}, MATLAB {ml!r}")
            return
        a, b = _num(py), _num(ml)
        if a.size != b.size or (a.size and a.shape != b.shape and a.ravel().size != b.ravel().size):
            out.append(f"{path}: shape {a.shape} in Python, {b.shape} in MATLAB")
            return
        if a.shape != b.shape:
            out.append(f"{path}: shape {a.shape} in Python, {b.shape} in MATLAB")
            return
        if not np.allclose(a, b, rtol=1e-12, atol=1e-12, equal_nan=True):
            out.append(f"{path}: Python {a.tolist()}, MATLAB {b.tolist()}")
        return
    if ml is None:
        out.append(f"{path}: Python {py!r}, MATLAB []")
        return
    if isinstance(ml, MatOpaque) or callable(py) or isinstance(py, MatOpaque):
        return
    out.append(f"{path}: cannot compare {type(py).__name__} with MATLAB's {type(ml).__name__}")


def _install_rois(ref, v, case_name):
    """The ROIs glmv2_check.m made in memory, with its showROIs / current ROI for the case."""
    rois = _items(ref.rois) if "rois" in ref and not _empty(ref.rois) else []
    if not rois:
        pytest.skip("the reference has no ROIs (glmv2_check.m could not make them)")
    if not (view_get(v, "numberOfRois") or 0):
        for r in rois:
            roi = r.roi.copy(deep=False) if isinstance(r.roi, MatStruct) else r.roi
            view_set(v, "newROI", roi)
    if case_name == "visibleRoiWithoutSelection":
        view_set(v, "showROIs", "selected")
    elif case_name == "roiLoaded":
        view_set(v, "showROIs", "all")
    elif case_name == "roiVisible":
        view_set(v, "currentROI", 1)
        view_set(v, "showROIs", "selected")


def _needs_rois(case) -> bool:
    """Whether MATLAB's view had the script's two ROIs for the case: the number of ROIs its
    glmAnalysisGUI listed -- the covEstimationBrainMask menu is [{'None'} roiNames]
    (glmAnalysisGUI.m:106) --, or, for a case without such an output (the refusals), the cases
    the script ran after making them. (The preset's analysisVolume says nothing: the case
    'loadedRoiWithoutRois' asks for 'Loaded ROI(s)' with no ROI loaded.)"""
    n = _matlab_roi_count(case)
    if n is not None:
        return n > 0
    return str(case.name) in ("visibleRoiWithoutSelection", "roiLoaded", "roiVisible")


def _matlab_roi_count(case):
    """How many ROIs MATLAB's glmAnalysisGUI saw, from its output's covEstimationBrainMask menu;
    None when the output has no paramInfo (MATLAB refused the settings)."""
    out = case.get("output")
    if not isinstance(out, MatStruct) or "paramInfo" not in out:
        return None
    for entry in _items(out.paramInfo):
        e = _items(entry)
        if e and _text(e[0]) == "covEstimationBrainMask":
            return len(_items(e[1])) - 1
    return None


def _remove_rois(v):
    """No ROI in the view (MATLAB's state before the script made its two)."""
    n = int(view_get(v, "numberOfRois") or 0)
    if n:
        view_set(v, "deleteROI", list(range(1, n + 1)))


def _warnings_of(log) -> list:
    """The mrWarnDlg lines of MATLAB's command-window text ('Warning: <message>')."""
    return [line[len("Warning: "):].strip() for line in _text(log).splitlines()
            if line.startswith("Warning: ")]


def _dialog(case) -> str:
    return _text(case.get("dialog")) or "glmAnalysisGUI"


def _run_case(v, case):
    """The call the script made: glmAnalysisGUI(preset) with defaultParams, or -- for the two
    refusals that loop in MATLAB -- getGlmTestParamsGUI(input) alone; with ``matlab=True``,
    MATLAB's dialogs: since 2026-12-06 the port keeps a saveName given (MATLAB replaces it by the
    current analysis' name, case saveNamePreset) and says in script mode when MATLAB's rules
    replace given contrasts or restrictions (MATLAB is silent, case restrictionsWithoutNumber)."""
    try:
        if _dialog(case) == "getGlmTestParamsGUI":
            from mrpytools.analysis.glmv2.dialogs import get_glm_test_params_gui
            given = case.get("input")
            if not isinstance(given, MatStruct):
                return ValueError("the reference has no input for this getGlmTestParamsGUI call")
            return get_glm_test_params_gui(v, given.copy(deep=False), True, matlab=True)
        preset = case.preset if isinstance(case.preset, MatStruct) else MatStruct()
        return glm_analysis_gui(v, params=preset, default_params=True, matlab=True)
    except Exception as e:  # noqa: BLE001
        return e


def test_reference_has_the_dialog_cases(ref):
    """The file holds the dialog calls (ref.defaultParams, with the fields this module reads) and
    the runs; the two settings the statistics dialog refuses are recorded as
    getGlmTestParamsGUI calls with their input (glmAnalysisGUI would loop on them)."""
    cases = _items(ref.defaultParams)
    assert cases, "ref.defaultParams is empty"
    for f in ("name", "preset", "output", "log", "error"):
        assert f in cases[0], f"ref.defaultParams has no field {f!r}: {list(cases[0].keys())}"
    assert "runs" in ref
    by_name = {str(c.name): c for c in cases}
    for name in ("derivOrRight", "nonOrthogonalRestriction"):
        if name in by_name:
            c = by_name[name]
            assert _dialog(c) == "getGlmTestParamsGUI", name
            assert _empty(c.get("error")), f"{name}: {_text(c.get('error'))}"
            assert isinstance(c.get("input"), MatStruct) and _empty(c.output), name


def test_default_params_match_matlab(ref, ref_view, headless_ui):
    """Every dialog call of the script, rerun with the same preset (or input) on the same view:
    every field of the params the same (or None where MATLAB's checks refused the settings --
    the port's getGlmTestParamsGUI returns None for MATLAB's [] --, or an error where MATLAB's
    failed), and the same warnings."""
    failures = []
    for case in _items(ref.defaultParams):
        name = str(case.name)
        if _needs_rois(case):
            _install_rois(ref, ref_view, name)
        else:
            _remove_rois(ref_view)
        n_warnings = len(headless_ui.warnings)
        got = _run_case(ref_view, case)
        warned = headless_ui.warnings[n_warnings:]
        if not _empty(case.get("error")):
            if not (got is None or isinstance(got, Exception)):
                failures.append(f"{name}: MATLAB failed ({_text(case.error)}), Python returned "
                                f"params")
            continue
        if isinstance(got, Exception):
            failures.append(f"{name}: Python raised {type(got).__name__}: {got}")
            continue
        if _empty(case.output):
            if got is not None:
                failures.append(f"{name}: MATLAB's checks refused the settings, Python returned "
                                f"params")
        elif got is None:
            failures.append(f"{name}: Python returned no params")
        else:
            diffs = []
            compare(got, case.output, name, diffs)
            failures += diffs
        expected = _warnings_of(case.log)
        warned = [w.strip() for w in warned]
        if _empty(case.output) and _dialog(case) == "glmAnalysisGUI":
            # (were a glmAnalysisGUI check to refuse the settings, MATLAB's loop would ask
            # again: the same warning several times; Python gives up after the first)
            warned, expected = sorted(set(warned)), sorted(set(expected))
        if warned != expected:
            failures.append(f"{name} ({_dialog(case)}): warnings {warned} in Python, {expected} "
                            f"in MATLAB")
    assert not failures, "\n".join(failures)


def _recompute_expected(run_params, stored_params, v):
    """The params a Recompute of the run's stored analysis gives in MATLAB: the run's, but with
    the EV dialog's stimDuration default taken from the stored scan params -- getGlmEVParamsGUI
    starts the field at [] and takes a stored stimDuration (getGlmEVParamsGUI.m:162-163), rounded
    to the frame period for a stimfile not of the 'eventtimes' type (:205-207), and the driver
    stored one where the EV dialog computed it (:292-294: a deconvolution, or 'Event-related'
    with 'Set value' supersampling). So the run's own paramInfo has [] there and a Recompute's
    has the stored value (the 'deconvolution' run: 1.5)."""
    import copy
    want = copy.deepcopy(run_params)
    stored = [s for s in _items(stored_params.get("scanParams"))]
    for k, sp in enumerate(_items(want.get("scanParams"))):
        if not isinstance(sp, MatStruct) or "paramInfo" not in sp or k >= len(stored):
            continue
        st = stored[k]
        if not isinstance(st, MatStruct) or _empty(st.get("stimDuration")):
            continue
        duration = float(np.ravel(np.asarray(st.stimDuration, dtype=float))[0])
        scan = int(np.ravel(np.asarray(sp.get("scanNum", k + 1), dtype=float))[0])
        stimfile = _items(view_get(v, "stimfile", scan))
        filetype = _text(stimfile[0].get("filetype")) if stimfile and \
            isinstance(stimfile[0], MatStruct) else ""
        if filetype != "eventtimes":
            fp = float(view_get(v, "framePeriod", scan))
            duration = max(fp, fp * float(np.round(duration / fp)))
        for entry in _items(sp.paramInfo):
            e = entry if isinstance(entry, np.ndarray) else None
            if e is not None and e.size > 1 and _text(e.ravel(order="F")[0]) == "stimDuration":
                flat = e.reshape(-1, order="F")
                flat[1] = duration
    return want


def test_recompute_of_matlabs_analyses(ref, ref_view, headless_ui):
    """Recompute: each run's stored analysis params (MATLAB-made: tseriesFile, hrfParams'
    maxModelHrf and the rest the driver added) through glmAnalysisGUI again give the params of
    its run -- the save name aside (MATLAB's glmAnalysisGUI replaces it by the current analysis'
    name, the port keeps it since 2026-12-06)."""
    failures, compared = [], 0
    for run in _items(ref.runs):
        analysis = run.get("analysis")
        if not isinstance(analysis, MatStruct) or "params" not in analysis or _empty(run.get("params")):
            continue
        if str(run.get("expectVolume")) in ROI_VOLUMES:
            _install_rois(ref, ref_view, str(run.name))
        try:
            got = glm_analysis_gui(ref_view, params=analysis.params, default_params=True)
        except Exception as e:  # noqa: BLE001
            failures.append(f"{run.name}: Python raised {type(e).__name__}: {e}")
            continue
        if got is None:
            failures.append(f"{run.name}: Python returned no params")
            continue
        compared += 1
        want = _recompute_expected(run.params, analysis.params, ref_view)
        diffs = []
        for k in ("saveName", "paramInfo"):
            if k in want:
                want.rmfield(k)
        got = got.copy(deep=False)
        got.rmfield("saveName")
        got.rmfield("paramInfo")
        compare(got, want, str(run.name), diffs)
        # (the scan params' and HRF params' paramInfo hold their dialogs' defaults: compared above)
        failures += diffs
    if not compared and not failures:
        pytest.skip("no run of the reference installed an analysis")
    assert not failures, "\n".join(failures)
