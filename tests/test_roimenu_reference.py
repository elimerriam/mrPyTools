"""Compare ROI > Convert and ROI > Show > Set Group with MATLAB: validation/roimenu_check.m (suite
'roimenu' of tests/_reference.py; the tests skip while validation/reference_roimenu.mat is
missing). A part MATLAB could not run is skipped with its error message.

A. convertROICorticalDepth with params: each case's ROIs, as MATLAB installed them, on the same
   view (the example session's Averages scan 1, the five bases of mrLastView.mat in its order),
   converted with ``matlab=True``: the same coordinates, undo state (prevROIcoords), current ROI,
   error or none, warnings and command-window lines. Without ``matlab`` the same where no fix
   applies, and each fix where one does (docs/differences.md, "ROI > Convert and Show > Set
   Group").
B. convertROICorticalDepth's dialogs: their rows and defaults, the ROI list, Cancel.
C. convertROI: the dialog's rows (the ROIs' spaces), the ROIs it installs, the current ROI, an
   ROI named 'a', no base loaded.
D. Set Group (setROIGroupMenuItem_Callback and its callbacks, MATLAB's own code driven by a
   stand-in dialog): the fields after each button or field, the callbacks' errors, the group and
   showROIs after OK or Cancel."""

import os

import numpy as np
import pytest

import _example_data
import _reference
from _reference import reference
from mrpytools.core.mlr import close_session, mlr, open_session
from mrpytools.core.mlrutil import fix_bad_chars
from mrpytools.core.paramsinfo import defaults_of, parse_params_info
from mrpytools.core.prefs import get_pref, set_pref
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.io import matfile
from mrpytools.io.matfile import MatStruct, as_list, is_empty
from mrpytools.mlab import cell_items
from mrpytools.roi import convert as C
from mrpytools.roi import groups as G

if "roimenu" not in _reference.SUITES:            # (until tests/_reference.py registers it)
    pytest.skip("MATLAB reference suite 'roimenu' is not in tests/_reference.py SUITES yet",
                allow_module_level=True)

pytestmark = pytest.mark.matlab_reference("roimenu")

PROJECT, RESTRICT = C.CONVERSION_TYPES


@pytest.fixture(scope="module")
def ref():
    return reference("roimenu")


def _part(ref, name):
    part = ref[name]
    if str(part.get("error") or ""):
        pytest.skip(f"MATLAB could not run part {name}: {part.error}")
    return part


def _cells(x):
    return [] if is_empty(x) else cell_items(x)


def _text(x):
    return "" if x is None or (not isinstance(x, str) and is_empty(x)) else str(x)


def _coords(x):
    """Coordinates as a float array (MATLAB's [] and 4 x 0 alike: 4 x 0)."""
    if x is None or isinstance(x, str) or is_empty(x):
        return np.zeros((4, 0))
    return np.asarray(x, dtype=float)


def _set(c):
    return {tuple(int(t) for t in col[:3]) for col in _coords(c).T}


@pytest.fixture(scope="module")
def last_view(session_dir):
    return matfile.loadmat(os.path.join(session_dir, "mrLastView.mat"),
                           variable_names=["view"])["view"]


@pytest.fixture
def view(session_dir, last_view, ref, headless_ui):
    """The script's view: Averages scan 1, the five bases of mrLastView.mat, the left flat
    current; MATLAB's corticalDepthBins preference."""
    saved = get_pref("corticalDepthBins")
    bins = ref.prefs.get("corticalDepthBins")
    if not is_empty(bins):
        set_pref("corticalDepthBins", float(np.ravel(bins)[0]))
    open_session(session_dir)
    v = new_view()
    view_set(v, "curGroup", view_get(v, "groupNum", "Averages"))
    view_set(v, "curScan", 1)
    for b in as_list(last_view.baseVolumes):
        view_set(v, "newBase", b)
    view_set(v, "curBase", 3)
    headless_ui.calls.clear()
    yield v
    set_pref("corticalDepthBins", saved)
    close_session()


def _set_rois(v, rois, current, cur_base):
    """roimenu_check.m setRois: the view's ROIs replaced, the current ROI and base set, no undo
    state."""
    n = int(view_get(v, "nROIs") or 0)
    if n:
        view_set(v, "deleteROI", list(range(1, n + 1)))
    for r in rois:
        view_set(v, "newROI", r.copy(deep=True) if isinstance(r, MatStruct) else r)
    view_set(v, "curBase", cur_base)
    if current:
        view_set(v, "currentROI", current)
    view_set(v, "prevROIcoords", "")


def _renamed(roi, name, created):
    r = roi.copy(deep=True)
    r.name = name
    r.createdOnBase = created
    return r


# ==============================================================================================
# A. convertROICorticalDepth with params
# ==============================================================================================
def _run_depth(v, case, ui, matlab):
    _set_rois(v, _cells(case.rois), int(case.current), int(case.curBase))
    ui.calls.clear()
    params = {k: case.params[k] for k in case.params.keys()}
    error = None
    try:
        C.convert_roi_cortical_depth(v, params, matlab=matlab)
    except Exception as e:  # noqa: BLE001  (MATLAB's error, compared)
        error = e
    n = int(view_get(v, "nROIs") or 0)
    return {"error": error, "after": [view_get(v, "roiCoords", i) for i in range(1, n + 1)],
            "prev": view_get(v, "prevROIcoords"), "current": view_get(v, "currentROI"),
            "warnings": list(ui.warnings), "messages": list(ui.messages)}


def _same_prev(port, matlab):
    if isinstance(matlab, str) or isinstance(port, str):
        return _text(port) == _text(matlab) and isinstance(port, str) == isinstance(matlab, str)
    return np.array_equal(_coords(port), _coords(matlab))


def _matches(case, got):
    """The differences between the port's run and MATLAB's case."""
    bad = []
    if (got["error"] is not None) != bool(_text(case.error)):
        bad.append(f"error: port {got['error']!r}, MATLAB {_text(case.error)!r}")
    after = _cells(case.after)
    if len(after) != len(got["after"]):
        bad.append(f"{len(got['after'])} ROIs, MATLAB {len(after)}")
    for i, (a, b) in enumerate(zip(got["after"], after), start=1):
        if not np.array_equal(_coords(a), _coords(b)):
            bad.append(f"ROI {i}: {_coords(a).shape[1]} voxels, MATLAB {_coords(b).shape[1]} "
                       f"({len(_set(a) ^ _set(b))} differ)")
    if not _same_prev(got["prev"], case.prevROIcoords):
        bad.append("prevROIcoords differ")
    if np.ravel(np.asarray(got["current"], float)).tolist() != \
            np.ravel(np.asarray(case.currentROI, float)).tolist():
        bad.append(f"current ROI {got['current']}, MATLAB {case.currentROI}")
    warnings = [_text(w) for w in _cells(case.warnings)]
    if got["warnings"] != warnings:
        bad.append(f"warnings {got['warnings']}, MATLAB {warnings}")
    text = _text(case.messages)
    if text:
        # (the lines MATLAB prints with disp; disppercent's 'Processing ROI' line depends on
        # the global gVerbose and adds a percentage)
        for m in got["messages"]:
            if ("based on base:" in m or "coverting all ROIs" in m) and m not in text:
                bad.append(f"message not in MATLAB's output: {m}")
    return bad


def _depth_cases(ref):
    part = _part(ref, "depth")
    return {_text(c.label): c for c in _cells(part.cases)}


def test_depth_conversions_are_matlabs(ref, view, headless_ui):
    """Every case with ``matlab=True``: MATLAB's result, errors included."""
    problems = {}
    for label, case in _depth_cases(ref).items():
        bad = _matches(case, _run_depth(view, case, headless_ui, True))
        if bad:
            problems[label] = bad
    assert not problems, problems


#: the cases no fix touches: the port gives MATLAB's ROIs (the undo state differs where Project
#: with excludeOtherVoxels left MATLAB's emptied ROI as the undo state)
UNFIXED = ("lv1_p1", "lv1_exclude0", "lv1_ref03", "lv1_third", "lv1_restrict", "lv1_restrict07",
           "lv1_rightCurrent", "noBase_right", "noBase_left", "notLoaded", "frame_project",
           "mostlyOff", "partlyOff_project", "partlyOff_exclude0", "surface_project", "two_rois")


def test_depth_conversions_without_matlab(ref, view, headless_ui):
    """The default: MATLAB's result where no fix applies (the undo state: the ROI before the
    conversion); the fixes elsewhere."""
    cases = _depth_cases(ref)
    for label in UNFIXED:
        case = cases[label]
        got = _run_depth(view, case, headless_ui, False)
        assert got["error"] is None and not _text(case.error), label
        for i, (a, b) in enumerate(zip(got["after"], _cells(case.after)), start=1):
            np.testing.assert_array_equal(_coords(a), _coords(b), err_msg=f"{label} ROI {i}")
        p = case.params
        if str(p.conversionType) == PROJECT and float(p.excludeOtherVoxels) and \
                not [w for w in got["warnings"] if "less than" in w]:
            current = int(np.ravel(np.asarray(got["current"], float))[0])
            before = _cells(case.rois)[current - 1].coords
            np.testing.assert_array_equal(_coords(got["prev"]), _coords(before), err_msg=label)
    lv1 = _coords(_cells(cases["lv1_p1"].after)[0])
    # an empty depth list: refused before anything changes (MATLAB empties the ROI, then fails)
    got = _run_depth(view, cases["lv1_empty"], headless_ui, False)
    assert got["error"] is None and "is empty" in got["warnings"][-1]
    np.testing.assert_array_equal(_coords(got["after"][0]),
                                  _coords(_cells(cases["lv1_empty"].rois)[0].coords))
    # a depth whose voxels are all off the volume (1000): nothing changes, with a warning; MATLAB
    # does not fail (only an empty depth list does: the projection is 0 x 1, not 0 x 0) -- it
    # empties the ROI with excludeOtherVoxels and keeps it without
    for label in ("lv1_offVolume", "lv1_offVolume_exclude0"):
        case = cases[label]
        before = _coords(_cells(case.rois)[0].coords)
        got = _run_depth(view, case, headless_ui, False)
        assert got["error"] is None and "nothing changed" in got["warnings"][-1], label
        np.testing.assert_array_equal(_coords(got["after"][0]), before, err_msg=label)
        assert not _text(case.error), (label, _text(case.error))
        after = _coords(_cells(case.after)[0])
        if label == "lv1_offVolume":
            assert after.shape[1] == 0, after.shape
        else:
            np.testing.assert_array_equal(after, before, err_msg=label)
    # created on the loaded volume: converted on the current base (the left flat), as lV1; an
    # ROI named 'a': read by number
    for label in ("volume", "oneCharacterName"):
        got = _run_depth(view, cases[label], headless_ui, False)
        assert got["error"] is None, label
        np.testing.assert_array_equal(_coords(got["after"][0]), lv1, err_msg=label)
    # lV1 in the volume's frame, restricted: no error (MATLAB: 3 rows into xformROIcoords)
    got = _run_depth(view, cases["frame_restrict"], headless_ui, False)
    before = _coords(_cells(cases["frame_restrict"].rois)[0].coords)
    assert got["error"] is None and _set(got["after"][0]) != _set(before)
    np.testing.assert_array_equal(_coords(got["prev"]), before)
    # restricted, the voxels the base never shows stay: the right hemisphere's ...
    case = cases["partlyOff_restrict"]
    got = _run_depth(view, case, headless_ui, False)
    lv1_voxels = _set(_cells(cases["lv1_p1"].rois)[0].coords)
    off = _set(_cells(case.rois)[0].coords) - lv1_voxels
    assert len(off) == 8000
    assert _set(got["after"][0]) == _set(_cells(case.after)[0]) | off
    # ... and on the surface the voxels no vertex's segment passes through (the surface samples
    # the cortex at its vertices, the flat lV1 was drawn on between them)
    case = cases["surface_restrict"]
    got = _run_depth(view, case, headless_ui, False)
    extra = _set(got["after"][0]) - _set(_cells(case.after)[0])
    assert extra and extra <= _set(_cells(case.rois)[0].coords)
    # a surface: the anatomy's dimensions (MATLAB finds no voxel beyond y = 176)
    for label in ("across_project", "across_restrict"):
        case = cases[label]
        got = _run_depth(view, case, headless_ui, False)
        fixed, matlab = _set(got["after"][0]), _set(_cells(case.after)[0])
        assert not any(p[1] > 176 for p in matlab), label
        assert any(p[1] > 176 for p in fixed), label
        if label == "across_project":
            assert matlab < fixed


# ==============================================================================================
# B. convertROICorticalDepth's dialogs
# ==============================================================================================
def _info_rows(info):
    """A paramsInfo as (name, value, text options) -- MATLAB's recorded rows likewise."""
    rows = []
    for e in info:
        e = list(e)
        rows.append((str(e[0]), e[1], [o for o in e[2:] if isinstance(o, str)]))
    return rows


def _matlab_rows(info):
    """MATLAB's recorded rows, their names as mrParamsDialog shows them (fixBadChars: convertROI
    passes 'lV1 space', the dialog shows lV1_space -- the port's dialog is given that name)."""
    out = []
    for r in _cells(info):
        value = r.value
        if isinstance(value, np.ndarray) and value.dtype == object:
            value = [str(x) for x in cell_items(value)]
        out.append((fix_bad_chars(_text(r.name)), value, [_text(o) for o in _cells(r.options)]))
    return out


def _same_rows(port, matlab):
    if [r[0] for r in port] != [r[0] for r in matlab]:
        return f"names {[r[0] for r in port]} vs {[r[0] for r in matlab]}"
    for (n, a, oa), (_, b, ob) in zip(port, matlab):
        if isinstance(a, str) or isinstance(b, str) or isinstance(a, list) or isinstance(b, list):
            if (list(a) if isinstance(a, (list, tuple)) else a) != b:
                return f"{n}: {a!r} vs {b!r}"
        elif not np.allclose(np.ravel(np.asarray(a, float)), np.ravel(np.asarray(b, float)),
                             rtol=0, atol=1e-12):
            return f"{n}: {a!r} vs {b!r}"
        if oa != ob:
            return f"{n}: options {oa} vs {ob}"
    return ""


def _answering(monkeypatch, answers, seen):
    """mlr.ui.params_dialog as roimenu_check.m's stand-in: the rows recorded, the defaults with
    the answer's fields, or None for 'cancel'."""
    def dialog(title, info, defaults=None, **kwargs):
        seen.append((title, _info_rows(info)))
        answer = answers.get(title)
        if isinstance(answer, str):
            return None
        values = defaults_of(parse_params_info(info))
        if isinstance(answer, MatStruct):
            values.update({k: answer[k] for k in answer.keys()})
        return values
    monkeypatch.setattr(mlr.ui, "params_dialog", dialog)


def test_depth_dialogs(ref, view, last_view, session_dir, monkeypatch):
    part = _part(ref, "depthDialogs")
    lv1 = as_list(last_view.ROIs)[0]
    # created on the left Rad45 flat, as roimenu_check.m's rBad: the flat's name, from its file
    # in the session's Anatomy (found by the part of the name that is not the subject's ID)
    flat = os.path.splitext(_example_data.find_name(os.path.join(session_dir, "Anatomy"),
                                                    "*_left_WM_Flat_77_44_114_Rad45.hdr"))[0]
    bad_name = _renamed(lv1, "lh.V1_x", flat)
    problems = {}
    for case in _cells(part.cases):
        label = _text(case.label)
        for matlab in (True, False):
            _set_rois(view, [lv1, bad_name], 1, 3)
            view_set(view, "corticalDepth", np.asarray(case.corticalDepth, float).ravel(), 3)
            seen = []
            answers = {C.DEPTH_TITLE: _text(case.depthAnswer) if isinstance(case.depthAnswer, str)
                       else case.depthAnswer,
                       C.DEPTH_ROIS_TITLE: _text(case.roiAnswer) if isinstance(case.roiAnswer, str)
                       else case.roiAnswer}
            _answering(monkeypatch, answers, seen)
            C.convert_roi_cortical_depth(view, matlab=matlab)
            titles = [t for t, _ in seen]
            want = [_text(t) for t in _cells(case.titles)]
            if matlab or label != "cancel_params":
                if titles != want:
                    problems[label, matlab] = f"titles {titles} vs {want}"
                for (t, rows), info in zip(seen, _cells(case.infos)):
                    diff = _same_rows(rows, _matlab_rows(info))
                    if diff:
                        problems[label, matlab, t] = diff
            else:                      # (Cancel ends the command: no ROI list)
                assert titles == [C.DEPTH_TITLE], titles
            for i, want_coords in enumerate(_cells(case.after), start=1):
                if not np.array_equal(_coords(view_get(view, "roiCoords", i)),
                                      _coords(want_coords)):
                    problems[label, matlab, f"ROI {i}"] = "coordinates differ"
    assert not problems, problems


# ==============================================================================================
# C. convertROI
# ==============================================================================================
FIELDS = ("name", "coords", "xform", "voxelSize", "sformCode", "vol2mag", "vol2tal")


def _same_value(a, b):
    if isinstance(a, str) or isinstance(b, str):
        return _text(a) == _text(b)
    if (a is None or is_empty(a)) or (b is None or is_empty(b)):
        return (a is None or is_empty(a)) and (b is None or is_empty(b))
    return np.array_equal(np.ravel(np.asarray(a, float)), np.ravel(np.asarray(b, float)))


def test_convert_coordinates(ref, view, headless_ui, monkeypatch):
    part = _part(ref, "coordinates")
    problems = {}
    for case in _cells(part.cases):
        label = _text(case.label)
        _set_rois(view, _cells(case.rois), 1, 3)
        seen = []
        _answering(monkeypatch, {C.COORDINATES_TITLE: case.answer}, seen)
        names = [_text(n) for n in _cells(case.names)]
        monkeypatch.setattr(mlr.ui, "ask_params",
                            lambda t, i, d: ({"roiName": names.pop(0), "replace": 0}
                                             if names else None))
        error = None
        try:
            C.convert_roi(view, matlab=True)
        except Exception as e:  # noqa: BLE001
            error = e
        if (error is not None) != bool(_text(case.error)):
            problems[label] = f"error: port {error!r}, MATLAB {_text(case.error)!r}"
            continue
        diff = _same_rows(seen[0][1], _matlab_rows(_cells(case.infos)[0])) if seen else "no dialog"
        if diff:
            problems[label, "rows"] = diff
        after = _cells(case.after)
        if int(view_get(view, "nROIs")) != len(after):
            problems[label, "n"] = f"{view_get(view, 'roiNames')} vs {[_text(r.name) for r in after]}"
            continue
        for i, want in enumerate(after, start=1):
            got = view_get(view, "roi", i)
            for f in FIELDS:
                g, w = got.get(f), want.get(f)
                if f == "coords":
                    g, w = _coords(g), _coords(w)
                if not _same_value(g, w):
                    problems[label, i, f] = (g, w)
        if not _same_value(view_get(view, "currentROI"), case.currentROI):
            problems[label, "current"] = (view_get(view, "currentROI"), case.currentROI)
    assert not problems, problems
    # no base loaded: MATLAB's 'baseName' is undefined; the port converts to the current scan
    no_base = part.noBase
    assert "baseName" in _text(no_base.error)


def test_convert_coordinates_without_a_base(ref, session_dir, last_view, headless_ui,
                                            monkeypatch):
    part = _part(ref, "coordinates")
    assert _text(part.noBase.error)
    open_session(session_dir)
    try:
        v = new_view()
        view_set(v, "curGroup", view_get(v, "groupNum", "Averages"))
        view_set(v, "newROI", as_list(last_view.ROIs)[0])
        p = {"conversionType": "Convert coordinates", "destinationSpace": "current scan"}
        with pytest.raises(NameError, match="baseName"):
            C.convert_roi(v, p, roi_list=[1], matlab=True)
        monkeypatch.setattr(mlr.ui, "ask_params", lambda t, i, d: {"roiName": "lV1_c",
                                                                    "replace": 0})
        C.convert_roi(v, p, roi_list=[1])
        assert view_get(v, "roiNames") == ["lV1", "lV1_c"]
    finally:
        close_session()


# ==============================================================================================
# D. Set Group
# ==============================================================================================
def _group_view(session_dir, names, show):
    v = new_view()
    for name in names:
        view_set(v, "newROI", MatStruct(name=name, coords=np.array([[1.0], [1.0], [1.0], [1.0]]),
                                         xform=np.eye(4), voxelSize=np.array([[1.0, 1.0, 1.0]]),
                                         color="red"))
    view_set(v, "roiGroup", ["lV2"])
    view_set(v, "showROIs", show)
    return v


def _emulate(monkeypatch, actions, cancel, record):
    """roimenu_check.m's Set Group dialog in Python: the rows' callbacks called as MATLAB's
    buttonHandler calls them, mlr.ui.params_set setting the dialog's fields."""
    state = {}

    def params_set(values):
        for k, x in dict(values).items():
            if k in state:
                state[k] = x

    def dialog(title, info, defaults=None, **kwargs):
        params = {p.name: p for p in parse_params_info(info)}
        state.clear()
        state.update(defaults_of(list(params.values())))
        record["names"] = list(params)
        record["start"] = dict(state)
        record["after"], record["errors"] = [], []
        for name, value in actions:
            p = params[name]
            error = ""
            try:
                if p.kind != "pushbutton":
                    state[name] = value
                p.callback(p.callback_arg, dict(state))
            except Exception as e:  # noqa: BLE001  (MATLAB: the callback's error, printed)
                error = str(e)
            record["after"].append(dict(state))
            record["errors"].append(error)
        return None if cancel else dict(state)
    monkeypatch.setattr(mlr.ui, "params_dialog", dialog)
    monkeypatch.setattr(mlr.ui, "params_set", params_set)


def test_set_group(ref, session_dir, headless_ui, monkeypatch):
    part = _part(ref, "setGroup")
    problems = {}
    open_session(session_dir)
    try:
        for case in _cells(part.cases):
            label = _text(case.label)
            names = [_text(n) for n in _cells(case.rois)]
            actions = [(_text(cell_items(a)[0]), _text(cell_items(a)[1]))
                       for a in _cells(case.actions)]
            for matlab in (True, False):
                v = _group_view(session_dir, names, _text(case.showBefore))
                record = {}
                _emulate(monkeypatch, actions, bool(float(case.cancel)), record)
                G.set_roi_group(v, matlab=matlab)
                group = case.group
                if is_empty(group):
                    if record:
                        problems[label, matlab] = "a dialog without ROIs"
                else:
                    want_names = [_text(n) for n in _cells(group.names)]
                    if record["names"] != want_names:
                        problems[label, matlab, "names"] = (record["names"], want_names)
                    boxes = [fix_bad_chars(n) for n in names]
                    states = [group.start] + _cells(group.after)
                    for k, (got, want) in enumerate(zip([record["start"]] + record["after"],
                                                        states)):
                        g = [float(got[b]) for b in boxes]
                        w = [float(np.ravel(want[b])[0]) for b in boxes]
                        if g != w and (matlab or label != "bad_name"):
                            problems[label, matlab, k] = (g, w)
                    errors = [bool(_text(e)) for e in _cells(group.errors)]
                    if matlab and [bool(e) for e in record["errors"]] != errors:
                        problems[label, "errors"] = (record["errors"], errors)
                want_group = [_text(n) for n in _cells(case.roiGroup)]
                got_group = list(view_get(v, "roiGroupNames") or [])
                if got_group != want_group and (matlab or label != "bad_name"):
                    problems[label, matlab, "group"] = (got_group, want_group)
                if view_get(v, "showROIs") != _text(case.showROIs):
                    problems[label, matlab, "show"] = (view_get(v, "showROIs"),
                                                       _text(case.showROIs))
                if label == "bad_name" and not matlab:
                    # the port sets lh.V1_exvivo's checkbox: 'all' ticks all four
                    assert record["after"][0]["lh_period_V1_exvivo"] == 1
                    assert not any(record["errors"])
    finally:
        close_session()
    assert not problems, problems
