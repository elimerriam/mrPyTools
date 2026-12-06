"""loadROITSeries against MATLAB's own (validation/loadroitseries_check.m, the suite
'loadroitseries' of tests/_reference.py): each of the script's cases run again with the port --
on a copy of the session the script made (validation/out/loadroitseries/session/), in a view
holding the same ROIs (the script's structs, installed with viewSet newROI), with the same
current group and scan -- and compared:

* where the port behaves as MATLAB, the printout line by line (MATLAB's disppercent progress
  reduced to its final 'took' line, the times replaced; the session folder's path made the
  port's; mlrPath's and mrGlobals' first-time lines left out) and every field of every struct
  returned;
* where the port fixes one of MATLAB's data errors, the same with ``matlab=True`` -- and what
  the default gives instead;
* where MATLAB fails (the crashes the port fixes), MATLAB's error and what it printed before,
  next to what the port does;
* the view afterwards: the port's ROIs never change; MATLAB's -- getROICoordinates installs each
  ROI struct (viewSet newROI) and writes MLR.views from loadROITSeries' stale copy -- as the
  code reading predicts (docs/differences.md, "loadROITSeries").

Needs validation/reference_loadroitseries.mat and validation/out/loadroitseries/ (skipped
without them)."""

import os
import re
import shutil

import numpy as np
import pytest

from _reference import reference, validation_dir
from mrpytools.core.mlr import mlr, open_session
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.io.matfile import MatStruct, MatStructArray, as_list, is_empty
from mrpytools.io.roitseries import load_roi_tseries
from mrpytools.io.tseries import load_tseries
from mrpytools.mlab import as_cell_items

pytestmark = pytest.mark.matlab_reference("loadroitseries")

VIEW_ROIS = ["lV1", "rV1", "edge", "far", "empty"]
TOOK = re.compile(r"took (?:\d+ hours )?(?:\d+ min )?\d+ secs \d+ ms")

#: the cases in which the port behaves as MATLAB: the same printout, the same structs
SAME = ["name", "nameKeepNAN", "nameVox", "nameVoxKeepNAN", "nameNone", "number", "numbers",
        "numberOut", "numberZero", "file", "fileExt", "fileFullPath", "fileTwoVars", "cwdWins",
        "pathOfLoadedExt", "struct", "structSameName", "invalidStruct", "notRoiFile",
        "emptyRoi", "farRoi", "edgeRoi", "scans", "groupByName", "groupByNumber",
        "scanDefault", "straight", "straightLV1", "defaultScan2", "matchInside",
        "matchInsideDrop", "matchVox", "matchGroup", "matchGroupName", "matchStraight",
        "matchBadScan", "argsMiscap", "argsUnknown", "argsTwice", "argsTwiceEmptyFirst",
        "argsNotName", "argsBareLast", "argsBareBeforeEq", "argsQuoted", "invalidView",
        "emptyView", "dialogPick", "matchGroupUnused"]
#: MATLAB's data errors: the port with matlab=True behaves as MATLAB
SWITCHED = ["twoStructs", "nameThenStruct", "fileThenStruct", "numberThenStruct",
            "trapKeepNANfalse", "trapKeepNANeqFalse", "trapStraight0", "trapMatchScanText",
            "backVox", "backNone", "backMatch", "fileDotted", "oneChar", "oneCharCurROI"]
#: MATLAB fails; the port does not (each checked in its own test below)
CRASHES = ["numberFrac", "numberVector", "pathOfLoaded", "structArray", "structNoName",
           "mixedFile", "entriesNothing", "scanDefaultOtherGroup", "scanBeyond", "scanZero",
           "groupUnknown", "groupOut", "matchOutside", "matchOutsideVox", "matchGroupUnknown",
           "matchGroupOut", "trapLoadTypeCaps", "backVoxFrames", "dialogCancel"]
OTHERS = ["missing", "matchOutsideNone", "argsUnknownLocal", "noArgs", "argsUnknownGroup",
          "matchShiftedBox"]


@pytest.fixture(scope="module")
def ref():
    return reference("loadroitseries")


@pytest.fixture(scope="module")
def cases(ref):
    return {str(c.label): c for c in as_list(ref.cases)}


@pytest.fixture(scope="module")
def session(ref, tmp_path_factory):
    src = os.path.join(validation_dir(), "out", "loadroitseries", "session")
    if not os.path.isfile(os.path.join(src, "mrSession.mat")):
        pytest.skip("validation/out/loadroitseries not found (written by loadroitseries_check.m)")
    root = str(tmp_path_factory.mktemp("loadroitseries") / "session")
    shutil.copytree(src, root)
    return root


@pytest.fixture
def view(ref, session, monkeypatch):
    monkeypatch.chdir(session)
    open_session(session)
    v = new_view()
    for roi in as_list(ref.viewROIs):
        view_set(v, "newROI", roi)
    yield v
    mlr.reset()


def _home(ref) -> str:
    return str(ref.homeDir)


def _local(x, ref, session):
    """A MATLAB value with MATLAB's session folder made the copy's (texts, cells of texts)."""
    if isinstance(x, str):
        return x.replace(_home(ref), session)
    if isinstance(x, np.ndarray) and x.dtype == object:
        out = np.empty(x.shape, dtype=object)
        for i, e in enumerate(x.ravel(order="F")):
            out.ravel(order="F")[i] = _local(e, ref, session)
        return out
    return x


def _args(cell, v, ref, session, result=None):
    out = []
    for a in as_cell_items(cell):
        if isinstance(a, str) and a == "$view":
            out.append(v)
        elif isinstance(a, str) and a == "$result":
            out.append(result)
        else:
            out.append(_local(a, ref, session))
    return out


def _ints(x) -> list:
    return [int(round(float(e))) for e in np.ravel(np.asarray(x, dtype=float))]


def _run(c, v, ref, session, headless_ui, monkeypatch, **keywords):
    """The case with the port: (what it returned as a list of structs, the exception, the
    lines it printed, the dialog calls, the pre call's result)."""
    start = _ints(c.start)                        # [group scan] or [group scan currentROI]
    view_set(v, "curGroup", start[0])
    view_set(v, "curScan", start[1])
    if len(start) > 2:
        view_set(v, "curROI", start[2])
    pre = None
    if as_cell_items(c.pre):
        pre = load_roi_tseries(*_args(c.pre, v, ref, session))
    dialog = None if is_empty(c.dialog) else [str(p) for p in as_cell_items(_local(c.dialog, ref,
                                                                                    session))]
    calls = []
    monkeypatch.setattr(mlr.ui, "get_file",
                        lambda *a, **k: calls.append((a, k)) or (None if dialog is None
                                                                 else list(dialog)))
    n0 = len(headless_ui.messages)
    out, err = None, None
    try:
        out = load_roi_tseries(*_args(c.args, v, ref, session, pre), **keywords)
    except Exception as e:  # noqa: BLE001  (compared with MATLAB's error)
        err = e
    rois = out if isinstance(out, list) else ([] if out is None else [out])
    return rois, err, _port_lines(headless_ui.messages[n0:]), calls, pre


#: mgl's disppercent moves the cursor with ``tput sc`` (ESC 7), ``tput rc`` (ESC 8) and ``tput
#: cub n`` (ESC [ n D): evalc captures those sequences (his run of 2026-12-05)
_ESC = re.compile(r"\x1b7|\x1b8|\x1b\[(\d*)D")


def _terminal(text) -> str:
    """``text`` as a terminal shows it: ESC 7 saves the cursor column, ESC 8 restores it, ESC [n D
    moves n columns left, a backspace deletes the character before it (MATLAB's command window;
    mrTools' own disppercent.m), and what is written after a move overwrites what was there."""
    out_lines, line, col, saved = [], [], 0, None
    pos = 0
    while pos < len(text):
        m = _ESC.match(text, pos)
        if m:
            seq = m.group(0)
            if seq == "\x1b7":
                saved = col
            elif seq == "\x1b8":
                col = saved if saved is not None else col
            else:
                col = max(0, col - int(m.group(1) or 1))
            pos = m.end()
            continue
        ch = text[pos]
        pos += 1
        if ch == "\n":
            out_lines.append("".join(line))
            line, col, saved = [], 0, None
        elif ch == "\b":
            if col > 0:
                del line[col - 1]
                col -= 1
        elif col < len(line):
            line[col] = ch
            col += 1
        else:
            line.append(ch)
            col += 1
    out_lines.append("".join(line))
    return "\n".join(out_lines)


def _matlab_lines(c, ref, session) -> list:
    """MATLAB's printout as lines: disppercent reduced to its last line, '<message>: took <t>', as
    a terminal shows it -- mgl's disppercent (first on his path) prints '<message>: ' and then
    overwrites its percentage in place (``tput sc`` / ``rc``); mrTools' own disppercent.m prints
    '<message> 00.00% (...)' and backspaces over it, which is read as the same line (the port
    prints mgl's) --, the session folder made the copy's."""
    text = str(c.printed).replace(_home(ref), session)
    text = re.sub(r" 00\.00[^\n]*?\x08+took ", ": took ", text)
    lines = TOOK.sub("took <t>", _terminal(text)).split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return [ln for ln in lines if not ln.startswith(("(mlrPath) ", "(mrGlobals) "))]


def _port_lines(said) -> list:
    return [TOOK.sub("took <t>", m) for m in said]


def _differences(p, m, where="") -> list:
    """Where the port's value ``p`` differs from MATLAB's ``m`` (structs field by field)."""
    if isinstance(m, MatStruct):
        if not isinstance(p, MatStruct):
            return [f"{where}: {type(p).__name__}, MATLAB a struct"]
        if p.fieldnames != m.fieldnames:
            return [f"{where}: fields {p.fieldnames}, MATLAB {m.fieldnames}"]
        out = []
        for f in m.fieldnames:
            out += _differences(p[f], m[f], f"{where}.{f}")
        return out
    if isinstance(m, MatStructArray):
        if not isinstance(p, MatStructArray) or len(p) != len(m):
            return [f"{where}: not MATLAB's struct array"]
        out = []
        for k, (a, b) in enumerate(zip(p, m)):
            out += _differences(a, b, f"{where}({k + 1})")
        return out
    if isinstance(m, str) or isinstance(p, str):
        return [] if p == m else [f"{where}: {p!r}, MATLAB {m!r}"]
    if m is None or p is None:
        return [] if (m is None and p is None) else [f"{where}: {p!r}, MATLAB {m!r}"]
    a, b = np.asarray(p, dtype=float), np.asarray(m, dtype=float)
    if a.size == 1 and b.size == 1:
        a, b = a.reshape(()), b.reshape(())
    if a.shape != b.shape:
        return [f"{where}: shape {a.shape}, MATLAB {b.shape}"]
    tol = 1e-12 if where.endswith("scan2roi") else 0.0
    if not np.allclose(a, b, rtol=0.0, atol=tol, equal_nan=True):
        return [f"{where}: values differ (at most {np.nanmax(np.abs(a - b))})"]
    return []


def _same_rois(port, c):
    matlab = as_list(c.out)
    assert len(port) == len(matlab), (f"{c.label}: {len(port)} structs, MATLAB "
                                      f"{len(matlab)}: {[r.get('name') for r in matlab]}")
    bad = []
    for k, (p, m) in enumerate(zip(port, matlab)):
        bad += _differences(p, m, f"{c.label}[{k + 1}]")
    assert not bad, "\n".join(bad)


def _matlab_ok(c):
    assert str(c.error) == "", f"MATLAB's case {c.label} failed: {c.error}\n{c.stackText}"


def _view_untouched(v):
    assert view_get(v, "roiNames") == VIEW_ROIS


# ----------------------------------------------------------------------------------------------
def test_the_script_ran_every_case(ref, cases):
    assert sorted(cases) == sorted(SAME + SWITCHED + CRASHES + OTHERS)
    assert str(ref.loadROITSeriesFile).endswith("loadROITSeries.m")
    assert str(ref.dialogFile).endswith("mlrGetPathStrDialog.m") and \
        "loadroitseries_check" not in str(ref.loadROITSeriesFile)
    assert str(ref.prefs.defaultPrecision) == "double"
    # the stand-ins, not mrTools' mrErrorDlg (which stops in keyboard) and dialog: at the start,
    # and in every case after its newView (whose mlrPath can put mrTools above them)
    for f in (ref.dialogFile, ref.mrErrorDlgFile):
        assert "standins" in str(f), str(f)
    for label, c in cases.items():
        assert "standins" in str(c.mrErrorDlgFile) and "standins" in str(c.dialogFile), \
            (label, str(c.mrErrorDlgFile), str(c.dialogFile))


def test_disppercent_as_the_tests_read_it(ref):
    """The probes: disppercent's printout reduces to '<message>: took <t>' (mgl's, on his path:
    its percentage overwritten in place; mrTools' own, deleted by backspaces, reads the same);
    with updates the same."""
    for probe, msg in ((ref.disppercentProbe, "(probe) Message"),
                       (ref.disppercentProbe2, "(probe) Two")):
        lines = _matlab_lines(MatStruct(printed=probe), ref, "")
        assert lines == [f"{msg}: took <t>"], repr(str(probe))
    # both disppercents' forms, as captured
    mgl = "(probe) Message: \x1b7\x1b800% (00:00:00)\x1b850% (00:00:00)\x1b8took 0 secs 138 ms\n"
    own = "(probe) Message 00.00% (00 hrs 00 min 00 sec)" + "\b" * 29 + "took 0 secs 138 ms\n"
    for text in (mgl, own):
        assert _matlab_lines(MatStruct(printed=text), ref, "") == ["(probe) Message: took <t>"]


@pytest.mark.parametrize("label", SAME)
def test_the_same_as_matlab(cases, ref, session, view, headless_ui, monkeypatch, label):
    c = cases[label]
    _matlab_ok(c)
    rois, err, lines, calls, _ = _run(c, view, ref, session, headless_ui, monkeypatch)
    assert err is None, err
    assert lines == _matlab_lines(c, ref, session)
    _same_rois(rois, c)
    _view_untouched(view)
    if label != "invalidView" and not is_empty(c.curGroup):
        assert int(view_get(view, "curGroup")) == _ints(c.curGroup)[0]
    if label == "dialogPick":
        start, title, filterspec, multiselect = as_cell_items(as_cell_items(c.dialogCalls)[0])
        assert calls[0][0] == (str(title),) and str(filterspec) == calls[0][1]["filterspec"]
        assert calls[0][1]["start_path"] == _local(str(start), ref, session)
        assert str(multiselect) == "on" and calls[0][1]["multi_select"] is True


@pytest.mark.parametrize("label", SWITCHED)
def test_matlab_true_reproduces_matlab(cases, ref, session, view, headless_ui, monkeypatch,
                                       label):
    c = cases[label]
    _matlab_ok(c)
    rois, err, lines, _, pre = _run(c, view, ref, session, headless_ui, monkeypatch, matlab=True)
    assert err is None, err
    assert lines == _matlab_lines(c, ref, session)
    _same_rois(rois, c)
    if pre is not None:
        assert not _differences(pre, c.preOut, "pre")
    _view_untouched(view)


def test_what_the_default_gives_instead(cases, ref, session, view, headless_ui, monkeypatch):
    """The fixed defaults of the SWITCHED cases, against MATLAB's results."""
    def run(label):
        return _run(cases[label], view, ref, session, headless_ui, monkeypatch)[0]

    names = lambda rois: [str(r.name) for r in rois]                   # noqa: E731
    assert names(as_list(cases["twoStructs"].out)) == ["s1", "s1", "s2"]
    assert names(run("twoStructs")) == ["s1", "s2"]
    assert names(as_list(cases["nameThenStruct"].out)) == ["lV1", "lV1", "s2"]
    assert names(run("nameThenStruct")) == ["lV1", "s2"]
    assert names(as_list(cases["fileThenStruct"].out)) == ["alpha", "beta", "alpha", "beta", "s1"]
    assert names(run("fileThenStruct")) == ["alpha", "beta", "s1"]
    assert names(as_list(cases["numberThenStruct"].out)) == ["s1", "rV1", "rV1", "s2"]
    assert names(run("numberThenStruct")) == ["s1", "rV1", "s2"]
    for label in ("trapKeepNANfalse", "trapKeepNANeqFalse"):       # MATLAB keeps the NaN voxel
        assert float(cases[label].out.n) == 18.0 and run(label)[0].n == 17.0
    straight, default = cases["straightLV1"].out, cases["defaultScan2"].out
    assert not _differences(cases["trapStraight0"].out.scanCoords, straight.scanCoords)
    assert not _differences(run("trapStraight0")[0].scanCoords, default.scanCoords)
    assert float(cases["trapMatchScanText"].out.n) == 0.0          # (scan 49)
    assert not _differences(run("trapMatchScanText")[0].scanCoords,  # (the text read: scan 1)
                            cases["matchInsideDrop"].out.scanCoords)
    old = cases["backVox"].preOut
    back = cases["backVox"].out
    assert np.shape(back.tSeries) == (27, 12) and float(back.n) == 18
    np.testing.assert_array_equal(np.asarray(cases["backVox"].out.tSeries)[18:],
                                  np.asarray(old.tSeries)[18:])
    assert run("backVox")[0].tSeries.shape == (18, 12)
    assert np.shape(cases["backNone"].out.tSeries) == (27, 12)     # (scan 1's, with scan 3's n)
    assert "tSeries" not in run("backNone")[0]
    assert "scan2roi" in cases["backMatch"].out and "scan2roi" not in run("backMatch")[0]
    # 'onlyfile.5': MATLAB's stripext finds ROIs/onlyfile.mat; the port looks for onlyfile.5.mat
    assert str(cases["fileDotted"].out.name) == "onlyfile"
    rois, _, lines, _, _ = _run(cases["fileDotted"], view, ref, session, headless_ui,
                                monkeypatch)
    assert rois == [] and lines[0] == ("(loadROITSeries) Could not find roi "
                                       f"{os.path.join(session, 'ROIs', 'onlyfile.5')}")
    # an ROI named 'a': MATLAB reads the current ROI's voxels (none in a view without one); the
    # default its own
    assert float(cases["oneChar"].out.n) == 0.0 and cases["oneChar"].out.scanCoords is None
    cur = cases["oneCharCurROI"].out
    assert str(cur.name) == "a" and float(cur.n) == 27.0                   # (rV1's voxels)
    assert not _differences(load_roi_tseries(view, "rV1", 1, 1, load_type="none").scanCoords,
                            cur.scanCoords)
    for label in ("oneChar", "oneCharCurROI"):
        own = run(label)[0]
        assert own.n == 1.0
        np.testing.assert_array_equal(own.scanCoords, np.asarray(ref.structs.a.coords)[:3])


# ----------------------------------------------------------------------------------------------
# MATLAB's crashes
# ----------------------------------------------------------------------------------------------
def _crashed(c, *words):
    assert str(c.error) != "", f"MATLAB's case {c.label} did not fail (code reading predicted it)"
    for w in words:
        assert w in str(c.error), f"{c.label}: MATLAB's error {c.error!r}"


def test_crashes_on_roi_entries(cases, ref, session, view, headless_ui, monkeypatch):
    def run(label, **k):
        return _run(cases[label], view, ref, session, headless_ui, monkeypatch, **k)

    c = cases["numberFrac"]                    # viewGet(view,'roi',1.5): an index error
    _crashed(c)
    rois, err, lines, _, _ = run("numberFrac")
    assert _matlab_lines(c, ref, session) == [] and rois == [] and err is None
    assert lines == ["(loadROITSeries) No ROI number 1.500000e+00 (number of ROIs = 5)"]
    c = cases["numberVector"]                  # ([1 2] < 1) || ...: not a logical scalar
    _crashed(c, "logical")
    rois, err, _, _, _ = run("numberVector")
    assert [r.name for r in rois] == ["lV1", "rV1"]
    _same_rois(rois[:1], cases["name"])
    c = cases["pathOfLoaded"]                  # viewGet roiNum of the whole path: [], then ||
    _crashed(c, "logical")
    rois, _, lines, _, _ = run("pathOfLoaded")
    _same_rois(rois, cases["pathOfLoadedExt"])  # (ROIs/lV1.mat exists: that file, not the
    assert lines == _matlab_lines(cases["pathOfLoadedExt"], ref, session)   # loaded lV1)
    c = cases["structArray"]                   # roiname{1}.name of 5 structs: fixBadChars(5 args)
    _crashed(c, "Too many input arguments")
    rois, _, _, _, _ = run("structArray")
    assert [r.name for r in rois] == VIEW_ROIS
    c = cases["structNoName"]                  # roiname{roinum}.name
    _crashed(c, "name")
    rois, _, lines, _, _ = run("structNoName")
    assert rois[0].n == 0 and lines == ["(getROICoordinates) Invalid ROI passed in"]
    c = cases["mixedFile"]                     # rois{end}.scanNum = ... on the number 5
    _crashed(c)
    rois, _, lines, _, _ = run("mixedFile")
    m = _matlab_lines(c, ref, session)
    assert [r.name for r in rois] == ["good"] and lines[:len(m)] == m
    assert lines[len(m):] == [f"(loadROITSeries) Variable junk of "
                              f"{os.path.join(session, 'ROIs', 'mixed.mat')} is no ROI struct: "
                              "ignored"]
    c = cases["entriesNothing"]                # the entry []: ([] < 1) || ... (line 122)
    _crashed(c)
    rois, _, lines, _, _ = run("entriesNothing")
    m = _matlab_lines(c, ref, session)
    assert rois[0].name == "lV1" and lines[:len(m)] == m
    assert lines[len(m):] == [f"(loadROITSeries) Entry {k} of the ROI list is no ROI name, "
                              "number or struct: ignored" for k in (2, 3)]
    _view_untouched(view)


@pytest.mark.parametrize("label, match", [
    ("scanBeyond", r"Scan 9 is not a scan of group Raw"),
    ("scanZero", r"Scan 0 is not a scan of group Raw"),
    ("scanDefaultOtherGroup", r"Scan 3 is not a scan of group MotionComp")])
def test_scans_that_do_not_exist(cases, ref, session, view, headless_ui, monkeypatch, label,
                                 match):
    """MATLAB: getROICoordinates finds no transform, then viewGet concatInfo of the scan that
    does not exist fails in fileparts([]) (when the probe says fileparts([]) fails); the port
    refuses before anything is read or changed."""
    c = cases[label]
    assert "(getRoiCoordinates) No xform available" in _matlab_lines(c, ref, session)
    assert (str(c.error) != "") == str(ref.filepartsEmpty).startswith("error"), \
        (c.error, ref.filepartsEmpty)
    rois, err, lines, _, _ = _run(c, view, ref, session, headless_ui, monkeypatch)
    assert isinstance(err, ValueError) and re.search(match, str(err)) and lines == []
    assert int(view_get(view, "curGroup")) == 1


@pytest.mark.parametrize("label, words", [
    ("groupUnknown", ("out of range",)), ("groupOut", ("Index exceeds",))])
def test_groups_that_do_not_exist(cases, ref, session, view, headless_ui, monkeypatch, label,
                                  words):
    """An unknown name: MATLAB's viewGet groupName finds no group (its viewGet groupNum says so)
    and takes the current group's name, then viewSet currentGroup says it again, warns and fails
    (mrErrorDlg); a number past the groups: viewGet groupName's index error. The port refuses
    before anything changes, after viewGet's line for a name."""
    c = cases[label]
    _crashed(c, *words)
    rois, err, lines, _, _ = _run(c, view, ref, session, headless_ui, monkeypatch)
    assert isinstance(err, ValueError) and "No group" in str(err)
    m = _matlab_lines(c, ref, session)
    if label == "groupUnknown":
        said = "(viewGet) Could not find group: NoGroup"
        assert m == [said, said, "Warning: (viewSet:curGroup) No group NoGroup found"]
        assert lines == [said]
    else:
        assert m == [] and lines == []
    assert int(view_get(view, "curGroup")) == 1


@pytest.mark.parametrize("label", ["matchOutside", "matchOutsideVox"])
def test_matched_voxels_outside_the_target_scan(cases, ref, session, view, headless_ui,
                                                monkeypatch, label):
    """MATLAB's loadTSeries fails on the voxels at x = 0 of scan 2 (the user's decision of
    2026-12-05: NaN time series, said)."""
    c = cases[label]
    _crashed(c)
    m = _matlab_lines(c, ref, session)
    rois, err, lines, _, _ = _run(c, view, ref, session, headless_ui, monkeypatch)
    assert err is None and lines[0] == m[0] == ("(getROICoordinatesMatching) Matching Raw:2 ROI "
                                                "coordinates to Raw:1")
    assert lines[1].startswith("(loadROITSeries) 9/27 voxels of ROI rV1 matched from Raw:1 are "
                               "outside Raw:2 (8x7x5 voxels)")
    none = cases["matchOutsideNone"].out                       # MATLAB's coordinates
    if label == "matchOutside":                                # (keepNAN: all 27, 9 rows NaN)
        assert not _differences(rois[0].scanCoords, none.scanCoords)
        assert np.isnan(rois[0].tSeries).all(axis=1).sum() == 9
    else:
        assert rois[0].n == 18


def test_matched_voxels_outside_with_load_type_none(cases, ref, session, view, headless_ui,
                                                    monkeypatch):
    c = cases["matchOutsideNone"]
    _matlab_ok(c)
    rois, err, lines, _, _ = _run(c, view, ref, session, headless_ui, monkeypatch)
    m = _matlab_lines(c, ref, session)
    assert lines[1].endswith(": they stay in scanCoords (loadType=none)")
    assert lines[:1] + lines[2:] == m
    _same_rois(rois, c)
    assert np.shape(c.out.scanCoords) == (4, 27) and np.min(c.out.scanCoords[0]) == 0


def test_a_match_group_that_does_not_exist(cases, ref, session, view, headless_ui, monkeypatch):
    """matchGroupNum 'Nope': MATLAB's getScanAndGroup says it finds no such group and returns
    g = [] -- viewGet scan2roi then works on the current group, but viewGet scanVoxelSize indexes
    MLR.groups([]) and fails (getROICoordinates.m:84, viewGet.m's scanvoxelsize case);
    matchGroupNum 5: viewGet nscans' index error. The port refuses both before anything (after
    getArgs' lines, where MATLAB prints them, viewGet's first line for the name)."""
    c = cases["matchGroupUnknown"]
    _crashed(c)
    m = _matlab_lines(c, ref, session)
    found, unknown = ("(viewGet) Could not find group: Nope",
                      "(viewGet:getScanAndGroup) Unknown group: Nope")
    assert found in m and unknown in m and set(m) == {found, unknown}, m
    assert str(c.stackText).split("\n")[0].startswith("viewGet:"), str(c.stackText)
    assert "getROICoordinates:" in str(c.stackText)
    rois, err, lines, _, _ = _run(c, view, ref, session, headless_ui, monkeypatch)
    assert isinstance(err, ValueError) and r"No group Nope (matchGroupNum)" in str(err)
    assert lines == [found]
    c = cases["matchGroupOut"]
    _crashed(c, "Index exceeds")
    rois, err, lines, _, _ = _run(c, view, ref, session, headless_ui, monkeypatch)
    assert isinstance(err, ValueError) and "No group 5 (matchGroupNum)" in str(err)
    assert lines == [] and int(view_get(view, "curGroup")) == 1


def test_a_match_group_without_match_scan(cases):
    """matchGroupNum without matchScanNum: MATLAB never looks at it -- 'Nope' changes nothing
    (the SAME test runs it with the port)."""
    c = cases["matchGroupUnused"]
    _matlab_ok(c)
    _same_rois(as_list(cases["name"].out), c)


def test_an_unknown_load_type(cases, ref, session, view, headless_ui, monkeypatch):
    """'loadType=Block': MATLAB prints 'Not loading time series (loadType=Block)', then fails on
    the missing tSeries field; the port refuses before anything."""
    c = cases["trapLoadTypeCaps"]
    _crashed(c, "tSeries")
    m = _matlab_lines(c, ref, session)
    assert TOOK.sub("took <t>", m[0]).endswith("took <t>")
    assert m[1:] == ["(loadROITSeries) Not loading time series (loadType=Block)"]
    rois, err, lines, _, _ = _run(c, view, ref, session, headless_ui, monkeypatch)
    assert isinstance(err, ValueError) and "Unknown loadType 'Block'" in str(err) and lines == []


def test_a_previous_result_with_other_frames(cases, ref, session, view, headless_ui,
                                             monkeypatch):
    """'vox' into an old tSeries of 12 frames from a scan of 10: MATLAB's assignment error, which
    matlab=True gives too; the default reads the scan."""
    c = cases["backVoxFrames"]
    _crashed(c, "size of the left side")
    rois, err, _, _, _ = _run(c, view, ref, session, headless_ui, monkeypatch, matlab=True)
    assert isinstance(err, ValueError) and str(err) in str(c.error)
    rois, err, _, _, _ = _run(c, view, ref, session, headless_ui, monkeypatch)
    assert err is None and rois[0].tSeries.shape[1] == 10


def test_cancel_in_the_dialog(cases, ref, session, view, headless_ui, monkeypatch):
    c = cases["dialogCancel"]
    _crashed(c)
    rois, err, lines, calls, _ = _run(c, view, ref, session, headless_ui, monkeypatch)
    assert err is None and rois == [] and len(calls) == 1
    assert lines == _matlab_lines(c, ref, session) == ["(loadROITSeries) Unknown argument bar"]
    assert int(view_get(view, "curGroup")) == 2 == _ints(c.curGroup)[0]


# ----------------------------------------------------------------------------------------------
# the others
# ----------------------------------------------------------------------------------------------
def test_a_file_that_is_not_found(cases, ref, session, view, headless_ui, monkeypatch):
    """The first line as MATLAB's; MATLAB's dir listing laid out by its command window, the
    port's a row at a time: the same names."""
    c = cases["missing"]
    _matlab_ok(c)
    rois, err, lines, _, _ = _run(c, view, ref, session, headless_ui, monkeypatch)
    m = _matlab_lines(c, ref, session)
    want = f"(loadROITSeries) Could not find roi {os.path.join(session, 'ROIs', 'nosuch')}"
    assert lines[0] == m[0] == want and rois == [] and as_list(c.out) == []
    assert sorted(" ".join(lines[1:]).split()) == sorted(" ".join(m[1:]).split())


def _note(name, hint):
    return (f"(loadROITSeries) {name} is a variable of MATLAB's loadROITSeries, which getArgs "
            f"sets all the same (MATLAB's call changes); ignored here: {hint}")


def test_an_unknown_option_that_names_a_variable(cases, ref, session, view, headless_ui,
                                                 monkeypatch):
    """'scanList=[1 2]': MATLAB says 'Unknown argument scanList' and then assigns it in
    loadROITSeries' workspace (getArgs' assignin): two scans. The port ignores it, with a line
    of its own after getArgs'."""
    c = cases["argsUnknownLocal"]
    _matlab_ok(c)
    m = _matlab_lines(c, ref, session)
    assert m[0] == "(loadROITSeries) Unknown argument scanList"
    assert [float(r.scanNum) for r in as_list(c.out)] == [1.0, 2.0]
    rois, err, lines, _, _ = _run(c, view, ref, session, headless_ui, monkeypatch)
    assert [r.scanNum for r in rois] == [1.0] and lines[0] == m[0]
    assert lines[1] == _note("scanList", "give the scans as the third argument")
    _same_rois(rois, cases["name"])


def test_groupnum_as_an_unknown_option(cases, ref, session, view, headless_ui, monkeypatch):
    """'groupNum=2' after the group 1 is set: MATLAB's getArgs assigns groupNum = 2 after
    viewSet currentGroup ran with 1 -- the coordinates and the fields (groupNum, nFrames) for
    group 2, the series read from the view's current group, Raw (MotionComp's scan is a copy
    of it: the same numbers), the NaN line naming MotionComp. The port ignores it."""
    c = cases["argsUnknownGroup"]
    _matlab_ok(c)
    m = _matlab_lines(c, ref, session)
    assert m[0] == "(loadROITSeries) Unknown argument groupNum"
    assert m[1].startswith("(loadROITSeries) Loading tSeries for lV1 from Raw: 1: took")
    assert m[2] == ("(loadROITSeries) Deleted 1/18 (5.56%) voxels with NaNs in timeseries in ROI "
                    "lV1 MotionComp:1.")
    out = c.out
    assert float(out.groupNum) == 2.0 and float(out.nFrames) == 12.0
    rois, err, lines, _, _ = _run(c, view, ref, session, headless_ui, monkeypatch)
    assert err is None and (rois[0].groupNum, rois[0].nFrames) == (1.0, 11.0)
    assert lines[0] == m[0]
    assert lines[1] == _note("groupNum", "give the group as the fourth argument")
    assert lines[2:] == _matlab_lines(cases["name"], ref, session)
    _same_rois(rois, cases["name"])
    np.testing.assert_array_equal(rois[0].tSeries, np.asarray(out.tSeries, dtype=float))
    np.testing.assert_array_equal(rois[0].scanCoords, np.asarray(out.scanCoords, dtype=float))


def test_matched_voxels_in_a_box_of_the_scans_size(cases, ref, session, view, headless_ui,
                                                   monkeypatch):
    """An ROI on every voxel of run01 matched into run03 (run01 shifted 2 mm, one voxel, in x):
    the matched voxels' box, x 0..9, has run03's size, so MATLAB's 'block' does not fail --
    cbiReadNifti's contiguous branch reads the whole file and the shift is lost: voxel x gets the
    series of voxel x+1 (the voxels at x = 0 that of x = 1), silently. The port: NaN rows for
    the 48 voxels at x = 0 (the user's decision), every other voxel its own series."""
    c = cases["matchShiftedBox"]
    _matlab_ok(c)
    m = _matlab_lines(c, ref, session)
    assert m[0] == "(getROICoordinatesMatching) Matching Raw:3 ROI coordinates to Raw:1"
    assert m[1].startswith("(loadROITSeries) Loading tSeries for whole from Raw: 3: took")
    assert len(m) == 2                                           # (no NaN: no NaN line)
    coords = np.asarray(c.out.scanCoords, dtype=float)
    assert coords.shape == (4, 480) and coords[0].min() == 0 and coords[0].max() == 9
    xyz = coords[:3].astype(int)
    data = np.asarray(load_tseries(view, 3, group=1), dtype=float)
    np.testing.assert_array_equal(np.asarray(c.out.tSeries, dtype=float),
                                  data[xyz[0], xyz[1] - 1, xyz[2] - 1, :])   # (x+1, 1-based)
    rois, err, lines, _, _ = _run(c, view, ref, session, headless_ui, monkeypatch)
    assert err is None and lines[0] == m[0]
    assert lines[1] == ("(loadROITSeries) 48/480 voxels of ROI whole matched from Raw:1 are outside "
                        "Raw:3 (10x8x6 voxels): their time series are NaN (MATLAB gives every voxel "
                        "the series of the voxel at x+1, y+0: a box of the scan's size is read as "
                        "the whole scan)")
    assert lines[2].startswith("(loadROITSeries) Loading tSeries for whole from Raw: 3: took")
    assert lines[3] == ("(loadROITSeries) whole Raw:3 has 48/480 (10.00%) voxels with NaNs in "
                        "timeseries")
    r = rois[0]
    np.testing.assert_array_equal(r.scanCoords, coords)
    out = xyz[0] == 0
    assert np.isnan(r.tSeries[out]).all() and out.sum() == 48
    np.testing.assert_array_equal(r.tSeries[~out],
                                  data[xyz[0][~out] - 1, xyz[1][~out] - 1, xyz[2][~out] - 1, :])


def test_no_arguments(cases, ref, capsys):
    c = cases["noArgs"]
    _matlab_ok(c)
    # (R2025b's help marks the function's name up -- <strong>loadROITSeries</strong> -- and its
    #  see-also links, also in evalc's capture: his run of 2026-12-05)
    text = re.sub(r"<[^>]+>", "", str(c.printed))
    assert "usage: rois = loadROITSeries" in text and as_list(c.out) == []
    assert load_roi_tseries() == []
    assert "rois = load_roi_tseries(v, roiname, scan_list, group_num" in capsys.readouterr().out


def test_matlabs_side_effect_on_the_view(cases, ref):
    """What MATLAB's view holds afterwards, as the code reading predicts (the port's view never
    changes): getROICoordinates installs each ROI struct (viewSet newROI, replacing one of the
    same name) into MLR.views from loadROITSeries' stale view, so the last ROI read from a file
    stays, the earlier ones are lost again, and roiGroup gains the name of every ROI loaded."""
    def names(label):
        return [str(n) for n in as_cell_items(cases[label].roiNames)]

    assert names("file") == VIEW_ROIS + ["onlyfile"]
    assert names("fileTwoVars") == VIEW_ROIS + ["beta"]
    assert names("struct") == VIEW_ROIS + ["structroi"]
    assert names("twoStructs") == VIEW_ROIS + ["s2"]
    assert names("oneChar") == VIEW_ROIS + ["a"]
    assert names("name") == VIEW_ROIS
    assert [str(n) for n in as_cell_items(cases["name"].roiGroup)] == VIEW_ROIS + ["lV1"]
    c = cases["structSameName"]
    assert names("structSameName") == VIEW_ROIS
    np.testing.assert_array_equal(np.asarray(as_cell_items(c.roiCoords)[0], dtype=float),
                                  np.asarray(ref.structs.lV1other.coords, dtype=float))
    assert _ints(cases["groupByName"].curGroup) == [2]
    e = cases["emptyView"]
    assert _ints(e.viewNums) == [1, 2]
    assert [str(n) for n in as_cell_items(as_cell_items(e.otherViewROINames)[0])] == ["onlyfile"]
