"""mrDispOverlay against MATLAB's own (validation/dispoverlay_check.m, the suite 'dispoverlay' of
tests/_reference.py): each of the script's cases run again with the port -- on a copy of the
session the script made (validation/out/dispoverlay/session/: Raw scans 1-2 of 4x3x2 voxels,
scan 3 of 3x3x2, a group Second with a copy of scan 1), the same maps, scans, group (a number, a
name, or the analysis struct the script made: erAnal, erAnal without its overlays field), the
same view (none -- MATLAB with two outputs, the port with ``show=False``: a view made and
deleted --, a new view, a new view on group 1 with the analysis 'existing' installed) and the
same option list, MATLAB's strings and values as they are (the port parses them as evalargs
does) -- and compared:

* where the port behaves as MATLAB (:data:`SAME`): the analysis returned -- every field of the
  analysis and of each overlay (name, function, groupName, reconcileFunction, the data per
  scan, params with scanNum and tseriesFile, range, clip, colormap, colorRange, alpha,
  colormapType, interrogator, mergeFunction), the dates excepted --, the saved file (its place
  under the session, the name of its variable -- fixBadChars of the save name -- and its
  content), whether the returned view is empty, the session kept open (MATLAB's deleteView of
  the last view clears MLR -- recorded as mlrCleared --, and mrGlobals reloads the session from
  the current folder at the next call; the port keeps it open: delete_view(keep_session=True),
  docs/differences.md "mrDispOverlay in the window"), the case's view afterwards (current
  group, scan, analyses, overlays) and the
  messages (MATLAB's printout read as a terminal shows it -- mgl's disppercent overwrites its
  percentage; a line it holds open, cut by a warning, read as its message --, with the port's
  ``mlr.disp`` lines and its warnings as 'Warning: ...'; saveAnalysis' 'Saving <file>...done'
  on both sides, each side's session folder written '<session>'). Left out of the messages:
  the timing of viewSet newOverlay's disppercent ('...: took 0 secs 5 ms', code outside
  mrDispOverlay: the port prints the message only) and the port's own line for an option
  string it ignores. The port runs with MATLAB's overlayRangeBehaviour and overwritePolicy of
  the run;
* MATLAB's own errors (mrErrorDlg's, :data:`ERRORS`): the port raises the same text;
* where MATLAB fails (:data:`CRASHES`, as the code reading predicted: a group given by name, an
  analName with a space, overlayNames as one text, no maps without overlayNames --
  length(overlayNames) of a variable never set, mrDispOverlay.m:197, also into the view's
  current analysis --, no maps with overlayNames and a new analysis -- dateString, set only in
  the overlay loop, :294 --, an analysis without an overlays field, too few maps with two
  outputs), MATLAB's error next to what the port does -- for 'groupNameSave' MATLAB's saved
  file (it saves before failing) against the port's; where both refuse (:data:`REFUSED`: d with
  two scans, a scan out of range), MATLAB's failure next to the port's ValueError;
* the probes: mrDispOverlay with no arguments (its help) and with two, getMLRView with no
  window (nothing printed, empty), disppercent's printout (also with a line printed while its
  line is open).

Needs validation/reference_dispoverlay.mat and validation/out/dispoverlay/ (skipped without
them)."""

import glob
import os
import re
import shutil

import numpy as np
import pytest

from _reference import reference, validation_dir
from mrpytools.analysis.dispoverlay import get_mlr_view, mr_disp_overlay
from mrpytools.core.mlr import mlr, open_session
from mrpytools.core.prefs import set_pref
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.io import matfile
from mrpytools.io.matfile import MatStruct, MatStructArray, as_list, is_empty
from mrpytools.mlab import as_cell_items, iscell

pytestmark = pytest.mark.matlab_reference("dispoverlay")

#: the cases in which the port behaves as MATLAB
SAME = ["one", "oneGroup2", "mapsCell", "nanMap", "scan3OwnSize", "wrongSize", "twoMaps",
        "twoMapsNames", "threeMapsFewerNames", "namesAndName", "nameWithSpace", "namesWithSpace",
        "quotedValue", "twoScansTwoMaps", "twoScansOneMap", "threeScansTwoMaps", "cmapGray",
        "cmapCell", "colormapType", "colormapTypeCell", "rangeClip", "rangeClipStrings",
        "rangeClipCells", "rangeOutsideClip", "rangeEmpty", "interrogator", "interrogatorNext",
        "analName", "repeatedOption", "unknownOption", "notText", "params", "paramsDotted",
        "paramsBoth", "d", "saveName", "saveNameView", "saveNameGroup2", "saveNameSpace",
        "saveNameEmpty", "viewOne", "viewGroup2", "curAnal", "curAnalSameName", "curAnalDNamed",
        "curAnalSave", "curAnalOtherGroup", "intoErAnal", "intoErAnalSameName",
        "intoErAnalInterrogator", "intoErAnalNone", "intoErAnalSave"]
#: MATLAB's own errors (mrErrorDlg's): the port raises the same text
ERRORS = ["groupOutOfRange"]
#: MATLAB fails; the port does not: (a function on MATLAB's error's stack, words of its message)
CRASHES = {
    "groupName": ("mrDispOverlay", ["out of range"]),
    "groupNameView": ("mrDispOverlay", ["out of range"]),
    "groupNameSave": ("mrDispOverlay", ["out of range"]),
    "threeScansTwoMapsTemp": ("callAndCatch", ["not assigned"]),
    "analNameSpace": ("mrDispOverlay", ["field"]),
    "overlayNamesText": ("mrDispOverlay", ["brace"]),
    # no maps without overlayNames: length(overlayNames), mrDispOverlay.m:197, of a variable the
    # naming loop (1:numOverlays, numOverlays 0) never set -- into a new analysis or the view's
    "noMapsNew": ("mrDispOverlay", ["overlaynames"]),
    "curAnalD": ("mrDispOverlay", ["overlaynames"]),
    # no maps with overlayNames, a new analysis: a.(analName).date = dateString (:294), set only
    # in the overlay loop
    "noMapsNewNamed": ("mrDispOverlay", ["datestring"]),
    "intoNoOverlays": ("mrDispOverlay", ["interrogator"]),
}
#: both refuse -- MATLAB fails (or installs no overlay), the port raises ValueError before
#: installing anything: (the port's words)
REFUSED = {"dTwoScans": "one scan only", "curAnalDTwoScans": "one scan only",
           "scanOutOfRange": "out of range"}

#: the port's own line for an option string it ignores (not in MATLAB)
PORT_ONLY = re.compile(r"^\(mrDispOverlay\) \S+ is (not an option of mrDispOverlay|an argument of "
                       r"MATLAB's mrDispOverlay)")
#: each side's session folder in the messages (saveAnalysis' 'Saving <file>...done')
SESSION = "<session>"
TOOK = re.compile(r"took (?:\d+ hours )?(?:\d+ min )?\d+ secs \d+ ms")
#: mgl's disppercent moves the cursor with ``tput sc`` (ESC 7), ``tput rc`` (ESC 8) and ``tput
#: cub n`` (ESC [ n D) -- evalc captures them (tests/test_loadroitseries_reference.py)
_ESC = re.compile(r"\x1b7|\x1b8|\x1b\[(\d*)D")
#: mgl's disppercent's percentage with its time estimate, written after ESC 8: '00% (00:00:00)'
#: at the start, 'NN% (hh:mm:ss)' at each update (disppercent.m:93, :179/:182)
_PERCENT = re.compile(r"\x1b8\d{2}% \(\d{2,}:\d{2}:\d{2}\)")
#: R2025b's desktop marks a warning()'s text in what evalc captures
_WARNING_MARKUP = re.compile(r"\[\x08(.*?)\]\x08 ?")


@pytest.fixture(scope="module")
def ref():
    return reference("dispoverlay")


@pytest.fixture(scope="module")
def cases(ref):
    return {str(c.label): c for c in as_list(ref.cases)}


@pytest.fixture(scope="module")
def session(ref, tmp_path_factory):
    src = os.path.join(validation_dir(), "out", "dispoverlay", "session")
    if not os.path.isfile(os.path.join(src, "mrSession.mat")):
        pytest.skip("validation/out/dispoverlay not found (written by dispoverlay_check.m)")
    root = str(tmp_path_factory.mktemp("dispoverlay") / "session")
    shutil.copytree(src, root)
    return root


@pytest.fixture
def at_session(ref, session, monkeypatch):
    """In the copy of the session, with the preferences MATLAB's run had that change what the
    port does here (in memory: the next test starts from the defaults again, tests/conftest.py):
    overlayRangeBehaviour (isoverlay widens a range to its clip under 'New') and overwritePolicy
    ('Overwrite', the script's: saveAnalysis never asks)."""
    for name in ("overlayRangeBehaviour", "overwritePolicy"):
        set_pref(name, str(ref.prefs[name]))
    monkeypatch.chdir(session)
    yield session
    mlr.reset()


# ----------------------------------------------------------------------------------------------
def _terminal(text) -> str:
    """``text`` as a terminal shows it: ESC 7 saves the cursor column, ESC 8 restores it, ESC [n D
    moves n columns left, a backspace deletes the character before it, and what is written after
    a move overwrites what was there."""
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


def _matlab_messages(text, home=None) -> list:
    """MATLAB's printout as messages: read as a terminal shows it -- mgl's disppercent prints
    '<message>: ', saves the cursor (ESC 7) and writes its percentage after ESC 8 at the start
    and at each update, then 'took ...': the percentages dropped first (a line printed while
    disppercent's line is open, as mrWarnDlg's 'Warning: ...' in viewSet newOverlay, puts the
    later percentages and the timing on a line of their own); mrTools' own disppercent: deleted
    by backspaces --, a 'Warning: ...' that disppercent's unfinished line holds split off (the
    message before it read without its ': ', as a finished line's), disppercent's timing left
    out, as are mlrPath's and mrGlobals' first-time lines; ``home`` (the session folder MATLAB
    ran in), where saveAnalysis' 'Saving <file>...done' names it, written '<session>'."""
    text = _PERCENT.sub("\x1b8", str(text))
    text = _WARNING_MARKUP.sub(r"\1", text)
    if home:
        text = text.replace(str(home), SESSION)
    text = re.sub(r" 00\.00[^\n]*?\x08+took ", ": took ", text)
    out = []
    for line in _terminal(text).split("\n"):
        pieces = re.split(r"(?=Warning: )", line)
        for k, piece in enumerate(pieces):
            piece = TOOK.sub("took <t>", piece).strip()
            piece = re.sub(r":? *took <t>$", "", piece).strip()
            if k + 1 < len(pieces) or piece.startswith("(viewSet:newOverlay) Installing "
                                                       "overlays for"):
                piece = piece.rstrip(":").strip()     # (a disppercent line cut: its message)
            if not piece or piece.startswith(("(mlrPath) ", "(mrGlobals) ")):
                continue
            out.append(piece)
    return out


def _port_messages(calls, home=None) -> list:
    """What the port said, as MATLAB's command window shows it: disp lines as they are, warnings
    as 'Warning: ...' (mrWarnDlg.m); the port's line for an ignored option left out; ``home``
    (the session folder) written '<session>'."""
    out = []
    for c in calls:
        if c.name == "disp":
            msg = str(c.args[0])
        elif c.name == "warn":
            msg = f"Warning: {c.args[0]}"
        else:
            continue
        if home:
            msg = msg.replace(str(home), SESSION)
        if not PORT_ONLY.match(msg):
            out.append(msg)
    return out


def _differences(p, m, where="") -> list:
    """Where the port's value ``p`` differs from MATLAB's ``m``: structs field by field (the
    fields as sets -- MATLAB's orderfields order is not a value --, 'date' left out), struct
    arrays and cells element by element, texts exactly, numbers to 1e-12 (NaN equal to NaN), []
    equal to an empty cell or None."""
    if isinstance(m, (MatStruct, MatStructArray)) or isinstance(p, (MatStruct, MatStructArray)):
        if is_empty(p) and is_empty(m):
            return []
        if isinstance(m, MatStructArray) or isinstance(p, MatStructArray):
            pl, ml = as_list(p), as_list(m)
            if len(pl) != len(ml) or not all(isinstance(x, MatStruct) for x in pl):
                return [f"{where}: {len(pl)} structs, MATLAB {len(ml)}"]
            out = []
            for k, (a, b) in enumerate(zip(pl, ml)):
                out += _differences(a, b, f"{where}({k + 1})")
            return out
        if not (isinstance(p, MatStruct) and isinstance(m, MatStruct)):
            return [f"{where}: {type(p).__name__}, MATLAB {type(m).__name__}"]
        pf = {f for f in p.fieldnames if f != "date"}
        mf = {f for f in m.fieldnames if f != "date"}
        if pf != mf:
            return [f"{where}: fields differ -- port only {sorted(pf - mf)}, MATLAB only "
                    f"{sorted(mf - pf)}"]
        out = []
        for f in m.fieldnames:
            if f != "date":
                out += _differences(p[f], m[f], f"{where}.{f}")
        return out
    if iscell(m) or iscell(p):
        if is_empty(p) and is_empty(m):
            return []
        pl, ml = as_cell_items(p), as_cell_items(m)
        if len(pl) != len(ml):
            return [f"{where}: {len(pl)} cells, MATLAB {len(ml)}"]
        out = []
        for k, (a, b) in enumerate(zip(pl, ml)):
            out += _differences(a, b, f"{where}{{{k + 1}}}")
        return out
    if isinstance(m, str) or isinstance(p, str):
        if is_empty(p) and is_empty(m):
            return []
        return [] if p == m else [f"{where}: {p!r}, MATLAB {m!r}"]
    if is_empty(m) or is_empty(p):
        return [] if (is_empty(m) and is_empty(p)) else [f"{where}: {p!r}, MATLAB {m!r}"]
    a, b = np.asarray(p, dtype=float), np.asarray(m, dtype=float)
    if a.size == 1 and b.size == 1:
        a, b = a.reshape(()), b.reshape(())
    if a.shape != b.shape:
        return [f"{where}: shape {a.shape}, MATLAB {b.shape}"]
    if not np.allclose(a, b, rtol=0.0, atol=1e-12, equal_nan=True):
        return [f"{where}: values differ (at most {np.nanmax(np.abs(a - b))})"]
    return []


def _same(p, m, label, what):
    bad = _differences(p, m, f"{label}:{what}")
    assert not bad, "\n".join(bad)


def _int(x) -> int:
    return int(round(float(np.ravel(np.asarray(x, dtype=float))[0])))


def _group(c, ref):
    """The case's group: a number, a name, or the analysis struct the script made (a copy)."""
    g = c.group
    if isinstance(g, str):
        if g == "$erAnal":
            return ref.erAnal.copy(deep=True)
        if g == "$noOverlays":
            return ref.erAnalNoOverlays.copy(deep=True)
        return g
    return _int(g)


def _names(x) -> list:
    return [str(n) for n in as_cell_items(x)] if not is_empty(x) else []


class _Result:
    def __init__(self):
        self.v = self.analysis = self.error = None
        self.messages = []
        self.view_state = None
        self.saved = self.saved_file = self.saved_variable = None
        self.session_closed = None


def _run(c, ref, session, headless_ui, **keywords):
    """The case with the port, as the script ran it in MATLAB."""
    open_session(session)
    home = mlr.home_dir                 # (the session folder as the port names it: messages)
    mode = str(c.viewMode)
    v = None
    if mode != "none":
        v = new_view()
        if mode == "withAnal":
            view_set(v, "curGroup", 1)
            view_set(v, "newAnalysis", ref.existing.copy(deep=True))
    options = as_cell_items(c.options)
    r = _Result()
    n0 = len(headless_ui.calls)
    try:
        r.v, r.analysis = mr_disp_overlay(c.maps, c.scan, _group(c, ref), v, *options,
                                          show=False if mode == "none" else None, **keywords)
    except Exception as e:  # noqa: BLE001  (compared with MATLAB's error)
        r.error = e
    r.messages = _port_messages(headless_ui.calls[n0:], home)
    r.session_closed = not mlr.is_open
    if v is not None and mlr.is_open and mlr.views[v.view_num - 1] is v:
        r.view_state = {"curGroup": view_get(v, "curGroup"), "curScan": view_get(v, "curScan"),
                        "analysisNames": view_get(v, "analysisNames") or [],
                        "curAnalysis": view_get(v, "curAnalysis"),
                        "overlayNames": view_get(v, "overlayNames") or [],
                        "curOverlay": view_get(v, "curOverlay")}
    name = str(c.saveName)
    if name:
        found = glob.glob(os.path.join(glob.escape(session), "**", glob.escape(name) + ".mat"),
                          recursive=True)
        if found:
            r.saved_file = os.path.relpath(found[0], session).replace(os.sep, "/")
            data = matfile.loadmat(found[0])
            r.saved_variable, r.saved = next(iter(data.items()))
            for f in found:
                os.remove(f)
    return r


def _matlab_ok(c):
    assert str(c.error) == "", f"MATLAB's case {c.label} failed: {c.error}\n{c.stackText}"


def _same_view_state(r, c):
    if not bool(c.hasViewState):
        return
    m = c.viewState
    # (the script's viewState keeps only the error when a viewGet failed)
    assert "error" not in m, f"{c.label}: MATLAB's viewState failed: {m.error}"
    assert r.view_state is not None, f"{c.label}: the view is gone, MATLAB's lives"
    p = r.view_state
    assert _int(p["curGroup"]) == _int(m.curGroup), c.label
    assert _int(p["curScan"]) == _int(m.curScan), c.label
    assert [str(x) for x in p["analysisNames"]] == _names(m.analysisNames), c.label
    assert [str(x) for x in p["overlayNames"]] == _names(m.overlayNames), c.label
    for f in ("curAnalysis", "curOverlay"):
        if is_empty(m[f]):
            assert is_empty(p[f]), (c.label, f)
        else:
            assert _int(p[f]) == _int(m[f]), (c.label, f)


def _crashed(c, function, words):
    assert str(c.error) != "", f"MATLAB's case {c.label} did not fail (code reading predicted it)"
    assert function in str(c.stackText), (c.label, str(c.stackText))
    for w in words:
        assert w in str(c.error).lower(), f"{c.label}: MATLAB's error {c.error!r}"


# ----------------------------------------------------------------------------------------------
def test_the_script_ran_every_case(ref, cases):
    assert sorted(cases) == sorted(SAME + ERRORS + list(CRASHES) + list(REFUSED))
    assert str(ref.mrDispOverlayFile).endswith("mrDispOverlay.m")
    assert str(ref.prefs.verbose) == "No" and str(ref.prefs.defaultPrecision) == "double"
    assert str(ref.prefs.overwritePolicy) == "Overwrite"            # (saveAnalysis never asks)
    assert str(ref.prefs.overlayRangeBehaviour) in ("Classic", "New")
    # the stand-in, not mrTools' mrErrorDlg (which stops in keyboard): at the start, and in
    # every case before and after its call (newView's mlrPath can put mrTools above it)
    assert "standins" in str(ref.mrErrorDlgFile), str(ref.mrErrorDlgFile)
    for label, c in cases.items():
        assert "standins" in str(c.mrErrorDlgFile), (label, str(c.mrErrorDlgFile))
        assert "standins" in str(c.mrErrorDlgAfter), (label, str(c.mrErrorDlgAfter))
        assert str(c.get("deleteError", "")) == "", (label, str(c.deleteError))
    for f in ("erAnalError", "existingError", "getMLRViewError"):
        assert str(ref.get(f, "")) == "", (f, str(ref.get(f)))
    assert [str(x) for x in as_cell_items(ref.groupNames)] == ["Raw", "Second"]
    assert np.ravel(ref.nScans).tolist() == [3.0, 1.0]
    # the analyses the cases pass in, as mrDispOverlay made them
    assert str(ref.erAnal.name) == "erAnal" and str(ref.erAnal.function) == "eventRelated"
    assert [str(o.name) for o in as_list(ref.erAnal.overlays)] == ["r2"]
    assert str(as_list(ref.erAnal.overlays)[0].interrogator) == "eventRelatedPlot"
    assert "overlays" not in ref.erAnalNoOverlays
    assert [str(o.name) for o in as_list(ref.existing.overlays)] == ["first"]


def test_disppercent_as_the_tests_read_it(ref):
    """The probes: disppercent's printout is read as nothing but its message (the timing left
    out) -- mgl's (first on his path: its percentage overwritten in place) and mrTools' own
    (deleted by backspaces) alike; a line printed while mgl's line is open (mrWarnDlg's
    'Warning: ...' inside viewSet newOverlay) split off, the message before it as a finished
    line's, the later percentage and the timing (on a line of their own) left out."""
    assert _matlab_messages(ref.disppercentProbe) == ["(probe) Message"]
    assert _matlab_messages(ref.disppercentWarnProbe) == ["(probe) W", "Warning: (probe) w"], \
        repr(str(ref.disppercentWarnProbe))
    # mgl's sequence (disppercent.m: '<message>: ', ESC 7, then ESC 8 + '00% (00:00:00)'; each
    # update ESC 8 + 'NN% (hh:mm:ss)'; at the end ESC 8 + 'took ...'), byte for byte as his
    # loadROITSeries run of 2026-12-05 captured it (the loadroitseries suite's
    # ref.disppercentProbe2), and mrTools' own
    mgl = ("(probe) Two: \x1b7\x1b800% (00:00:00)\x1b850% (00:00:00)\x1b899% (00:00:00)"
           "\x1b8took 0 secs 224 ms\n")
    own = "(probe) Message 00.00% (00 hrs 00 min 00 sec)" + "\b" * 29 + "took 0 secs 138 ms\n"
    assert _matlab_messages(mgl) == ["(probe) Two"]
    assert _matlab_messages(own) == ["(probe) Message"]
    # viewSet newOverlay with mrWarnDlg's line inside (wrongSize): disppercent(-inf, ...), the
    # warning, disppercent(1) ('99%'), disppercent(inf)
    wrong = ("(viewSet:newOverlay) Installing overlays for a: \x1b7\x1b800% (00:00:00)"
             "Warning: (x) bad\n\x1b899% (00:00:00)\x1b8took 0 secs 3 ms\n"
             "(mrDispOverlay) Num overlays: 1\n")
    assert _matlab_messages(wrong) == ["(viewSet:newOverlay) Installing overlays for a",
                                       "Warning: (x) bad", "(mrDispOverlay) Num overlays: 1"]
    # (the 'Incorrect number of scans' path returns without disppercent(inf))
    assert _matlab_messages("(viewSet:newOverlay) Installing overlays for a: \x1b7\x1b800% "
                            "(00:00:00)Warning: (x) scans\n") == \
        ["(viewSet:newOverlay) Installing overlays for a", "Warning: (x) scans"]
    # saveAnalysis' line, the session folder written '<session>' (the port's the same way)
    assert _matlab_messages("Saving /x/s/Raw/A/n.mat...done\n(mrDispOverlay) Num overlays: 1\n",
                            "/x/s") == ["Saving <session>/Raw/A/n.mat...done",
                                        "(mrDispOverlay) Num overlays: 1"]


def test_the_analyses_the_port_makes_of_the_setup(ref, at_session, headless_ui):
    """The script's two setup calls (erAnal, existing) again with the port: the same analyses
    (before the script set erAnal's function and guiFunction)."""
    a = ref.maps.A
    _, er = mr_disp_overlay([a, ref.maps.B], [1, 2], 1, None, "analName=erAnal",
                            "overlayName=r2", "interrogator=eventRelatedPlot", show=False)
    want = ref.erAnal.copy(deep=False)
    want.function, want.guiFunction = "", ""
    _same(er, want, "erAnal", "analysis")
    open_session(at_session)
    _, ex = mr_disp_overlay(a, 1, 1, None, "analName=existing", "overlayName=first", show=False)
    _same(ex, ref.existing, "existing", "analysis")
    for text in (ref.erAnalPrinted, ref.existingPrinted):
        assert "(mrDispOverlay) Num overlays: 1" in _matlab_messages(text)


@pytest.mark.parametrize("label", SAME)
def test_the_same_as_matlab(cases, ref, at_session, headless_ui, label):
    c = cases[label]
    _matlab_ok(c)
    r = _run(c, ref, at_session, headless_ui)
    assert r.error is None, r.error
    assert r.messages == _matlab_messages(c.printed, ref.homeDir), label
    assert (r.v is None) == bool(c.vEmpty), label
    if bool(c.hasAnalysis):
        _same(r.analysis, c.analysis, label, "analysis")
    else:
        assert r.analysis is None, label
    # (MATLAB's deleteView of its last view cleared MLR where c.mlrCleared; the port keeps the
    #  session open -- a script opens it by path, not from the current folder)
    assert not r.session_closed, label
    _same_view_state(r, c)
    if str(c.saveName):
        assert bool(c.hasSaved), f"{label}: MATLAB saved nothing"
        assert r.saved_file == str(c.savedFile).replace("\\", "/"), label
        # saveAnalysis' variable: fixBadChars of the name (saveAnalysis.m:173-180)
        assert r.saved_variable == str(c.savedVariable), (label, r.saved_variable)
        _same(r.saved, c.saved, label, "saved")


@pytest.mark.parametrize("label", ERRORS)
def test_matlabs_errors_the_port_raises_the_same(cases, ref, at_session, headless_ui, label):
    c = cases[label]
    assert str(c.error) != "" and "mrErrorDlg" in str(c.identifier), (c.error, c.identifier)
    r = _run(c, ref, at_session, headless_ui)
    assert r.error is not None and str(r.error) == str(c.error), (str(r.error), str(c.error))


@pytest.mark.parametrize("label", sorted(CRASHES))
def test_matlabs_crashes_the_port_does_not_fail(cases, ref, at_session, headless_ui, label):
    c = cases[label]
    _crashed(c, *CRASHES[label])
    r = _run(c, ref, at_session, headless_ui)
    assert r.error is None, r.error
    a = r.analysis
    if label.startswith("groupName"):
        # MATLAB installs, saves -- and then fails at viewSet(v,'curGroup',groupNum(1)) ('S');
        # the port ends on group 2
        assert str(a.groupName) == "Second" and [o.name for o in a.overlays] == ["mrDispOverlay"]
        if label == "groupNameView":
            assert _int(r.view_state["curGroup"]) == 2
        if label == "groupNameSave":
            assert bool(c.hasSaved), "MATLAB saved before it failed (code reading predicted it)"
            assert r.saved_file == str(c.savedFile).replace("\\", "/")
            assert r.saved_variable == str(c.savedVariable)
            _same(r.saved, c.saved, label, "saved")
    elif label == "threeScansTwoMapsTemp":
        assert r.v is None and a is None
        assert r.messages == _matlab_messages(c.printed, ref.homeDir)   # (until MATLAB's error)
    elif label == "analNameSpace":
        assert str(a.name) == "my anal" and str(a.type) == "my anal"
    elif label == "overlayNamesText":
        assert [o.name for o in a.overlays] == ["abc", "abc2"]
    elif label in ("noMapsNew", "noMapsNewNamed"):
        # a new analysis without overlays holding d for scan 1, dated now
        assert str(a.name) == "mrDispOverlayAnal" and is_empty(a.overlays)
        assert as_cell_items(a.d)[0].x == 1 and str(a.date) != ""
    elif label == "curAnalD":
        # d into the view's current analysis (viewSet newd), its overlay kept
        assert str(a.name) == "existing" and as_cell_items(a.d)[0].x == 2
        assert [str(o.name) for o in as_list(a.overlays)] == ["first"]
        assert r.view_state["analysisNames"] == ["existing"]
        assert r.view_state["overlayNames"] == ["first"]
    elif label == "intoNoOverlays":
        o = as_list(a.overlays)[-1]
        assert o.name == "mrDispOverlay" and o.interrogator == "timecoursePlot"


@pytest.mark.parametrize("label", sorted(REFUSED))
def test_where_both_refuse(cases, ref, at_session, headless_ui, label):
    """MATLAB fails (or, for a scan out of range, installs no overlay: viewSet newOverlay's
    'Incorrect number of scans'); the port raises ValueError before installing anything."""
    c = cases[label]
    if label == "scanOutOfRange":
        no_overlay = not bool(c.hasAnalysis) or is_empty(c.analysis.get("overlays"))
        assert str(c.error) != "" or no_overlay, "MATLAB installed an overlay for scan 5 of 3"
    else:
        assert str(c.error) != "", f"MATLAB's case {label} did not fail"
    r = _run(c, ref, at_session, headless_ui)
    assert isinstance(r.error, ValueError) and REFUSED[label] in str(r.error), r.error
    if r.view_state is not None:
        assert r.view_state["overlayNames"] == (["first"] if c.viewMode == "withAnal" else [])


def test_no_arguments(ref, capsys):
    # (R2025b's help marks the function's name up -- <strong>mrDispOverlay</strong> --, also in
    #  evalc's capture)
    text = re.sub(r"<[^>]+>", "", str(ref.noArgsPrinted))
    assert "usage: [view analysis] = mrDispOverlay" in text
    assert "mrDispOverlay(map,1,2)" in re.sub(r"<[^>]+>", "", str(ref.twoArgsPrinted))
    assert "not assigned" in str(ref.twoArgsError)                 # (two outputs asked for)
    assert mr_disp_overlay() == (None, None)
    assert mr_disp_overlay(1, 2) == (None, None)
    out = capsys.readouterr().out
    assert out.count("group_num, v=None, *options, **keywords)") == 2


def test_get_mlr_view_without_a_window(ref, at_session, headless_ui):
    """MATLAB's getMLRView with no view and with a view without a figure: nothing printed (MLR
    is there: mrGlobals made it), [] returned; the port: None, nothing said."""
    for printed, empty in ((ref.getMLRViewNonePrinted, ref.getMLRViewNoneEmpty),
                           (ref.getMLRViewHiddenPrinted, ref.getMLRViewHiddenEmpty)):
        assert _matlab_messages(printed) == [] and bool(empty)
    open_session(at_session)
    n0 = len(headless_ui.calls)
    assert get_mlr_view() is None
    new_view()
    assert get_mlr_view() is None and _port_messages(headless_ui.calls[n0:]) == []
