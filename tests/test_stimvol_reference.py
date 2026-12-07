"""getStimvol against MATLAB's own (validation/stimvol_check.m, the suite 'stimvol' of
tests/_reference.py): each of the script's cases run again with the port -- on a copy of the
session the script made (validation/out/stimvol/session/: six runs, Concatenation 1 of Raw 1-4,
Averages 1-3 of Raw 5-6, Raw 1-2 and Raw 3, Concatenation 2 of Averages 1-2; the stimfiles in
Etc), the case's stimfiles linked to the same Raw scans (and to scans of other groups
themselves, the case's 'own' links), the case's auxParams set (volTrigRatio), the same scan
analysed with the same stimVariable -- and compared:

* where the port behaves as MATLAB, getStimvol's printout line by line (MATLAB's warnings --
  mrWarnDlg's and warning()'s 'Warning: ...' lines, the backtrace off -- with the port's
  ``mlr.warn`` texts as 'Warning: ...'), the stimvols, names, durations and supersampling
  factors, viewGet 'stimfile''s positions (removeEmpties 0) and the names and types of loadScan's
  d.stimfile (viewGetLoadStimFile's filetype detection); of loadScan's printout the line the
  port prints too ('(loadScan) Setting total junk frames for all scans to 0': the port's
  load_scan prints neither '(loadScan) Loading scan ...' nor '(loadScan) 3D sequence ...',
  docs/differences.md, GLM_v2 interrogators);
* where the port fixes one of MATLAB's data errors (a concatenation's run without a stimfile or
  a concatenation linked itself to one: the stimfiles taken in order; an average's different
  stimfiles: the first one's; more durations than events: the first ones; 'Block' durations of
  events not in time order: in sample order), the same with ``matlab=True`` -- and what the
  default gives instead;
* MATLAB's own errors (mrErrorDlg's), the same text from the port;
* where MATLAB fails (the crashes the port fixes: an event-times file whose stimtimes_s is not a
  cell, a run or an averaged scan linked to two stimfiles, an average with junk frames, the view
  form on an average, 'Block' with a negative time, fewer durations than events, the
  concatenation of two averages, the average of one scan whose Raw scan is linked to two),
  MATLAB's error next to what the port does;
* an unknown stimfile type (MATLAB prints and returns no events), next to the port's refusal and
  its ``matlab=True``.

The port adds one line, for an average whose stimfiles hold the same events: it is left out of
the comparison by its exact form (:data:`AVERAGE_LINE`).

Needs validation/reference_stimvol.mat and validation/out/stimvol/ (skipped without them)."""

import os
import re
import shutil

import numpy as np
import pytest

from _reference import reference, validation_dir
from mrpytools.analysis.eventrelated import load_scan
from mrpytools.analysis.stimvol import get_stimvol
from mrpytools.core.mlr import mlr, open_session
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.io.matfile import MatStruct, as_list, is_empty
from mrpytools.mlab import as_cell_items, iscell

pytestmark = pytest.mark.matlab_reference("stimvol")

#: the cases in which the port behaves as MATLAB
SAME = ["evSingle", "evDuration", "evFromFile", "evAutoFromFile", "evAutoSetValue",
        "evAutoNoDurations", "evSetValue3", "evColumns", "evNoNames", "evView",
        "afniSingle", "afniNames", "afniAuto", "svColumn", "svEmpty", "concatEv", "concatEvAuto",
        "concatAfni", "concatMixed", "concatEmptyRun", "concatEmptyRunEv",
        "averageOneLinked",
        # (added after the review of 2026-12-06)
        "afniVolTrig", "evVolTrig", "concatVolTrigMissing", "concatVolTrigCell",
        "afniAutoSetValue", "evAutoDesignChanged", "averageOwnLink"]
#: as MATLAB, the port's line about the average's stimfiles added (AVERAGE_LINE)
PORT_LINE = ["averageSame"]
#: as MATLAB, MATLAB's warning() compared with the last warning recorded (evalc's capture of it
#: is compared too when it holds it)
WARNING = ["evSetValueNoDesign"]
#: MATLAB's data errors: the port with matlab=True behaves as MATLAB, the default does not
SWITCHED = ["concatMissing2", "concatMissing4", "concatMissing2View",
            "evBlockUnsorted", "evMoreDurations", "concatOwnLink",
            # 'Block' with junk frames: MATLAB ends each run's last block junkFrames early (fixed
            # 2026-12-06)
            "evBlock", "concatEvBlock"]
#: as MATLAB (the first stimfile's events), the port's warning added: an average whose stimfiles
#: differ (the user's decision of 2026-12-06: warned about, not refused)
WARNED = ["averageDiffer"]
#: MATLAB's own errors (mrErrorDlg): the port raises the same text
ERRORS = ["afniSetValue2", "svMatrix"]
#: MATLAB fails; the port does not (each checked in its own test below)
CRASHES = ["evNumeric", "concatTwo", "averageJunk", "averageTwo", "averageView",
           "evBlockNegative", "evFewerDurations", "concatAverages", "oneOriginalTwo"]
OTHERS = ["unknownType"]

#: the port's line for an average whose stimfiles hold the same events (not in MATLAB)
AVERAGE_LINE = re.compile(r"^\(getStimvol\) The \d+ stimfiles of this scan \(.*\) hold the "
                          r"same events: using .*'s$")

#: MATLAB's warning() text for 'Set value' without designSupersampling (getStimvol.m:211-212)
SET_VALUE_WARNING = ("supersampleMode is Set value but no designSupersampling field. "
                     "Recomputing old GLM result?")


@pytest.fixture(scope="module")
def ref():
    return reference("stimvol")


@pytest.fixture(scope="module")
def cases(ref):
    return {str(c.label): c for c in as_list(ref.cases)}


@pytest.fixture(scope="module")
def session(ref, tmp_path_factory):
    src = os.path.join(validation_dir(), "out", "stimvol", "session")
    if not os.path.isfile(os.path.join(src, "mrSession.mat")):
        pytest.skip("validation/out/stimvol not found (written by stimvol_check.m)")
    root = str(tmp_path_factory.mktemp("stimvol") / "session")
    shutil.copytree(src, root)
    return root


@pytest.fixture
def view(session, monkeypatch):
    monkeypatch.chdir(session)
    open_session(session)
    v = new_view()
    yield v
    mlr.reset()


# ----------------------------------------------------------------------------------------------
def _int(x) -> int:
    return int(round(float(np.ravel(np.asarray(x, dtype=float))[0])))


def _value(x):
    """A value of the script's records as the port takes it: a cell as a list (MATLAB's
    {2, 2}), anything else as it is."""
    return [_value(y) for y in as_cell_items(x)] if iscell(x) else x


def _set_links(v, links, own):
    """Every scan of every group unlinked, then the case's links: on group Raw ({scan, name or
    cell of names, ...}) and on scans of other groups themselves ({group name, scan, name, ...})
    -- as the script's setLinks."""
    for g in range(1, int(view_get(v, "numberOfGroups")) + 1):
        for s in range(1, int(view_get(v, "nScans", g)) + 1):
            view_set(v, "stimFileName", "", s, g)
    items = as_cell_items(links)
    for k in range(0, len(items), 2):
        name = items[k + 1]
        value = [str(x) for x in as_cell_items(name)] if iscell(name) else str(name)
        view_set(v, "stimFileName", value, _int(items[k]), 1)
    items = as_cell_items(own)
    for k in range(0, len(items), 3):
        view_set(v, "stimFileName", str(items[k + 2]), _int(items[k + 1]),
                 int(view_get(v, "groupNum", str(items[k]))))


def _set_aux(v, aux):
    """The case's auxParams ({scan, group name, paramName, value, ...}), as the script's setAux."""
    items = as_cell_items(aux)
    for k in range(0, len(items), 4):
        view_set(v, "auxParam", str(items[k + 2]), _value(items[k + 3]), _int(items[k]),
                 int(view_get(v, "groupNum", str(items[k + 1]))))


def _transcript(calls) -> list:
    """What the port printed, as MATLAB's command window shows it: disp lines as they are,
    warnings (mlr.warn: MATLAB's mrWarnDlg) as 'Warning: ...' (mrWarnDlg.m: disp(sprintf('Warning:
    %s', warnstr)))."""
    out = []
    for c in calls:
        if c.name == "disp":
            out.append(c.args[0])
        elif c.name == "warn":
            out.append(f"Warning: {c.args[0]}")
    return out


def _run(c, v, headless_ui, **keywords):
    """The case with the port: (what get_stimvol returned, the exception, the lines it printed,
    load_scan's lines, load_scan's d)."""
    _set_links(v, c.links, c.own)
    _set_aux(v, c.aux)
    g = int(view_get(v, "groupNum", str(c.group)))
    scan = _int(c.scan)
    view_set(v, "curGroup", g)
    view_set(v, "curScan", scan)
    out = err = d = None
    load_lines = []
    n0 = len(headless_ui.calls)
    try:
        if str(c.how) == "view":
            out = get_stimvol(None, c.var, v=v, scan=scan, group=g, **keywords)
        else:
            d = load_scan(v, scan, g, 0)
            load_lines = _transcript(headless_ui.calls[n0:])
            n0 = len(headless_ui.calls)
            out = get_stimvol(d.copy(deep=False), c.var, **keywords)
    except Exception as e:  # noqa: BLE001  (compared with MATLAB's error)
        err = e
    return out, err, _transcript(headless_ui.calls[n0:]), load_lines, d


#: MATLAB's desktop marks a warning()'s text in what evalc captures: '[\bWarning: ...]\b ' (his
#: run of 2026-12-06)
_WARNING_MARKUP = re.compile(r"^\[\x08(.*)\]\x08 ?$")


def _lines(text) -> list:
    lines = str(text).split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return [_WARNING_MARKUP.sub(r"\1", ln) for ln in lines]


def _vectors(cell) -> list:
    """A cell of vectors as lists; MATLAB's 0x0 [] (which the MAT reader gives as None, e.g. a
    condition no run of a concatenation has: cell(size(d.stimNames)), getStimvol.m:397) is []."""
    return [[] if x is None else np.ravel(np.asarray(x, dtype=float)).tolist()
            for x in as_cell_items(cell)]


def _names(cell) -> list:
    return [str(x) for x in as_cell_items(cell)]


def _same_out(out, c):
    """The port's d (or stimvol list, the view form) against what MATLAB's getStimvol returned."""
    m = c.out
    if str(c.how) == "view" and str(c.outClass) == "cell":
        assert _vectors(out) == _vectors(m.stimvol), c.label
        return
    assert _vectors(out.stimvol) == _vectors(m.stimvol), c.label
    if "stimNames" in m:
        assert _names(np.ravel(out.stimNames)) == _names(m.stimNames), c.label
    if "stimDurations" in m:
        assert _vectors(out.stimDurations) == _vectors(m.stimDurations), c.label
    for f in ("designSupersampling", "estimationSupersampling"):
        if f in m:
            assert float(out[f]) == float(np.ravel(m[f])[0]), (c.label, f)


def _matlab_entry(e):
    """One entry of the script's positions / d.stimfile records: '' (none), the file name
    ({name, type}), or a list of them (several)."""
    if isinstance(e, str):
        return e
    if not isinstance(e, MatStruct) and is_empty(e):
        return ""
    items = as_cell_items(e)
    if len(items) == 2 and all(isinstance(x, str) for x in items):
        return (items[0], items[1])
    return [_matlab_entry(x) for x in items]


def _port_entry(e):
    if e is None or (not isinstance(e, MatStruct) and is_empty(e)):
        return ""
    if isinstance(e, MatStruct):
        return (os.path.basename(str(e.filename)), str(e.filetype))
    return [_port_entry(x) for x in as_cell_items(e)]


def _same_stimfiles(c, v, d):
    """viewGet 'stimfile' with removeEmpties 0 (the positions) and loadScan's d.stimfile."""
    g = int(view_get(v, "groupNum", str(c.group)))
    scan = _int(c.scan)
    port = [_port_entry(e) for e in (view_get(v, "stimFile", scan, g, False) or [])]
    assert port == [_matlab_entry(e) for e in as_cell_items(c.positions)], c.label
    if d is not None and str(c.how) != "view":
        port = [_port_entry(e) for e in (d.stimfile or [])]
        assert port == [_matlab_entry(e) for e in as_cell_items(c.dStimfile)], c.label


def _matlab_ok(c):
    assert str(c.error) == "", f"MATLAB's case {c.label} failed: {c.error}\n{c.stackText}"


def _load_lines(lines) -> list:
    """Of loadScan's printout the line the port prints too: '(loadScan) Setting total junk
    frames for all scans to 0' (MATLAB's '(loadScan) Loading scan 1 from group: Raw slice=0 of
    2' -- mrDisp, loadScan.m:68-94 -- and '(loadScan) 3D sequence. TR is ...' the port does not
    print: docs/differences.md, GLM_v2 interrogators)."""
    return [ln for ln in lines if ln.startswith("(loadScan) Setting total junk frames")]


def _crashed(c, function, *words):
    assert str(c.error) != "", f"MATLAB's case {c.label} did not fail (code reading predicted it)"
    top = as_list(c.stack)[0] if not is_empty(c.stack) else None
    assert top is not None and function in str(top.name), (c.label, str(c.stackText))
    for w in words:
        assert w in str(c.error).lower(), f"{c.label}: MATLAB's error {c.error!r}"


# ----------------------------------------------------------------------------------------------
def test_the_script_ran_every_case(ref, cases):
    assert sorted(cases) == sorted(SAME + PORT_LINE + WARNING + SWITCHED + WARNED + ERRORS
                                   + CRASHES + OTHERS)
    assert str(ref.getStimvolFile).endswith("getStimvol.m")
    assert str(ref.prefs.verbose) == "No"
    # the stand-in, not mrTools' mrErrorDlg (which stops in keyboard): at the start, and in
    # every case after its newView (whose mlrPath can put mrTools above it)
    assert "standins" in str(ref.mrErrorDlgFile), str(ref.mrErrorDlgFile)
    for label, c in cases.items():
        assert "standins" in str(c.mrErrorDlgFile), (label, str(c.mrErrorDlgFile))
        assert str(c.get("deleteError", "")) == "", (label, str(c.deleteError))
    assert str(ref.get("unlinkError", "")) == "", str(ref.unlinkError)
    for f in ("average3Error", "concat2Error", "newScansError"):     # (the scans added in 2026-12)
        assert str(ref.get(f, "")) == "", (f, str(ref.get(f)))
    # the session as the cases need it: four runs of 18 frames concatenated, three averages
    # (of Raw 5-6, of Raw 1-2 with their 2 junk frames, of Raw 3 alone), the first two
    # concatenated (20 and 18 frames)
    assert [str(x) for x in as_cell_items(ref.groupNames)] == ["Raw", "Concatenation", "Averages"]
    assert np.ravel(ref.nScans).tolist() == [6.0, 2.0, 3.0]
    assert np.asarray(ref.concatInfo.runTransition, dtype=float).tolist() == \
        [[1, 18], [19, 36], [37, 54], [55, 72]]
    assert np.asarray(ref.concat2Info.runTransition, dtype=float).tolist() == [[1, 20], [21, 38]]
    assert np.ravel(ref.concat2Originals).tolist() == [1.0, 2.0]
    assert np.ravel(ref.average3Originals).tolist() == [3.0]
    assert np.ravel(ref.average3OriginalGroups).tolist() == [1.0]
    assert [float(np.ravel(x)[0]) for x in as_cell_items(ref.averageJunk)][:2] == [0.0, 2.0]


@pytest.mark.parametrize("label", SAME)
def test_the_same_as_matlab(cases, view, headless_ui, label):
    c = cases[label]
    _matlab_ok(c)
    out, err, lines, load_lines, d = _run(c, view, headless_ui)
    assert err is None, err
    assert lines == _lines(c.printed)
    assert _load_lines(load_lines) == _load_lines(_lines(c.loadPrinted))
    _same_out(out, c)
    _same_stimfiles(c, view, d)


def test_an_average_of_one_sequence(cases, view, headless_ui):
    """An average whose two stimfiles hold the same events: MATLAB's line ('No concatInfo found
    for multiple stimfiles') and the first stimfile's events, as MATLAB -- and the port's line
    saying the stimfiles were compared."""
    c = cases["averageSame"]
    _matlab_ok(c)
    out, err, lines, load_lines, d = _run(c, view, headless_ui)
    assert err is None, err
    assert _lines(c.printed) == ["(getStimvol) No concatInfo found for multiple stimfiles"]
    assert [ln for ln in lines if not AVERAGE_LINE.match(ln)] == _lines(c.printed)
    assert len(lines) == len(_lines(c.printed)) + 1 and AVERAGE_LINE.match(lines[-1])
    assert _load_lines(load_lines) == _load_lines(_lines(c.loadPrinted)) == \
        ["(loadScan) Setting total junk frames for all scans to 0"]
    _same_out(out, c)
    _same_stimfiles(c, view, d)


@pytest.mark.parametrize("label", WARNED)
def test_an_average_whose_stimfiles_differ(cases, view, headless_ui, label):
    """An average whose stimfiles hold different events: MATLAB's line ('No concatInfo found for
    multiple stimfiles') and the first stimfile's events, as MATLAB (getStimvol.m:383-386) -- and
    one port warning saying how the others differ (the user's decision of 2026-12-06: averaging
    is not refused, an average may serve another purpose)."""
    c = cases[label]
    _matlab_ok(c)
    n0 = len(headless_ui.warnings)
    out, err, lines, load_lines, d = _run(c, view, headless_ui)
    assert err is None, err
    port = [ln for ln in lines if ln.startswith("Warning: (getStimvol) This scan has no "
                                                 "concatInfo but ")]
    assert len(port) == 1                    # (mrWarnDlg's 'Warning: ...', the port's only line)
    assert [ln for ln in lines if ln not in port] == _lines(c.printed) == \
        ["(getStimvol) No concatInfo found for multiple stimfiles"]
    assert _load_lines(load_lines) == _load_lines(_lines(c.loadPrinted))
    _same_out(out, c)
    _same_stimfiles(c, view, d)
    warned = headless_ui.warnings[n0:]
    assert len(warned) == 1 and warned[0].startswith(
        "(getStimvol) This scan has no concatInfo but 2 stimfiles (afni1.mat, afni2.mat), and the "
        "events of afni2.mat are not those of afni1.mat ("), warned
    assert "): using afni1.mat's events, as MATLAB's getStimvol does." in warned[0]


def test_set_value_without_design_supersampling(cases, view, headless_ui):
    """'Set value' without designSupersampling: MATLAB's warning() (getStimvol.m:211-212), its
    text as lastwarn recorded it -- the port prints 'Warning: <the text>' --; the rest of the
    printout and the events as MATLAB's (the warning line compared too where evalc captured
    it)."""
    c = cases["evSetValueNoDesign"]
    _matlab_ok(c)
    assert str(c.lastWarning) == SET_VALUE_WARNING
    out, err, lines, load_lines, d = _run(c, view, headless_ui)
    assert err is None, err
    port_line = f"Warning: {SET_VALUE_WARNING}"
    assert port_line in lines
    printed = _lines(c.printed)
    if port_line in printed:
        assert lines == printed
    else:
        assert [ln for ln in lines if ln != port_line] == printed
    _same_out(out, c)
    _same_stimfiles(c, view, d)
    assert float(out.designSupersampling) == 1.0


@pytest.mark.parametrize("label", SWITCHED)
def test_matlab_true_reproduces_matlab(cases, view, headless_ui, label):
    c = cases[label]
    _matlab_ok(c)
    out, err, lines, _, d = _run(c, view, headless_ui, matlab=True)
    assert err is None, err
    assert lines == _lines(c.printed)
    _same_out(out, c)
    _same_stimfiles(c, view, d)


def test_what_the_default_gives_instead(cases, view, headless_ui):
    """The fixed defaults of the SWITCHED cases: refused, naming the run (or the stimfiles) --
    against MATLAB's misplaced events --, and 'Block' durations of each event's own."""
    def refusal(label):
        out, err, _, _, _ = _run(cases[label], view, headless_ui)
        assert isinstance(err, ValueError) and out is None, (label, err)
        return str(err)

    # MATLAB: run 1's events, ev3's in run 2, ev4's in run 3, none in run 4 (ev1's, ev3's and
    # ev4's events at the frames of runs 1-3 of concatEv)
    ev = cases["concatEv"].out
    missing = cases["concatMissing2"].out
    m_left = np.ravel(np.asarray(as_cell_items(missing.stimvol)[0], dtype=float))
    assert m_left.max() <= 54 < np.ravel(np.asarray(as_cell_items(ev.stimvol)[0], float)).max()
    for label in ("concatMissing2", "concatMissing2View"):
        text = refusal(label)
        assert text.startswith("(getStimvol) This scan is a concatenation of 4 runs, but 3 "
                               "stimfiles (ev1.mat, ev3.mat, ev4.mat) were found for it: run 2 "
                               "(Raw scan 2) has no stimfile."), text
        assert "stimvol = {}" in text
    text = refusal("concatMissing4")
    assert ": run 4 (Raw scan 4) has no stimfile." in text and \
        "Otherwise run 4 would have no events" in text
    text = refusal("evMoreDurations")
    assert text == "(getStimvol) evMore.mat: condition 1 has 2 event times but 3 durations", text
    text = refusal("concatOwnLink")
    assert text.startswith("(getStimvol) This scan is a concatenation of 4 runs, and it is "
                           "linked itself to 1 stimfile (ev1.mat), not its runs. MATLAB's "
                           "getStimvol reads it as run 1's"), text
    # MATLAB's concatOwnLink: run 1's events only, the later one removed with its line
    assert any(ln.startswith("(getStimvol) Removing 1 event(s) from concatenated scan 1:")
               for ln in _lines(cases["concatOwnLink"].printed))
    # 'Block' with junk frames (runs 1-4 have 2): every run's last block lasts to the run's
    # end here; MATLAB counts the run's end from the stimfile's samples, which still hold the
    # junk frames, so it ends 2 frames (times the design supersampling) early -- a negative
    # duration for an event in the run's last samples (concatEvBlock's -5)
    for label in ("evBlock", "concatEvBlock"):
        c = cases[label]
        out, err, _, _, d = _run(c, view, headless_ui)
        assert err is None, (label, err)
        ds = float(out.designSupersampling)
        if "concatInfo" in d and not is_empty(d.concatInfo):
            rt = np.atleast_2d(np.asarray(d.concatInfo.runTransition, dtype=float))
            ends = [((r0 - 1) * ds, (r1 - r0) * ds + 1) for r0, r1 in rt]
        else:
            ends = [(0.0, float(np.ravel(np.asarray(d.dim, dtype=float))[-1]) * ds)]
        onsets = np.concatenate([np.ravel(np.asarray(x, dtype=float)) for x in
                                 as_cell_items(out.stimvol)])
        durs = np.concatenate([np.ravel(np.asarray(x, dtype=float)) for x in
                               as_cell_items(out.stimDurations)])
        m_durs = np.concatenate([np.ravel(np.asarray(x, dtype=float)) for x in
                                 as_cell_items(c.out.stimDurations)])
        assert durs.min() >= 1, (label, durs.tolist())
        for offset, length in ends:
            inside = (onsets > offset) & (onsets <= offset + length)
            if not inside.any():
                continue
            last = np.flatnonzero(inside)[np.argmax(onsets[inside])]
            assert onsets[last] + durs[last] - 1 == offset + length, (label, offset)
        # every other event as MATLAB's
        assert np.array_equal(np.sort(onsets), np.sort(np.concatenate(
            [np.ravel(np.asarray(x, dtype=float)) for x in as_cell_items(c.out.stimvol)])))
    # 'Block' with a condition not in time order: each event its own duration here; MATLAB's
    # in sample order (evUnsorted: events at frames 7, 3, 11 of 18, the other condition's at 8)
    c = cases["evBlockUnsorted"]
    out, err, _, _, _ = _run(c, view, headless_ui)
    assert err is None, err
    assert _vectors(out.stimvol) == _vectors(c.out.stimvol) == [[5.0, 1.0, 9.0], [6.0]]
    assert _vectors(c.out.stimDurations) == [[4.0, 1.0, 8.0], [3.0]]
    # (the last block, at frame 9, to the run's end, 18: 10 frames -- MATLAB's run end counted
    #  from the stimfile's first sample, junk frames included, gave 8)
    assert _vectors(out.stimDurations) == [[1.0, 4.0, 10.0], [3.0]]


@pytest.mark.parametrize("label", ERRORS)
def test_matlabs_own_errors(cases, view, headless_ui, label):
    """mrErrorDlg's errors (the stand-in raises with its text): the port raises the same text,
    after the same printout."""
    c = cases[label]
    assert str(c.error) != "" and str(c.identifier) == "stimvol_check:mrErrorDlg", c.label
    out, err, lines, _, _ = _run(c, view, headless_ui)
    assert isinstance(err, ValueError) and str(err) == str(c.error), (str(err), str(c.error))
    assert lines == _lines(c.printed)


# ----------------------------------------------------------------------------------------------
# MATLAB's crashes
# ----------------------------------------------------------------------------------------------
def test_event_times_not_in_a_cell(cases, view, headless_ui):
    """mylog.stimtimes_s as a number vector: MATLAB's viewGetLoadStimFile indexes it with braces
    and stops (loadScan, in viewGet 'stimfile'); the port loads it and refuses it in getStimvol,
    saying what the file needs."""
    c = cases["evNumeric"]
    _crashed(c, "viewGetLoadStimFile")
    out, err, _, _, _ = _run(c, view, headless_ui)
    assert isinstance(err, ValueError) and str(err).startswith(
        "(getStimvol) evNumeric.mat: mylog.stimtimes_s is not a cell array."), err


def test_a_run_linked_to_two_stimfiles(cases, view, headless_ui):
    """Run 2 linked to two stimfiles: viewGet nests them in the run's entry (the positions show
    it), MATLAB's getStimvol stops at ``d.stimfile{i}.filetype`` of the cell (getStimvol.m:236);
    the port refuses, naming the run -- with matlab=True too."""
    c = cases["concatTwo"]
    _crashed(c, "getStimvol")
    assert [_matlab_entry(e) for e in as_cell_items(c.positions)][1] == \
        [("ev2.mat", "eventtimes"), ("ev3.mat", "eventtimes")]
    for matlab in (None, True):
        out, err, _, _, d = _run(c, view, headless_ui, matlab=matlab)
        assert isinstance(err, ValueError), err
        assert ": run 2 (Raw scan 2) has 2 (ev2.mat, ev3.mat)." in str(err), str(err)
        _same_stimfiles(c, view, d)


def test_an_average_with_junk_frames(cases, view, headless_ui):
    """An average of two runs with 2 junk frames each: its totalJunkedFrames is one number (the
    last run's), so MATLAB's junkFrames(i) fails at the second stimfile (getStimvol.m:350; loadScan
    makes zeros for every stimfile only when it is 0). The port takes the one total for every
    stimfile: afni1's events less 2 frames -- what MATLAB gives for afni1 on Raw scan 1."""
    c = cases["averageJunk"]
    _crashed(c, "getStimvol", "exceeds")
    out, err, lines, _, _ = _run(c, view, headless_ui)
    assert err is None, err
    assert _vectors(out.stimvol) == _vectors(cases["afniSingle"].out.stimvol)
    assert lines[0] == "(getStimvol) No concatInfo found for multiple stimfiles"
    assert AVERAGE_LINE.match(lines[-1])


def test_an_averaged_scan_linked_to_two_stimfiles(cases, view, headless_ui):
    """Raw 5 linked to two stimfiles inside the average: MATLAB stops at ``.filetype`` of the
    nested cell; the port refuses, naming the scan."""
    c = cases["averageTwo"]
    _crashed(c, "getStimvol")
    out, err, _, _, _ = _run(c, view, headless_ui)
    assert isinstance(err, ValueError), err
    assert str(err).startswith("(getStimvol) This scan was made from 2 scans, each of which needs "
                               "one stimfile, but Raw scan 5 has 2 (afni1.mat, afni2.mat). "
                               "MATLAB's getStimvol stops with an error here."), str(err)


def test_the_view_form_on_an_average(cases, view, headless_ui):
    """getStimvol(view) on an average of two runs without junk frames: the view form takes viewGet
    'totalJunkedFrames' -- one 0, without loadScan's zeros for every stimfile -- so MATLAB's
    junkFrames(i) fails at the second stimfile (getStimvol.m:350), before its 'No concatInfo
    found' (which, reached from a d, returns before ``d = d.stimvol``). The port takes the one
    total for every stimfile and returns the stimvols: the d form's (averageSame)."""
    c = cases["averageView"]
    _crashed(c, "getStimvol", "exceeds")
    out, err, lines, _, _ = _run(c, view, headless_ui)
    assert err is None and isinstance(out, list), (err, out)
    assert _vectors(out) == _vectors(cases["averageSame"].out.stimvol)
    assert lines[0] == "(getStimvol) No concatInfo found for multiple stimfiles"
    assert AVERAGE_LINE.match(lines[-1])


def test_block_with_a_negative_event_time(cases, view, headless_ui):
    """'Block' with an event time before the first volume (evNeg: -3 s, sample -1):
    stimMatrix(stimvol{iStim},iStim) cannot index it and MATLAB stops (getStimvol.m:322); the
    port leaves it out of the blocks and drops it with the junk frames -- the others' blocks as
    getStimvol.m:312-331 computes them (run length 18, Raw scan 1's frames after its junk)."""
    c = cases["evBlockNegative"]
    _crashed(c, "getStimvol")
    for matlab, last in ((None, 10.0), (True, 8.0)):
        out, err, _, _, _ = _run(c, view, headless_ui, matlab=matlab)
        assert err is None, err
        assert _vectors(out.stimvol) == [[3.0, 9.0], [6.0]]
        # (the last block, at frame 9, to the run's end, 18: 10 frames; MATLAB's run end is
        #  counted from the stimfile's first sample, junk frames included: 8 -- matlab=True)
        assert _vectors(out.stimDurations) == [[3.0, last], [3.0]]


def test_fewer_durations_than_event_times(cases, view, headless_ui):
    """A condition with three event times and two durations: MATLAB indexes the durations with
    the events' mask and stops (getStimvol.m:352); the port refuses, naming the file and the
    condition -- with matlab=True MATLAB's index error."""
    c = cases["evFewerDurations"]
    _crashed(c, "getStimvol")
    out, err, _, _, _ = _run(c, view, headless_ui)
    assert isinstance(err, ValueError) and str(err) == \
        "(getStimvol) evFewer.mat: condition 1 has 3 event times but 2 durations", err
    out, err, _, _, _ = _run(c, view, headless_ui, matlab=True)
    assert isinstance(err, IndexError) and "logical indices" in str(err), err


def test_a_concatenation_of_averages(cases, view, headless_ui):
    """Concatenation 2 of Averages 1 and 2: viewGet nests each average's stimfiles in its run's
    entry (the positions show it) and MATLAB's getStimvol stops at '.filetype' of the cell
    (getStimvol.m:236); the port refuses, naming the runs and the way out (a stimfile linked to
    each average itself) -- with matlab=True too. (pRF (v2) takes such a concatenation, as
    MATLAB's pRF does: tests/test_stimvol.py.)"""
    c = cases["concatAverages"]
    _crashed(c, "getStimvol")
    assert [_matlab_entry(e) for e in as_cell_items(c.positions)] == \
        [[("afni1.mat", "afni"), ("afni1.mat", "afni")], [("afni1.mat", "afni")] * 2]
    for matlab in (None, True):
        out, err, _, _, d = _run(c, view, headless_ui, matlab=matlab)
        assert isinstance(err, ValueError), err
        assert ": run 1 (Averages scan 1, an average of 2 scans) has 2 (afni1.mat, afni1.mat); " \
               "run 2 (Averages scan 2, an average of 2 scans) has 2 (afni1.mat, afni1.mat)." \
            in str(err), str(err)
        assert "Edit > Scan > Link Stimfile" in str(err)
        _same_stimfiles(c, view, d)


def test_a_scan_made_from_one_scan_linked_to_two(cases, view, headless_ui):
    """Averages scan 3 (the average of Raw 3 alone: one original, as a motion-compensated scan)
    with Raw 3 linked to two stimfiles: viewGet nests them in its one entry, MATLAB's getStimvol
    stops at '.filetype' of the cell; the port refuses, naming the scan they come from."""
    c = cases["oneOriginalTwo"]
    _crashed(c, "getStimvol")
    assert [_matlab_entry(e) for e in as_cell_items(c.positions)] == \
        [[("ev2.mat", "eventtimes"), ("ev3.mat", "eventtimes")]]
    for matlab in (None, True):
        out, err, _, _, d = _run(c, view, headless_ui, matlab=matlab)
        assert isinstance(err, ValueError), err
        assert str(err).startswith(
            "(getStimvol) This scan (Averages scan 3, made from Raw scan 3) takes its stimfile "
            "from Raw scan 3, which is linked to 2 (ev2.mat, ev3.mat); a scan needs one."), \
            str(err)
        _same_stimfiles(c, view, d)


# ----------------------------------------------------------------------------------------------
def test_an_unknown_stimfile_type(cases, view, headless_ui):
    """unknown.mat (none of mylog, stimts, myscreen, stimvol): MATLAB prints '(getStimvol)
    Unknown stimfile type: unknown' and returns no events, which an analysis then fits; the port
    refuses, its message beginning with MATLAB's line -- and with matlab=True does MATLAB's."""
    c = cases["unknownType"]
    _matlab_ok(c)
    assert _lines(c.printed) == ["(getStimvol) Unknown stimfile type: unknown"]
    assert _vectors(c.out.stimvol) == []
    out, err, _, _, d = _run(c, view, headless_ui)
    assert isinstance(err, ValueError) and \
        str(err).startswith("(getStimvol) Unknown stimfile type: unknown (unknown.mat"), err
    _same_stimfiles(c, view, d)
    out, err, lines, _, _ = _run(c, view, headless_ui, matlab=True)
    assert err is None and lines == _lines(c.printed)
    assert _vectors(out.stimvol) == _vectors(c.out.stimvol) == []


def test_known_values(cases):
    """Values the port's tests derive from getStimvol.m, as MATLAB recorded them: the design
    supersampling of ev1's onsets and durations (multiples of 0.25 s: 6), the half frame
    rounded up (0.75 s: frame 2, less 2 junk frames: dropped), an event past the run's end; and
    MATLAB's run length in samples, ``diff(runTransition(i,:))*designSupersampling+1`` (kept):
    ev3's event at 29 s is in run 3's last frame (kept with one sample per frame), its sample
    105 of 108 past that run length (103), so it is removed with 6 samples per frame. And
    volTrigRatio 2: AFNI volumes v -> 2v-1 (getStimvol.m:302), not event times; the
    concatenation's own volTrigRatio for run 1 only, 'missing entry' for runs 2-4; a run's that
    is a cell, 'not a scalar' (getStimvol.m:291-310)."""
    c = cases["evAutoFromFile"]
    assert float(np.ravel(c.out.designSupersampling)[0]) == 6.0
    single = cases["evSingle"]
    assert _vectors(single.out.stimvol)[0] == [2.0, 6.0, 10.0]
    assert "(getStimvol) Removing 1 event(s) from scan since they happen after the last volume " \
           "of the scan " in _lines(single.printed)
    assert 36.0 + 18.0 in _vectors(cases["concatEv"].out.stimvol)[1]
    # (concatInfo.filename: the run's file name without its extension, concatTSeries.m:359/405)
    assert "(getStimvol) Removing 1 event(s) from concatenated scan 3:run03 since they happen " \
           "after the last volume (103) of the scan " in _lines(cases["concatEvAuto"].printed)
    # afni1 on Raw 1: volumes 4 9 12 15 | 6 10 17, less 2 junk frames; with volTrigRatio 2:
    # 2v-1 = 7 17 23 29 | 11 19 33, less 2, those past 18 frames removed
    assert _vectors(cases["afniSingle"].out.stimvol) == [[2.0, 7.0, 10.0, 13.0], [4.0, 8.0, 15.0]]
    assert _vectors(cases["afniVolTrig"].out.stimvol) == [[5.0, 15.0], [9.0, 17.0]]
    assert _vectors(cases["evVolTrig"].out.stimvol) == _vectors(single.out.stimvol)
    missing = _lines(cases["concatVolTrigMissing"].printed)
    for run in (2, 3, 4):
        assert f"(getStimvol) !!! volTrigRatio missing entry for component scan: {run}. " \
               "Ignoring" in missing
    assert "(getStimvol) !!! volTrigRatio is not a scalar for component scan: 1. Ignoring" in \
        _lines(cases["concatVolTrigCell"].printed)
    # getStimvol.m:181: 2.25 s at 1.5 s per frame -> 1.5*0.75 = 1.125 s, one frame
    assert "(getStimvol) Stim duration that are not multiple of the frame period are not " \
           "supported for mgl or afni files, rounding stimDuration to 1.125000 sec" in \
        _lines(cases["afniAutoSetValue"].printed)
    assert "Warning: (getStimvol) Design super-sampling changed to 6" in \
        _lines(cases["evAutoDesignChanged"].printed)
    # a stimfile linked to the average itself: read instead of its scans' (no 'No concatInfo')
    own = cases["averageOwnLink"]
    assert _lines(own.printed) == [] and \
        [_matlab_entry(e) for e in as_cell_items(own.positions)] == [("afni1.mat", "afni")]
