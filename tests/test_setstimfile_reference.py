"""setStimfile, groupInfo's printout and scanInfo's dialog rows against MATLAB's own
(validation/setstimfile_check.m, the suite 'setstimfile' of tests/_reference.py): the port's text
and saved links where its behaviour is MATLAB's, and -- where the port fixes one of MATLAB's traps
(docs/differences.md "setStimfile: linking stimfiles to scans") -- what MATLAB did, as the code
reading predicts it, next to what the port does; Edit > Scan > Info's rows (edit/info.py
scan_info_fields) against scanInfo's own (part C).

Needs validation/reference_setstimfile.mat and the synthetic sessions the script ran on,
validation/out/setstimfile/ (session/: four runs made a session by MATLAB's mrInit, its
mrSession.mat as mrInit made it, Etc empty; stimfiles/: every file a case puts into Etc;
scaninfo/: part C's session). Each case runs on a copy of that session in tmp_path, with the
case's files in Etc and its links set first, as the script did; MATLAB's printout is compared line
by line with the port's, the port's prompts printed with their answers (the script's stand-in for
input prints them so), the session folder's path replaced, and three kinds of MATLAB lines that
depend on the machine left out: saveSession's 'Warning: overwriting mrSession.mat' (verbose
'Yes'), mlrPath's and mrGlobals' first-time messages. The port's own help lines (after MATLAB's
three, before the question: how many numbers, -1, the guesses by order, a stimfile 00) are left
out of its own, and so are its volume flags (port only, 2026-12-06: after a listing, a line per
scan whose stimfile counted another number of volumes than the scan has -- recognised by their
exact form, VOLUME_FLAG, by _without_volume_flags; the flags themselves are checked where the
port's behaviour is MATLAB's). No case's stimfile has at most a tenth of its scan's volumes, so
the port's guesses by order, which skip such a stimfile, are MATLAB's in every case."""

import os
import re
import shutil

import numpy as np
import pytest

from _reference import reference, validation_dir
from mrpytools.core.mlr import mlr, open_session
from mrpytools.core.view import delete_view, new_view, view_set
from mrpytools.edit import setstimfile as SS
from mrpytools.edit.info import group_info_lines, scan_info_fields
from mrpytools.io.matfile import as_list
from mrpytools.mlab import as_cell_items

pytestmark = pytest.mark.matlab_reference("setstimfile")


def _out() -> str:
    """validation/out/setstimfile (the folder of _reference.py's validation directory)."""
    return os.path.join(validation_dir(), "out", "setstimfile")


S1, S2, S3 = "261204_stim01.mat", "261204_stim02.mat", "261204_stim03.mat"
BASE = [S1, S2, S3, "not_a_stimfile.mat", "readme.txt"]
SAVING = "(setStimfile) Saving stimfile association"
LABELS = ["accept", "change", "existing", "existingNoExt", "otherLinks", "enter", "typo",
          "unknown", "short", "long", "forms", "yes", "quit", "nomyscreenAfter",
          "nomyscreenFirst", "unreadable", "prefix1", "prefix7", "duplicate", "duplicateKeeps",
          "noStimfiles", "noSession"]
#: the cases in which the port behaves as MATLAB: the same printout, the same links
#: (existingNoExt left on 2026-12-05: its scan 2, linked to other_file.mat, keeps that link)
SAME = ["accept", "change", "existing", "forms", "quit", "noStimfiles", "noSession"]


@pytest.fixture(scope="module")
def ref():
    return reference("setstimfile")


@pytest.fixture(scope="module")
def cases(ref):
    return {str(c.label): c for c in as_list(ref.cases)}


@pytest.fixture(autouse=True)
def _closed():
    yield
    mlr.reset()


def _texts(x) -> list:
    """A MATLAB cell of char as a list of str ('' for an empty element; [] for an empty cell)."""
    if x is None or (isinstance(x, np.ndarray) and x.dtype != object and x.size == 0):
        return []
    return [v if isinstance(v, str) else "" for v in as_cell_items(x)]


def _lines(text, home_matlab="", home_port="") -> list:
    """MATLAB's printout as lines: the session folder's path made the port's, the machine-
    dependent lines left out (module docstring)."""
    text = str(text)
    if home_matlab:
        text = text.replace(home_matlab, home_port)
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return [line for line in lines if line != "Warning: overwriting mrSession.mat"
            and not line.startswith(("(mlrPath) ", "(mrGlobals) "))]


def _session(tmp_path, name, etc_files=(), start=()):
    """A copy of the script's session: its mrSession.mat as mrInit made it, ``etc_files`` of
    stimfiles/ in Etc, the scans linked to ``start`` first (viewSet stimFileName, as the
    script)."""
    src = os.path.join(_out(), "session")
    if not os.path.isfile(os.path.join(src, "mrSession.mat")):
        pytest.skip("validation/out/setstimfile not found (written by setstimfile_check.m)")
    root = str(tmp_path / name)
    shutil.copytree(src, root)
    etc = os.path.join(root, "Etc")
    os.makedirs(etc, exist_ok=True)
    for f in os.listdir(etc):
        os.remove(os.path.join(etc, f))
    for f in etc_files:
        shutil.copyfile(os.path.join(_out(), "stimfiles", f), os.path.join(etc, f))
    if any(start):
        open_session(root)
        v = new_view()
        for s, name_ in enumerate(start, 1):
            view_set(v, "stimFileName", name_, s, 1)
        delete_view(v)
    return root


def _case_session(tmp_path, c):
    return _session(tmp_path, str(c.label), _texts(c.etc), _texts(c.start))


def _without_port_help(lines) -> list:
    """The transcript without the port's own help lines: those after MATLAB's three, before the
    question."""
    out, skipping = [], False
    for line in lines:
        if skipping and line.startswith(SS.PROMPT):
            skipping = False
        if not skipping:
            out.append(line)
        if line == SS.HELP_LINES[-1]:
            skipping = True
    return out


#: the port's volume flag (port only, 2026-12-06; docs/differences.md "setStimfile"): the line
#: after a listing for a scan whose stimfile counted another number of volumes than the scan
#: has -- these forms exactly (edit/setstimfile.py FEWER_LINE, MORE_LINE; PULSES_LINE for a scan
#: with totalJunkedFrames or a volTrigRatio, mgl's ignored pulses after it; and the line for a
#: stimfile not compared), which no line of MATLAB's has
#: (test_no_matlab_line_has_the_volume_flags_form)
VOLUME_FLAG = re.compile(r"Scan \d+ has \S+ volumes?, junk frames included(?:, .*)?(?:, but|: its "
                         r"stimfile should count \S+ volume pulses, but) \S+ counted \S+ "
                         r"\((?:a stopped run, missed volume pulses|extra volume pulses) or "
                         r"another run's stimfile\?\)(?: -- mgl ignored .*)?"
                         r"|Scan \d+: the \S+ volume pulses \S+ counted are not compared with "
                         r"the scan, as .*")


def _without_volume_flags(lines) -> list:
    """The transcript without the port's volume flags (:data:`VOLUME_FLAG`), every other line as
    it is."""
    return [line for line in lines if not VOLUME_FLAG.fullmatch(line)]


def _volume_flags(lines) -> list:
    """The port's volume flags of a transcript, in order."""
    return [line for line in lines if VOLUME_FLAG.fullmatch(line)]


def _flag(scan, name, frames, volumes) -> str:
    """The volume flag of scan ``scan`` (``frames`` volumes) and its stimfile ``name``
    (``volumes`` counted), written out."""
    why = ("a stopped run, missed volume pulses" if volumes < frames else "extra volume pulses")
    return (f"Scan {scan} has {frames} volumes, junk frames included, but {name} counted "
            f"{volumes} ({why} or another run's stimfile?)")


def _run_with_flags(root, answers):
    """set_stimfile with ``answers``: (its result, its transcript as lines -- each prompt with
    its answer, the port's own help lines and volume flags left out --, the answers left, the
    volume flags left out)."""
    lines, left = [], list(answers)

    def ask(prompt):
        answer = left.pop(0)
        lines.append(prompt + answer)
        return answer

    def out(text):
        lines.extend(str(text).split("\n"))
    result = SS.set_stimfile(root, ask=ask, out=out)
    lines = _without_port_help(lines)
    return result, _without_volume_flags(lines), left, _volume_flags(lines)


def _run(root, answers):
    """:func:`_run_with_flags` without the flags: (result, transcript, answers left)."""
    result, lines, left, _ = _run_with_flags(root, answers)
    return result, lines, left


def _matlab(c, root):
    return _lines(c.printed, str(c.homeDir), root)


def _links(root):
    from test_setstimfile import links
    return links(root)


def _asked(c) -> int:
    """How many answers MATLAB's setStimfile asked for (a MATLAB double)."""
    return int(np.ravel(np.asarray(c.asked, dtype=float))[0])


def _no_error(c):
    assert str(c.error) == "", f"MATLAB's case {c.label} failed: {c.error}\n{c.stackText}"


# ----------------------------------------------------------------------------------------------
def test_the_script_ran_every_case_with_its_stand_in(ref, cases):
    """Every case of the script, none skipped for want of the stand-in for input, none that
    asked once more than scripted; MATLAB's setStimfile and groupInfo files recorded."""
    assert list(cases) == LABELS
    for c in cases.values():
        assert str(c.identifier) not in ("setstimfile_check:noStandIn",
                                         "setstimfile_check:noAnswer"), \
            f"{c.label}: {c.error}"
    assert str(ref.setStimfileFile).endswith("setStimfile.m")
    assert str(ref.groupInfoFile).endswith("groupInfo.m")


def test_group_info_matches_matlab(ref, tmp_path):
    a = ref.groupInfo
    assert str(a.error) == "", f"{a.error}\n{a.stackText}"
    root = _session(tmp_path, "groupinfo", BASE)
    open_session(root)
    v = new_view()
    home = str(a.homeDir)
    for field, args in (("raw", ("Raw",)), ("rawVerbose", ("Raw", 1)), ("byNumber", (1,)),
                        ("noGroup", ("NoSuchGroup",)), ("badNumber", (5,))):
        r = a[field]
        assert str(r.error) == "", f"{field}: {r.error}"
        assert group_info_lines(v, *args) == _lines(r.printed, home, root), field
    delete_view(v)
    root = _session(tmp_path, "groupinfo_linked", BASE, [S1, S2, "", S3])
    open_session(root)
    v = new_view()
    for field, args in (("linkedRaw", ("Raw",)), ("linkedVerbose", ("Raw", 1))):
        r = a[field]
        assert str(r.error) == "", f"{field}: {r.error}"
        lines = group_info_lines(v, *args)
        assert lines == _lines(r.printed, home, root), field
        assert sum(line.startswith("   StimFilename: ") for line in lines) == 3


#: the volume flags the port prints in the cases of SAME (port only: left out of the comparison
#: with MATLAB's printout, and checked here): (scan, stimfile, the scan's totalFrames, the
#: stimfile's count), in the order printed -- the session's scans have 10, 12, 8 and 6 frames,
#: stimfiles 1-3 counted 10, 12 and 8 (scans 1-3's: the start, [1 2 3 0], gets none)
FLAGS = {
    "change": [(1, S2, 10, 12), (2, S1, 12, 10), (4, S3, 6, 8)],                # [2 1 0 3]
    "existing": [(1, S2, 10, 12), (2, S1, 12, 10), (4, S3, 6, 8),               # the links
                 (1, S3, 10, 8), (2, S3, 12, 8), (4, S3, 6, 8)],                # [3 3 3 3]
    "forms": [(2, S1, 12, 10), (3, S2, 8, 12), (4, S3, 6, 8),                   # [0 1:3]
              (1, S3, 10, 8), (3, S1, 8, 10),                                   # 3,2,1,0
              (4, S3, 6, 8)],                                                   # 1 2 0 3
    "quit": [(1, S2, 10, 12), (2, S1, 12, 10), (4, S3, 6, 8)]}                  # [2 1 0 3]


@pytest.mark.parametrize("label", SAME)
def test_the_same_text_and_links_as_matlab(cases, tmp_path, label):
    """Where the port's behaviour is MATLAB's -- the start accepted, an array and y, the start
    from existing links, MATLAB's forms of an array, q, no stimfile, no mrSession.mat -- its
    printout and the links it saves are MATLAB's; its volume flags, left out of the comparison,
    are those of FLAGS."""
    c = cases[label]
    _no_error(c)
    answers = _texts(c.answers)
    if label == "noSession":
        root = str(tmp_path / "empty")
        os.makedirs(root)
    else:
        root = _case_session(tmp_path, c)
    result, lines, left, flags = _run_with_flags(root, answers)
    assert left == [] and _asked(c) == len(answers)
    assert lines == _matlab(c, root)
    assert flags == [_flag(*f) for f in FLAGS.get(label, [])]
    if label != "noSession":
        assert _links(root) == _texts(c.links)
        assert (result is None) == (SAVING not in lines)


def test_no_matlab_line_has_the_volume_flags_form(cases):
    """_without_volume_flags removes the port's flags only: no line MATLAB printed in any case
    has their form, and both of the port's forms (edit/setstimfile.py FEWER_LINE, MORE_LINE)
    have it."""
    for c in cases.values():
        assert _volume_flags(_lines(c.printed)) == [], c.label
    for form in (SS.FEWER_LINE, SS.MORE_LINE):
        line = form.format(scan=3, frames="128 volumes", name="261211_stim03.mat", volumes="9")
        assert VOLUME_FLAG.fullmatch(line) and _without_volume_flags(["x", line]) == ["x"]
    line = SS.PULSES_LINE.format(scan=3, frames="96 volumes", how="plus 4 discarded before "
                                 "(totalJunkedFrames)", pulses="100", name="261211_stim03.mat",
                                 volumes="9", why=SS.FEWER_WHY)
    assert VOLUME_FLAG.fullmatch(line) and VOLUME_FLAG.fullmatch(
        line + " -- mgl ignored the run's first 2 volume pulses (ignoreInitialVols) and did not "
        "count them")
    assert _flag(3, S1, 128, 9) == SS.FEWER_LINE.format(scan=3, frames="128 volumes", name=S1,
                                                        volumes="9")
    assert _flag(1, S2, 10, 12) == SS.MORE_LINE.format(scan=1, frames="10 volumes", name=S2,
                                                       volumes="12")


def test_enter_matlab_saves_what_it_shows_the_port_asks_again(cases, tmp_path):
    c = cases["enter"]
    _no_error(c)
    root = _case_session(tmp_path, c)
    result, lines, _ = _run(root, ["", "y"])
    m = _matlab(c, root)
    i = m.index(SS.PROMPT)
    assert lines[:i + 1] == m[:i + 1] and m[i + 1:] == [SAVING]          # MATLAB saved
    assert lines[i + 1] == f"(setStimfile) Nothing entered. {SS.UNCHANGED}"
    assert _texts(c.links) == [S1, S2, S3, ""] == result               # (the port after y)


def _unlinked(lines, names):
    """Whether ``lines`` are the listing of ``names`` with no scan linked."""
    return [line.split(" ")[0] for line in lines] == list(names) and \
        not any("->" in line for line in lines)


@pytest.mark.parametrize("label, answer, message", [
    ("typo", "2 1 0 3x", '(setStimfile) "2 1 0 3x" is not an array of numbers. ' + SS.UNCHANGED),
    ("unknown", "[7 1 2 3]", "(setStimfile) No stimfile has number 7 (the stimfiles' numbers: "
                             "1 2 3). " + SS.UNCHANGED),
    ("short", "[1 2]", "(setStimfile) 2 numbers for the 4 scans of group Raw (give one number "
                       "for each scan, 0 for none). " + SS.UNCHANGED),
    ("long", "[1 2 3 1 2]", "(setStimfile) 5 numbers for the 4 scans of group Raw (give one "
                            "number for each scan, 0 for none). " + SS.UNCHANGED)])
def test_answers_matlab_takes_and_the_port_refuses(cases, tmp_path, label, answer, message):
    """A typo: MATLAB's str2num gives [] -- every scan unlinked, saved by y; a number no stimfile
    has: that scan unlinked without a word; too short: the scans past its end unlinked; too
    long: the extra numbers listed. The port refuses each, keeps the start, and y saves that."""
    c = cases[label]
    _no_error(c)
    root = _case_session(tmp_path, c)
    result, lines, _ = _run(root, [answer, "y"])
    m = _matlab(c, root)
    i = m.index(SS.PROMPT + answer)
    assert lines[:i + 1] == m[:i + 1]
    assert lines[i + 1] == message and result == [S1, S2, S3, ""] == _links(root)
    assert m[-2:] == [SS.PROMPT + "y", SAVING]
    matlab_links = {"typo": ["", "", "", ""], "unknown": ["", S1, S2, S3],
                    "short": [S1, S2, "", ""], "long": [S1, S2, S3, S1]}[label]
    assert _texts(c.links) == matlab_links
    shown = m[i + 1:i + 4]
    if label == "typo":
        assert _unlinked(shown, [S1, S2, S3])
    if label == "long":
        assert shown[0].startswith(f"{S1}->1 4 ") and shown[1].startswith(f"{S2}->2 5 ")


def test_y_in_capitals_matlab_unlinks_every_scan(cases, tmp_path):
    """'Y': MATLAB's str2num('Y') is [] -- every scan unlinked --, then 'yes' (it holds a 'y')
    saves that; the port saves the start at 'Y'."""
    c = cases["yes"]
    _no_error(c)
    root = _case_session(tmp_path, c)
    result, lines, left = _run(root, ["Y", "yes"])
    m = _matlab(c, root)
    i = m.index(SS.PROMPT + "Y")
    assert lines[:i + 1] == m[:i + 1] and lines[i + 1:] == [SAVING] and left == ["yes"]
    assert _unlinked(m[i + 1:i + 4], [S1, S2, S3]) and m[-2:] == [SS.PROMPT + "yes", SAVING]
    assert _texts(c.links) == ["", "", "", ""] and result == [S1, S2, S3, ""]


def test_a_stimfile_without_myscreen_after_the_others(cases, tmp_path):
    """MATLAB lists 261204_stim08.mat (no myscreen) with the times of the file before it
    (261204_stim03.mat's: load kept the variable); the port with a note. The rest, and the
    links saved, as MATLAB's."""
    c = cases["nomyscreenAfter"]
    _no_error(c)
    root = _case_session(tmp_path, c)
    result, lines, _ = _run(root, ["y"])
    m = _matlab(c, root)
    stale = "261204_stim08.mat->4 Time: 04-Dec-2026 10:02:00 Numvols: 8 Scan: 6 "
    noted = "261204_stim08.mat->4 (no myscreen variable: not an mgl stimfile) Scan: 6 "
    assert stale in m and noted in lines
    assert [stale if line == noted else line for line in lines] == m
    assert result == [S1, S2, S3, "261204_stim08.mat"] == _texts(c.links)


@pytest.mark.parametrize("label, linked", [
    ("nomyscreenFirst", ["261203_stim09.mat", S1, S2, S3]),
    ("unreadable", [S1, S2, S3, "261204_stim07.mat"]),
    ("prefix1", [S1, S2, S3, "x261204_stim05.mat"])])
def test_matlab_stops_where_the_port_lists(cases, tmp_path, label, linked):
    """A stimfile without myscreen first in Etc, or one that is no MAT-file: MATLAB's
    listStimfiles errors after groupInfo; a name with a 1-character prefix: getStimFiles'
    str2num(name(12:13)) errors before anything is printed. Nothing saved; the port lists each
    and saves."""
    c = cases[label]
    assert str(c.error) != "" and _asked(c) == 0
    assert _texts(c.links) == ["", "", "", ""]
    root = _case_session(tmp_path, c)
    result, lines, _ = _run(root, ["y"])
    m = _matlab(c, root)
    assert lines[:len(m)] == m and result == linked == _links(root)
    assert (m == []) == (label == "prefix1")


def test_a_prefix_of_seven_characters_matlab_misnumbers(cases, tmp_path):
    """'subj01_261204_stim03.mat': MATLAB's number is 4 (name(12:13), the date's digits), so the
    3 typed for scan 1 names no stimfile and MATLAB unlinks the scan; the port's number is 3. The
    first listing (by order) is the same."""
    c = cases["prefix7"]
    _no_error(c)
    root = _case_session(tmp_path, c)
    result, lines, _ = _run(root, ["[3 1 2 0]", "y"])
    m = _matlab(c, root)
    i = m.index(SS.PROMPT + "[3 1 2 0]")
    assert lines[:i + 1] == m[:i + 1]
    assert "subj01_261204_stim03.mat Time: 04-Dec-2026 10:02:00 Numvols: 8 " in m[i + 1:]
    assert "subj01_261204_stim03.mat->1 Time: 04-Dec-2026 10:02:00 Numvols: 8 Scan: 10 " in \
        lines[i + 1:]
    assert _texts(c.links) == ["", S1, S2, ""]
    assert result == ["subj01_261204_stim03.mat", S1, S2, ""] == _links(root)


def _stack_names(c) -> list:
    """The functions of a recorded error's stack, innermost first."""
    return [line.split(":")[0] for line in str(c.stackText).splitlines() if line]


def test_two_stimfiles_with_one_number(cases, tmp_path):
    """261204_stim01.mat and 261205_stim01.mat, the start accepted: MATLAB lists both with the
    scans of either (1 and 3). Its save passes both names to viewSet (setStimfile.m:88-92), whose
    getScanAndGroup reads the second name as the scan and the scan number as the group
    (viewSet.m:2702-2716): scan 1 (a group number that exists) keeps its old link -- none here --,
    scan 2 is linked and saved (viewSet.m:372), and at scan 3 viewGet(view,'nscans',3) indexes a
    group that does not exist (viewSet.m:363): 'Index exceeds the number of array elements', the
    scans after it never set -- what the code reading predicts; this test checks it against the
    run. The port lists each file with its own scan and links them."""
    c = cases["duplicate"]
    root = _case_session(tmp_path, c)
    result, lines, _ = _run(root, ["y"])
    m = _matlab(c, root)
    assert any(line.startswith(f"{S1}->1 3 ") for line in m)
    assert any(line.startswith("261205_stim01.mat->1 3 ") for line in m)
    assert SAVING in m
    assert "Index exceeds the number of array elements" in str(c.error), \
        f"MATLAB's run: error {c.error!r}, links {_texts(c.links)}"
    names = _stack_names(c)
    assert "viewSet" in names and "setStimfile" in names[names.index("viewSet"):], names
    assert _texts(c.links) == ["", S2, "", ""], _texts(c.links)
    assert any(line.startswith(f"{S1}->1 Time: ") for line in lines)
    assert any(line.startswith("261205_stim01.mat->3 Time: ") for line in lines)
    assert result == [S1, S2, "261205_stim01.mat", ""] == _links(root)


def test_two_stimfiles_with_one_number_matlab_keeps_the_old_link(cases, tmp_path):
    """Scan 1 linked to 261204_stim02.mat, '[1 2 0 0]' typed (1: the number 261204_stim01.mat and
    261205_stim01.mat share): MATLAB lists scan 3 (by order: number 1) under both files, then
    scan 1 under both; its save hands viewSet both names for scan 1, a group number that exists,
    so scan 1 keeps 261204_stim02.mat without a word (code reading; checked against the run). The
    port lists scan 3 under 261205_stim01.mat only, refuses the answer as ambiguous, and y saves
    its start."""
    c = cases["duplicateKeeps"]
    _no_error(c)
    root = _case_session(tmp_path, c)
    result, lines, _ = _run(root, ["[1 2 0 0]", "y"])
    m = _matlab(c, root)
    n = m.index(next(line for line in m if line.startswith(S1)))
    assert lines[:n] == m[:n]                                   # (groupInfo's lines)
    assert m[n].startswith(f"{S1}->3 Time: ") and m[n + 2].startswith("261205_stim01.mat->3 ")
    assert lines[n].startswith(f"{S1} Time: ") and lines[n + 2].startswith("261205_stim01.mat->3 ")
    assert m[n + 1].startswith(f"{S2}->1 2 ") and lines[n + 1].startswith(f"{S2}->1 2 ")
    i = m.index(SS.PROMPT + "[1 2 0 0]")
    assert m[i + 1].startswith(f"{S1}->1 Time: ") and m[i + 3].startswith("261205_stim01.mat->1 ")
    assert m[-2:] == [SS.PROMPT + "y", SAVING]
    assert _texts(c.links) == [S2, S2, "", ""], _texts(c.links)
    j = lines.index(SS.PROMPT + "[1 2 0 0]")
    assert lines[j + 1].startswith("(setStimfile) Stimfile number 1 is ambiguous: "
                                   f"{S1} and 261205_stim01.mat have it")
    assert result == [S2, S2, "261205_stim01.mat", ""] == _links(root)


#: the links the 'otherLinks' case sets first: a stimfile in a folder of Etc, none, a full path,
#: an event-times file
OTHER = ["sub/261204_stim01.mat", "", "/elsewhere/Etc/261204_stim03.mat", "events_run04.mat"]


@pytest.mark.parametrize("label, matlab_links, port_links", [
    ("existingNoExt", [S2, S2, S3, ""], [S2, "other_file.mat", S3, ""]),
    ("otherLinks", [S1, S2, S3, ""], [OTHER[0], S2, OTHER[2], OTHER[3]])])
def test_links_that_are_no_listed_stimfile(cases, tmp_path, label, matlab_links, port_links):
    """A link that is no mgl stimfile listed in Etc: MATLAB's start gives the scan the
    scanNum-th stimfile or none, and for a link in a folder or with a full path the top-level
    file of the same name (it compares the last path component), and y saves that -- the link
    replaced or removed (code reading; checked against the run). The port keeps each such link
    and says so in its listing; groupInfo's lines are MATLAB's -- but for a full path, which
    viewGet stimFileName prefixes with Etc in MATLAB (fullfile) and not in the port
    (core/viewget_session.py: os.path.join), both shown here."""
    c = cases[label]
    _no_error(c)
    root = _case_session(tmp_path, c)
    result, lines, _ = _run(root, ["y"])
    m = _matlab(c, root)
    assert _texts(c.links) == matlab_links, _texts(c.links)
    assert result == port_links == _links(root)
    n = m.index(next(line for line in m if line.startswith("261204_stim01.mat")))
    full = [k for k, line in enumerate(m[:n]) if line.endswith("/elsewhere/Etc/261204_stim03.mat")]
    assert [x for k, x in enumerate(lines[:n]) if k not in full] == \
        [x for k, x in enumerate(m[:n]) if k not in full]
    for k in full:
        print(f"MATLAB: {m[k]!r}\nport:   {lines[k]!r}")
    keeps = [f"Scan {s} keeps its link {link} (not an mgl stimfile listed above)"
             for s, (link, kept) in enumerate(zip(port_links, matlab_links), 1)
             if link != kept and link]
    assert keeps and all(k in lines for k in keeps)
    assert not any(" keeps its link" in line for line in m)


# ----------------------------------------------------------------------------------------------
# C. scanInfo's dialog rows (Edit > Scan > Info)
# ----------------------------------------------------------------------------------------------
def _matlab_value(x):
    """A value of MATLAB's paramInfo as the port's rows hold it: '' for [], a char matrix's rows
    joined with newlines, numbers as a float array."""
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    a = np.asarray(x)
    if a.dtype.kind == "U":
        return "\n".join("".join(row) for row in a.reshape(a.shape[0], -1).tolist())
    return a.astype(float)


def _same_value(port, matlab) -> bool:
    m = _matlab_value(matlab)
    if isinstance(m, str):
        return (port if port is not None else "") == m
    if isinstance(port, str):
        return False
    p = np.asarray(port, dtype=float)
    return p.size == m.size and np.allclose(p.ravel(), m.ravel(), equal_nan=True)


def test_scan_info_matches_matlab(ref, tmp_path):
    """Every scan of part C's session -- Raw scans with none, one and five stimfiles, a
    motion-compensated scan whose stimfile comes through its original and whose mat file holds
    params, a concatenation-like scan of two --: the port's rows (names, values, options, help
    texts, in order) are those of MATLAB's scanInfo(scanNum,groupNum) (its paramInfo)."""
    c = ref.scanInfo
    assert str(c.error) == "", f"{c.error}\n{c.stackText}"
    src = os.path.join(_out(), "scaninfo")
    if not os.path.isfile(os.path.join(src, "mrSession.mat")):
        pytest.skip("validation/out/setstimfile/scaninfo not found (setstimfile_check.m part C)")
    root = str(tmp_path / "scaninfo")
    shutil.copytree(src, root)
    open_session(root)
    v = new_view()
    recorded = as_list(c.scans)
    assert [(int(r.group), int(r.scan)) for r in recorded] == \
        [(1, 1), (1, 2), (1, 3), (1, 4), (2, 1), (2, 2)]
    shown = set()
    for r in recorded:
        assert str(r.error) == "", f"scan {r.scan} of group {r.group}: {r.error}\n{r.stackText}"
        want = [as_cell_items(row) for row in as_cell_items(r.retval.paramInfo)]
        got = scan_info_fields(v, int(r.scan), int(r.group))
        where = f"scan {int(r.scan)} of group {int(r.group)}"
        assert [g[0] for g in got] == [str(w[0]) for w in want], where
        for g, w in zip(got, want):
            assert g[2:] == [str(x) for x in w[2:]], (where, g[0])
            assert _same_value(g[1], w[1]), (where, g[0], g[1], w[1])
            shown.add(g[0])
    assert {"stimFilenames1", "stimFilenames1to4", "stimFilenames5", "stimFilenames1to2",
            "Original1", "Original2", "baseScan", "crop", "matrix", "niters"} <= shown
