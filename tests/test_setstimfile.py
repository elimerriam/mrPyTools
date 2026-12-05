"""setStimfile (edit/setstimfile.py, the port of the lab's gru/mrTools/setStimfile.m) and
groupInfo's printout (edit/info.py group_info_lines, mrLoadRet/File/groupInfo.m) on synthetic
sessions in tmp_path: the stimfiles of Etc and their numbers, the association setStimfile starts
with, the listing and groupInfo's text against literal transcriptions of the MATLAB code, every
kind of answer to the question (MATLAB's traps refused: docs/differences.md "setStimfile: linking
stimfiles to scans"), the links saved in mrSession.mat, the scripted association, and Edit > Scan
> Set Stimfiles...'s dialog headless. The comparison with MATLAB itself:
tests/test_setstimfile_reference.py (validation/setstimfile_check.m)."""

import os
import re

import numpy as np
import pytest

from mrpytools.core.mlr import mlr, open_session
from mrpytools.core.mrinit import mr_init
from mrpytools.core.view import delete_view, new_view, view_get, view_set
from mrpytools.edit import setstimfile as SS
from mrpytools.edit.info import group_info_lines
from mrpytools.io import matfile, nifti
from mrpytools.io.matfile import MatStruct, as_list, is_empty
from mrpytools.mlab import cell_row, num2str

FRAMES = (10, 12, 8, 6)
DESCRIPTIONS = ("wedges cw", "wedges ccw", "rings", "localizer")
JUNK = (0, 2, 0, 0)
XFORM = np.array([[2.0, 0, 0, -7], [0, 2, 0, -7], [0, 0, 3, -4.5], [0, 0, 0, 1]])
#: the three mgl stimfiles of the session (setstimfile_check.m writes the same): volnum,
#: starttime, endtime (None: no such field)
STIM = {"261204_stim01.mat": (10.0, "04-Dec-2026 10:00:00", "04-Dec-2026 10:00:16"),
        "261204_stim02.mat": (12.0, "04-Dec-2026 10:01:00", "04-Dec-2026 10:01:19"),
        "261204_stim03.mat": (8.0, "04-Dec-2026 10:02:00", None)}
S1, S2, S3 = sorted(STIM)
LINE1 = ("261204_stim01.mat->1 Time: 04-Dec-2026 10:00:00 (End: 04-Dec-2026 10:00:16) "
         "Numvols: 10 Scan: 10 ")


# ----------------------------------------------------------------------------------------------
# synthetic sessions
# ----------------------------------------------------------------------------------------------
def write_run(path, frames):
    pd = np.ones((8, 1))
    pd[1:4, 0] = (2.0, 2.0, 3.0)
    pd[4, 0] = 1.5
    h = MatStruct(pixdim=pd, xyzt_units=10.0, qform44=XFORM, qform_code=1.0, sform44=XFORM,
                  sform_code=1.0)
    nifti.write_nifti(path, np.zeros((4, 4, 2, frames), np.float32), h, "float32")


def write_stimfile(etc, name, volnum=None, start=None, end=None, *, myscreen=True):
    """An mgl-like stimfile: ``myscreen`` with the fields given (None: left out), or -- with
    ``myscreen=False`` -- a file holding another variable only."""
    os.makedirs(etc, exist_ok=True)
    if not myscreen:
        matfile.savemat(os.path.join(etc, name), {"notes": "not an mgl stimfile"})
        return
    ms = MatStruct()
    for f, val in (("volnum", volnum), ("starttime", start), ("endtime", end)):
        if val is not None:
            ms[f] = val
    matfile.savemat(os.path.join(etc, name), {"myscreen": ms})


def make_session(root, frames=FRAMES, stimfiles=STIM, extras=True):
    """run01..run0N.nii (``frames`` each) made a session by mr_init (descriptions DESCRIPTIONS,
    junkFrames JUNK, nFrames = frames - junk), then the stimfiles in Etc and -- ``extras`` -- two
    files of Etc that are no stimfiles. Returns the folder (str)."""
    root = str(root)
    ts = os.path.join(root, "Raw", "TSeries")
    os.makedirs(ts)
    n = len(frames)
    for k, nt in enumerate(frames, 1):
        write_run(os.path.join(ts, f"run{k:02d}.nii"), nt)
    saved_warn = mlr.warn
    mlr.warn = lambda m: None
    try:
        sp, gp = mr_init(home_dir=root, just_get_params=True, default_params=True)
        junk = [JUNK[k] if k < len(JUNK) else 0 for k in range(n)]
        gp.update(description=[DESCRIPTIONS[k] if k < len(DESCRIPTIONS) else f"scan {k + 1}"
                               for k in range(n)],
                  junkFrames=junk, nFrames=[f - j for f, j in zip(frames, junk)])
        mr_init(sp, gp, home_dir=root)
    finally:
        mlr.warn = saved_warn
    etc = os.path.join(root, "Etc")
    os.makedirs(etc, exist_ok=True)
    for name, (volnum, start, end) in (stimfiles or {}).items():
        write_stimfile(etc, name, volnum, start, end)
    if extras:
        with open(os.path.join(etc, "readme.txt"), "w") as fh:
            fh.write("not a stimfile\n")
        write_stimfile(etc, "not_a_stimfile.mat", 10.0, "x", "y")
    return root


@pytest.fixture
def session(tmp_path):
    root = make_session(tmp_path / "s")
    yield root
    mlr.reset()


def links(root) -> list:
    """The stimFileName of each scan of group 1 in <root>/mrSession.mat ('' for none)."""
    g = as_list(matfile.loadmat(os.path.join(root, "mrSession.mat"))["groups"])[0]
    aux = [] if is_empty(g.get("auxParams")) else as_list(g.auxParams)
    out = []
    for s in range(len(as_list(g.scanParams))):
        x = aux[s].get("stimFileName") if s < len(aux) else None
        out.append(x if isinstance(x, str) else "")
    return out


def set_links(root, names):
    """Link the scans of group 1 as MATLAB's viewSet stimFileName does (saves), then close."""
    open_session(root)
    v = new_view()
    for s, name in enumerate(names, 1):
        view_set(v, "stimFileName", name, s, 1)
    delete_view(v)


def run(root, answers=(), **kwargs):
    """set_stimfile on ``root`` with the scripted ``answers``: (its result, the transcript as
    lines -- each prompt with its answer, as the terminal shows them)."""
    lines, left = [], list(answers)

    def ask(prompt):
        if not left:
            raise AssertionError(f"asked once more than scripted: {prompt!r}")
        answer = left.pop(0)
        lines.append(prompt + answer)
        return answer

    def out(text):
        lines.extend(str(text).split("\n"))
    result = SS.set_stimfile(root, ask=ask, out=out, **kwargs)
    assert not left, f"answers not asked for: {left}"
    return result, lines


def file_bytes(root):
    with open(os.path.join(root, "mrSession.mat"), "rb") as fh:
        return fh.read()


# ----------------------------------------------------------------------------------------------
# literal transcriptions of the MATLAB code
# ----------------------------------------------------------------------------------------------
def matlab_list_stimfiles(etc, scan_numbers, n_frames):
    """listStimfiles (setStimfile.m:103-157) transcribed line by line -- dir's order,
    str2num(name(12:13)), the sprintf's -- for stimfiles MATLAB can list (no prefix, myscreen in
    each). ``scan_numbers``: MATLAB's scanStimFileNums; ``n_frames``: viewGet nFrames per scan."""
    print_string, first = "", True
    for name in sorted(os.listdir(etc)):
        if not re.search(r"\d\d\d\d\d\d_\w\w\w\w\d\d.mat", name):
            continue
        number = int(name[11:13])
        this = [j + 1 for j, x in enumerate(scan_numbers) if x == number]
        if not first:
            print_string = "%s\n" % print_string
        else:
            first = False
        myscreen = matfile.loadmat(os.path.join(etc, name))["myscreen"]
        s = ""
        if "starttime" in myscreen:
            s = "%sTime: %s " % (s, myscreen.starttime)
        if "endtime" in myscreen:
            s = "%s(End: %s) " % (s, myscreen.endtime)
        if "volnum" in myscreen:
            s = "%sNumvols: %i " % (s, myscreen.volnum)
        if this:
            nums, vols = "", ""
            for k in this:
                nums = "%s%i " % (nums, k)
                vols = "%s%i " % (vols, n_frames[k - 1])
            print_string = "%s%s->%s%sScan: %s" % (print_string, name, nums, s, vols)
        else:
            print_string = "%s%s %s" % (print_string, name, s)
    return print_string


def matlab_group_info(root, verbose=0):
    """groupInfo('Raw') (groupInfo.m:102-153) transcribed on mrSession.mat's fields for mrInit's
    scans (originalFileName = fileName: no 'Original Filename' line; totalJunkedFrames unset:
    zeros(1,1)): the sprintf's of each line."""
    groups = as_list(matfile.loadmat(os.path.join(root, "mrSession.mat"))["groups"])
    g = next(x for x in groups if x.name == "Raw")
    aux = [] if is_empty(g.get("auxParams")) else as_list(g.auxParams)
    lines = []
    for s, sp in enumerate(as_list(g.scanParams), 1):
        lines.append("%i: %s" % (s, sp.description))
        lines.append("   Filename: %s GroupName: %s" % (sp.fileName, g.name))
        name = aux[s - 1].get("stimFileName") if s <= len(aux) else None
        if isinstance(name, str) and name:
            lines.append("   StimFilename: %s" % os.path.join(root, "Etc", name))
        lines.append("   junkFrames=[%s] totalJunkedFrames=[%s]" % (num2str(sp.junkFrames),
                                                                    num2str(0)))
        vs = np.ravel(sp.voxelSize)
        dims = np.ravel(sp.dataSize)
        lines.append("   voxelSize=[%0.1f %0.1f %0.1f] TR=%0.4f Dims: [%i %i %i] Volumes=%i"
                     % (vs[0], vs[1], vs[2], sp.framePeriod, dims[0], dims[1], dims[2],
                        sp.totalFrames))
        if verbose >= 1:
            m = np.asarray(sp.niftiHdr.sform44, dtype=float)           # (sform_code 1)
            lines.append("   scanSform:")
            for i in range(4):
                lines.append("   %0.3f %0.3f %0.3f %0.3f" % tuple(m[i]))
    return lines


# ----------------------------------------------------------------------------------------------
# the stimfiles of Etc
# ----------------------------------------------------------------------------------------------
def test_stimfiles_their_numbers_and_notes(tmp_path):
    """getStimFiles' pattern anywhere in the name, MATLAB's dir order; the number is the match's
    two digits (MATLAB's name(12:13): 'm0' -- an error -- for a 1-character prefix, 4 for
    'subj01_'); a file without myscreen or unreadable is listed with a note; AppleDouble files,
    a folder of such a name and names that do not match are left out."""
    etc = str(tmp_path / "Etc")
    write_stimfile(etc, "261204_stim01.mat", 10.0, "a", "b")
    write_stimfile(etc, "x261204_stim05.mat", 6.0, "c")
    write_stimfile(etc, "subj01_261204_stim03.mat", 8.0)
    write_stimfile(etc, "261204_stim08.mat", myscreen=False)
    with open(os.path.join(etc, "261204_stim07.mat"), "w") as fh:
        fh.write("this is not a MAT-file\n")
    with open(os.path.join(etc, "._261204_stim01.mat"), "wb") as fh:
        fh.write(b"\x00\x05\x16\x07")                         # macOS's AppleDouble header
    os.makedirs(os.path.join(etc, "261204_stim09.mat"))
    write_stimfile(etc, "261204_stim1.mat", 1.0)               # (one digit: no match)
    write_stimfile(etc, "notes.mat", 1.0)
    found = SS.get_stim_files(etc)
    assert [(sf.name, sf.number) for sf in found] == [
        ("261204_stim01.mat", 1), ("261204_stim07.mat", 7), ("261204_stim08.mat", 8),
        ("subj01_261204_stim03.mat", 3), ("x261204_stim05.mat", 5)]
    assert ("subj01_261204_stim03.mat"[11:13], "x261204_stim05.mat"[11:13]) == ("04", "m0")
    by = {sf.name: sf for sf in found}
    assert by["261204_stim01.mat"].note == "" and \
        by["261204_stim01.mat"].listing_text() == "Time: a (End: b) Numvols: 10 "
    assert by["x261204_stim05.mat"].listing_text() == "Time: c Numvols: 6 "
    assert by["subj01_261204_stim03.mat"].listing_text() == "Numvols: 8 "
    assert by["261204_stim08.mat"].listing_text() == "(no myscreen variable: not an mgl stimfile) "
    assert by["261204_stim07.mat"].note.startswith("could not be read: ")
    assert by["261204_stim01.mat"].entry_text() == "261204_stim01.mat: [10 vols] a (End: b)"
    assert by["subj01_261204_stim03.mat"].entry_text() == "subj01_261204_stim03.mat: [8 vols]"
    assert by["261204_stim08.mat"].entry_text() == \
        "261204_stim08.mat: (no myscreen variable: not an mgl stimfile)"
    assert SS.get_stim_files(str(tmp_path / "nowhere")) == [] and SS.get_stim_files(None) == []


def test_volnum_not_an_integer_prints_as_matlabs_percent_i(tmp_path):
    etc = str(tmp_path / "Etc")
    write_stimfile(etc, "261204_stim01.mat", 12.5)
    (sf,) = SS.get_stim_files(etc)
    assert sf.listing_text() == "Numvols: 1.250000e+01 "       # sprintf('%i', 12.5)


# ----------------------------------------------------------------------------------------------
# the association setStimfile starts with
# ----------------------------------------------------------------------------------------------
def test_initial_association_by_order_and_more_scans_than_stimfiles(session):
    open_session(session)
    v = new_view()
    sfs = SS.get_stim_files(view_get(v, "etcDir"))
    assert [sf.name for sf in sfs] == [S1, S2, S3]
    assert SS.initial_association(v, sfs) == [0, 1, 2, None]      # numbers [1 2 3 0]
    assert SS.initial_association(v, sfs[:1]) == [0, None, None, None]


def test_initial_association_keeps_existing_links(session):
    """An existing link that is the file name of a listed stimfile (or that name without '.mat',
    MATLAB's stripext rule) is kept as that stimfile; a link that is no listed stimfile (here
    'other_file.mat', a full path) is kept as it is -- KEEP (port; MATLAB's start gives it the
    scanNum-th stimfile: expectation changed on purpose, R1); no link takes the scanNum-th
    stimfile."""
    set_links(session, [S2, "other_file.mat", "", "261204_stim01"])
    open_session(session)
    v = new_view()
    sfs = SS.get_stim_files(view_get(v, "etcDir"))
    assert SS.initial_association(v, sfs) == [1, SS.KEEP, 2, 0]
    assert SS.current_association(v, sfs) == [1, SS.KEEP, None, 0]
    view_set(v, "auxParam", "stimFileName", "/far/away/261204_stim03.mat", 2, 1)
    assert SS.initial_association(v, sfs)[1] is SS.KEEP


# ----------------------------------------------------------------------------------------------
# the listing and groupInfo's text, against the transcriptions
# ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("numbers", [[1, 2, 3, 0], [2, 1, 0, 3], [0, 0, 0, 0], [1, 1, 1, 1],
                                     [3, 0, 2, 2]])
def test_listing_is_liststimfiles(session, numbers):
    open_session(session)
    v = new_view()
    sfs = SS.get_stim_files(view_get(v, "etcDir"))
    assoc, problems = SS._number_problems(numbers, sfs)
    assert problems == []
    n_frames = [view_get(v, "nFrames", s, 1) for s in range(1, 5)]
    assert n_frames == [10, 10, 8, 6]                       # (scan 2: 12 frames, 2 junked)
    assert SS.list_stimfiles(v, sfs, assoc) == \
        matlab_list_stimfiles(os.path.join(session, "Etc"), numbers, n_frames)


def test_listing_lines(session):
    open_session(session)
    v = new_view()
    sfs = SS.get_stim_files(view_get(v, "etcDir"))
    assert SS.list_stimfiles(v, sfs, [0, None, 0, None]).split("\n") == [
        "261204_stim01.mat->1 3 Time: 04-Dec-2026 10:00:00 (End: 04-Dec-2026 10:00:16) "
        "Numvols: 10 Scan: 10 8 ",
        "261204_stim02.mat Time: 04-Dec-2026 10:01:00 (End: 04-Dec-2026 10:01:19) Numvols: 12 ",
        "261204_stim03.mat Time: 04-Dec-2026 10:02:00 Numvols: 8 "]


@pytest.mark.parametrize("verbose", [0, 1])
def test_group_info_lines_are_groupinfos(session, verbose):
    open_session(session)
    v = new_view()
    assert group_info_lines(v, "Raw", verbose) == matlab_group_info(session, verbose)
    delete_view(v)
    set_links(session, [S1, S2, "", S3])
    open_session(session)
    v = new_view()
    lines = group_info_lines(v, "Raw", verbose)
    assert lines == matlab_group_info(session, verbose)
    assert f"   StimFilename: {os.path.join(session, 'Etc', S2)}" in lines
    assert group_info_lines(v, 1, verbose) == lines              # by number, as by name


def test_group_info_lines_formats(session):
    """The lines themselves, an original file per line with num2str of the total junked frames
    (a vector: '0  0'), the unknown group and number messages, the view's group by default."""
    open_session(session)
    v = new_view()
    assert group_info_lines(v, "Raw")[:4] == [
        "1: wedges cw", "   Filename: run01.nii GroupName: Raw",
        "   junkFrames=[0] totalJunkedFrames=[0]",
        "   voxelSize=[2.0 2.0 3.0] TR=1.5000 Dims: [4 4 2] Volumes=10"]
    assert group_info_lines(v, "Raw")[6] == "   junkFrames=[2] totalJunkedFrames=[0]"
    assert group_info_lines(v, "Raw", 1)[4:9] == [
        "   scanSform:", "   2.000 0.000 0.000 -7.000", "   0.000 2.000 0.000 -7.000",
        "   0.000 0.000 3.000 -4.500", "   0.000 0.000 0.000 1.000"]
    sp = mlr.groups[0].scanParams[0]
    sp.originalFileName = cell_row(["a.nii", "b.nii"])
    sp.originalGroupName = cell_row(["Raw", "MotionComp"])
    assert group_info_lines(v, "Raw")[:5] == [
        "1: wedges cw", "   Filename: run01.nii GroupName: Raw",
        "   Original Filename: a.nii Group: Raw", "   Original Filename: b.nii Group: MotionComp",
        "   junkFrames=[0] totalJunkedFrames=[0  0]"]
    # an unknown name: viewGet 'groupNum''s message, then groupInfo's (his MATLAB, 2026-12-05)
    assert group_info_lines(v, "NoSuchGroup") == ["(viewGet) Could not find group: NoSuchGroup",
                                                  "(groupInfo): No group NoSuchGroup"]
    assert group_info_lines(v, "raw") == ["(viewGet) Could not find group: raw",
                                          "(groupInfo): No group raw"]   # (names match exactly)
    assert group_info_lines(v, 5) == ["(groupInfo): No group number 5"]
    assert group_info_lines(v, 0) == ["(groupInfo): No group number 0"]
    view_set(v, "newGroup", "MotionComp")
    view_set(v, "curGroup", 2)
    assert group_info_lines(v) == []                             # (no scans: nothing printed)


# ----------------------------------------------------------------------------------------------
# the question
# ----------------------------------------------------------------------------------------------
def test_accept_prints_matlabs_text_and_saves(session):
    group_info = matlab_group_info(session)                     # (printed before the save)
    names, lines = run(session, ["y"])
    assert names == [S1, S2, S3, ""] and links(session) == names
    n = len(group_info)
    assert n == 16 and lines[:n] == group_info
    assert lines[n:] == [
        LINE1,
        "261204_stim02.mat->2 Time: 04-Dec-2026 10:01:00 (End: 04-Dec-2026 10:01:19) Numvols: 12 "
        "Scan: 10 ",
        "261204_stim03.mat->3 Time: 04-Dec-2026 10:02:00 Numvols: 8 Scan: 8 ",
        "To change the association, make an array that contains the",
        "stimfile number associated with each scan. Enter a 0 for a",
        "scan that is not associated with any stimfile.",
        "One number for each of the 4 scans of group Raw, e.g. [1 2 3 0] (the association shown "
        "above); -1 keeps a scan's current link.",
        "Scans 1, 2 and 3 are not linked now: the stimfiles shown for them are a guess by order "
        "(scan n, the n-th stimfile).",
        SS.PROMPT + "y",
        "(setStimfile) Saving stimfile association"]
    assert not mlr.is_open                                       # (deleteView: the last view)


def test_the_listing_is_printed_before_the_links_change(session):
    """groupInfo's lines are those of the session as it was (no StimFilename line before the
    first save)."""
    _, lines = run(session, ["q"])
    assert not any("StimFilename" in line for line in lines)
    _, lines = run(session, ["y"])
    assert not any("StimFilename" in line for line in lines)
    _, lines = run(session, ["q"])
    assert sum("StimFilename" in line for line in lines) == 3


@pytest.mark.parametrize("answer", ["y", "Y", "yes", "YES", "Yes", "  y  "])
def test_yes_in_any_case_saves(session, answer):
    """y, Y, yes (any case) save the association shown (MATLAB: 'Y' is str2num'd into [] --
    every scan unlinked -- and any answer holding a 'y' saves)."""
    names, _ = run(session, [answer])
    assert names == [S1, S2, S3, ""] and links(session) == names


@pytest.mark.parametrize("answer", ["q", "Q", "quit", "QUIT"])
def test_quit_saves_nothing(session, answer):
    before = file_bytes(session)
    names, lines = run(session, ["[2 1 0 3]", answer])
    assert names is None and file_bytes(session) == before
    assert not os.path.exists(os.path.join(session, "mrSession.mat.bak"))
    assert lines[-1] == SS.PROMPT + answer


def test_enter_asks_again(session):
    """An empty answer asks again (MATLAB's while (r ~= 'y') ends with r = '' and saves)."""
    names, lines = run(session, ["", "   ", "q"])
    assert names is None and links(session) == ["", "", "", ""]
    assert lines[-5:] == [
        SS.PROMPT, f"(setStimfile) Nothing entered. {SS.UNCHANGED}",
        SS.PROMPT + "   ", f"(setStimfile) Nothing entered. {SS.UNCHANGED}", SS.PROMPT + "q"]


def test_end_of_input_quits(session):
    before = file_bytes(session)
    out = []

    def ask(prompt):
        raise EOFError
    assert SS.set_stimfile(session, ask=ask, out=out.append) is None
    assert out[-1] == "(setStimfile) End of input: nothing saved"
    assert file_bytes(session) == before


@pytest.mark.parametrize("answer, numbers", [
    ("[2 1 0 3]", [2, 1, 0, 3]), ("2 1 0 3", [2, 1, 0, 3]), ("2,1,0,3", [2, 1, 0, 3]),
    ("[2, 1, 0, 3]", [2, 1, 0, 3]), ("2;1;0;3", [2, 1, 0, 3]), ("[2 1 0 3]'", [2, 1, 0, 3]),
    ("[1:3 0]", [1, 2, 3, 0]), ("[3:-1:1, 0]", [3, 2, 1, 0]), ("[0 1:3]", [0, 1, 2, 3]),
    ("[1 1+1 3 0]", [1, 2, 3, 0]), ("02 01 00 03", [2, 1, 0, 3]), ("[2.0 1 0 3]", [2, 1, 0, 3]),
    ("[true 2 3 0]", [1, 2, 3, 0])])
def test_forms_str2num_reads(session, answer, numbers):
    names, lines = run(session, [answer, "y"])
    by_number = {1: S1, 2: S2, 3: S3, 0: ""}
    assert names == [by_number[n] for n in numbers] and links(session) == names
    i = lines.index(SS.PROMPT + answer)
    assert lines[i + 1].startswith("261204_stim01.mat")         # listed again


@pytest.mark.parametrize("answer, message", [
    ("2 1 o 3", '(setStimfile) "2 1 o 3" is not an array of numbers. ' + SS.UNCHANGED),
    ("ny", '(setStimfile) "ny" is not an array of numbers. ' + SS.UNCHANGED),
    ("qq", '(setStimfile) "qq" is not an array of numbers. ' + SS.UNCHANGED),
    ("[1 2; 3 0]", '(setStimfile) "[1 2; 3 0]" is not an array of numbers. ' + SS.UNCHANGED),
    ("ones(1,4)", '(setStimfile) "ones(1,4)" is not an array of numbers. ' + SS.UNCHANGED),
    ("'abcd'", "(setStimfile) \"'abcd'\" is not an array of numbers. " + SS.UNCHANGED),
    ("1:1e9", '(setStimfile) "1:1e9" is not an array of numbers. ' + SS.UNCHANGED),
    ("[7 1 2 3]", "(setStimfile) No stimfile has number 7 (the stimfiles' numbers: 1 2 3). "
                  + SS.UNCHANGED),
    ("[7 9 9 1.5]", "(setStimfile) No stimfile has numbers 7, 9, 1.5 (the stimfiles' numbers: "
                    "1 2 3). " + SS.UNCHANGED),
    ("[NaN 1 2 3]", "(setStimfile) No stimfile has number NaN (the stimfiles' numbers: 1 2 3). "
                    + SS.UNCHANGED),
    ("[1 2]", "(setStimfile) 2 numbers for the 4 scans of group Raw (give one number for each "
              "scan, 0 for none). " + SS.UNCHANGED),
    ("[1 2 3 1 2]", "(setStimfile) 5 numbers for the 4 scans of group Raw (give one number for "
                    "each scan, 0 for none). " + SS.UNCHANGED),
    ("[]", "(setStimfile) 0 numbers for the 4 scans of group Raw (give one number for each "
           "scan, 0 for none). " + SS.UNCHANGED),
    ("[7 1]", "(setStimfile) 2 numbers for the 4 scans of group Raw (give one number for each "
              "scan, 0 for none); no stimfile has number 7 (the stimfiles' numbers: 1 2 3). "
              + SS.UNCHANGED)])
def test_refused_answers_keep_the_association(session, answer, message):
    """MATLAB goes on with str2num's [] (every scan unlinked), unlinks the scans of numbers no
    stimfile has and those past the array's end, ignores extra numbers: each refused here, the
    association kept, y then saves it."""
    names, lines = run(session, [answer, "y"])
    i = lines.index(SS.PROMPT + answer)
    assert lines[i + 1] == message
    assert lines[i + 2] == SS.PROMPT + "y"                       # (not listed again)
    assert names == [S1, S2, S3, ""] and links(session) == names


def test_a_refusal_keeps_the_last_good_association(session):
    names, lines = run(session, ["[3 2 1 0]", "[3 2]", "y"])
    assert names == [S3, S2, S1, ""] and links(session) == names


def test_parse_association_directly(session):
    open_session(session)
    v = new_view()
    sfs = SS.get_stim_files(view_get(v, "etcDir"))
    assert SS.parse_association("2 0 0 1", sfs, 4) == ([1, None, None, 0], None)
    assoc, message = SS.parse_association("4 0 0 1", sfs, 4, "Raw")
    assert assoc is None and message.startswith("(setStimfile) No stimfile has number 4")
    assert SS._answer_values("1:3") == [1.0, 2.0, 3.0]
    assert SS._answer_values("3:1") == []                        # (MATLAB's empty range)
    assert SS._answer_values("1:10001") is None                 # (RANGE_LIMIT)
    assert len(SS._answer_values("1:10000")) == SS.RANGE_LIMIT
    assert SS._answer_values("pi")[0] == pytest.approx(np.pi)
    assert SS._answer_values("i") is None and SS._answer_values("rand") is None


# ----------------------------------------------------------------------------------------------
# MATLAB's traps in the stimfiles
# ----------------------------------------------------------------------------------------------
def test_two_stimfiles_with_one_number(tmp_path):
    """261204_stim01.mat and 261205_stim01.mat (a session past midnight): the association holds
    files -- each listed with its own scan (MATLAB: both with scans 1 and 3), the order kept --;
    a typed 1 is refused as ambiguous; the file names link them in a script."""
    stim = dict(STIM)
    del stim[S3]
    stim["261205_stim01.mat"] = (6.0, "05-Dec-2026 00:05:00", "05-Dec-2026 00:05:09")
    root = make_session(tmp_path / "s", stimfiles=stim)
    names, lines = run(root, ["[1 2 0 0]", "y"])
    assert names == [S1, S2, "261205_stim01.mat", ""] and links(root) == names
    first = lines.index(SS.PROMPT + "[1 2 0 0]")
    assert lines[first - 8:first - 5] == [
        LINE1,
        "261204_stim02.mat->2 Time: 04-Dec-2026 10:01:00 (End: 04-Dec-2026 10:01:19) Numvols: 12 "
        "Scan: 10 ",
        "261205_stim01.mat->3 Time: 05-Dec-2026 00:05:00 (End: 05-Dec-2026 00:05:09) Numvols: 6 "
        "Scan: 8 "]
    assert lines[first - 2] == ("One number for each of the 4 scans of group Raw, e.g. [1 2 1 "
                                "0] (the association shown above); -1 keeps a scan's current "
                                "link.")
    assert lines[first + 1].startswith(
        "(setStimfile) Stimfile number 1 is ambiguous: 261204_stim01.mat and 261205_stim01.mat "
        "have it (link them by name: ")
    names = SS.set_stimfile(root, association=["261205_stim01.mat", 2, "", S1],
                            out=lambda t: None)
    assert names == ["261205_stim01.mat", S2, "", S1] and links(root) == names


def test_prefixed_names_and_files_without_myscreen(tmp_path):
    """A name with a prefix has the match's number (MATLAB: an error for 'x', the date's 4 for
    'subj01_'); a file without myscreen and an unreadable one are listed with a note and can be
    linked (MATLAB's listStimfiles errors, or prints the previous file's times)."""
    root = make_session(tmp_path / "s", stimfiles={S1: STIM[S1]})
    etc = os.path.join(root, "Etc")
    write_stimfile(etc, "subj01_261204_stim03.mat", 8.0, "04-Dec-2026 10:02:00")
    write_stimfile(etc, "x261204_stim05.mat", 6.0)
    write_stimfile(etc, "261204_stim08.mat", myscreen=False)
    with open(os.path.join(etc, "261204_stim07.mat"), "w") as fh:
        fh.write("garbage")
    names, lines = run(root, ["[3 5 8 7]", "y"])
    assert names == ["subj01_261204_stim03.mat", "x261204_stim05.mat", "261204_stim08.mat",
                     "261204_stim07.mat"] and links(root) == names
    shown = [line for line in lines if line.startswith(("2612", "subj", "x26"))]
    assert "261204_stim08.mat->3 (no myscreen variable: not an mgl stimfile) Scan: 8 " in shown
    assert any(line.startswith("261204_stim07.mat->4 (could not be read: ") for line in shown)
    assert "subj01_261204_stim03.mat->1 Time: 04-Dec-2026 10:02:00 Numvols: 8 Scan: 10 " in shown
    assert "x261204_stim05.mat->2 Numvols: 6 Scan: 10 " in shown


def test_no_session_no_stimfiles_no_scans(tmp_path):
    import shutil
    out = []
    assert SS.set_stimfile(str(tmp_path), out=out.append) is None
    assert out == ["(setStimfile) No mrSession.mat"]
    root = make_session(tmp_path / "s", stimfiles={}, extras=True)
    out.clear()
    assert SS.set_stimfile(root, out=out.append) is None         # (Etc: no stimfile in it)
    assert out == ["(setStimfile) Could not find any stimfiles in Etc"]
    shutil.rmtree(os.path.join(root, "Etc"))
    out.clear()
    assert SS.set_stimfile(root, out=out.append) is None         # (no Etc)
    assert out == ["(setStimfile) Could not find any stimfiles in Etc"]
    bad = tmp_path / "bad"
    bad.mkdir()
    matfile.savemat(str(bad / "mrSession.mat"), {"session": MatStruct(description="x")})
    out.clear()
    assert SS.set_stimfile(str(bad), out=out.append) is None
    assert out == ["(setStimfile) Unrecogonized mrSession format"]
    (bad / "mrSession.mat").write_bytes(b"not a MAT file")
    out.clear()
    assert SS.set_stimfile(str(bad), out=out.append) is None
    assert out[0].startswith(f"(setStimfile) Could not read {bad / 'mrSession.mat'}: ")


def test_a_group_without_scans(tmp_path):
    root = make_session(tmp_path / "s")
    open_session(root)
    mlr.groups[0].scanParams = None
    mlr.groups[0].auxParams = None
    out = []
    assert SS.set_stimfile(root, out=out.append) is None         # (the open session's state)
    assert out == ["(setStimfile) Group 1 has no scans: no stimfile to link"]
    mlr.reset()


def test_the_current_folder_is_the_default(session, monkeypatch):
    monkeypatch.chdir(session)
    names, _ = run(None, ["y"])
    assert names == [S1, S2, S3, ""]


def test_a_window_on_another_session_refuses(session, tmp_path):
    other = make_session(tmp_path / "other")
    open_session(other)
    v = new_view()
    v.s.figure = 1.0                                             # (as a window's view)
    out = []
    assert SS.set_stimfile(session, out=out.append) is None
    assert out[0].startswith("(setStimfile) mrLoadRet's window shows the session in ")
    assert mlr.home_dir == os.path.abspath(other)
    v.s.figure = None
    mlr.reset()


def test_the_open_session_is_used_and_the_view_deleted(session):
    """MATLAB's newView uses MLR when it holds the session: set_stimfile works on the open
    session (another view kept), and deletes only the view it made."""
    open_session(session)
    keep = new_view()
    names, _ = run(session, ["y"])
    assert names == [S1, S2, S3, ""] and mlr.is_open and mlr.views[0] is keep
    assert view_get(keep, "stimFileName", 2, 1) == [os.path.join(session, "Etc", S2)]
    assert len(mlr.live_views()) == 1


# ----------------------------------------------------------------------------------------------
# the links in mrSession.mat, the scripted association
# ----------------------------------------------------------------------------------------------
def test_links_saved_once_backup_holds_the_session_before(session):
    set_links(session, [S3, S2, S1, S1])
    names, _ = run(session, ["[1 0 2 0]", "y"])
    assert names == [S1, "", S2, ""] and links(session) == names
    g = as_list(matfile.loadmat(os.path.join(session, "mrSession.mat"))["groups"])[0]
    aux = as_list(g.auxParams)
    assert len(aux) == 4 and is_empty(aux[1].stimFileName) \
        and not isinstance(aux[1].stimFileName, str)            # (none: MATLAB's [])
    bak = as_list(matfile.loadmat(os.path.join(session, "mrSession.mat.bak"))["groups"])[0]
    assert [a.stimFileName for a in as_list(bak.auxParams)] == [S3, S2, S1, S1]


def test_scripted_association(session):
    out = []

    def ask(prompt):
        raise AssertionError("asked")
    names = SS.set_stimfile(session, association=[2, 1, 0, 3], ask=ask, out=out.append)
    assert names == [S2, S1, "", S3] and links(session) == names
    assert out[-2].split("\n")[0] == ("261204_stim01.mat->2 Time: 04-Dec-2026 10:00:00 (End: "
                                      "04-Dec-2026 10:00:16) Numvols: 10 Scan: 10 ")
    assert out[-1] == "(setStimfile) Saving stimfile association"
    assert not any(line.startswith("To change") for line in out)
    assert SS.set_stimfile(session, association="[3 0 0 1]", out=lambda t: None) == \
        [S3, "", "", S1]
    assert SS.set_stimfile(session, association=np.array([1.0, 2.0, 3.0, 0.0]),
                           out=lambda t: None) == [S1, S2, S3, ""]
    assert SS.set_stimfile(session, association=[S2, None, "", 0], out=lambda t: None) == \
        [S2, "", "", ""]


@pytest.mark.parametrize("association, message", [
    ([1, 2], "(setStimfile) 2 entries for the 4 scans of group Raw (one per scan, 0 or '' for "
             "none). Nothing saved."),
    ([1, 2, 3, 9], "(setStimfile) No stimfile has number 9 (the stimfiles' numbers: 1 2 3). "
                   "Nothing saved."),
    ([1, 2, 3, "nope.mat"], "(setStimfile) No stimfile nope.mat in Etc (the stimfiles: "
                            "261204_stim01.mat, 261204_stim02.mat, 261204_stim03.mat). Nothing "
                            "saved."),
    ("[1 2 o 3]", '(setStimfile) "[1 2 o 3]" is not an array of numbers. Nothing saved.'),
    ("[1 2]", "(setStimfile) 2 numbers for the 4 scans of group Raw (give one number for each "
              "scan, 0 for none). Nothing saved.")])
def test_scripted_association_that_does_not_fit(session, association, message):
    before = file_bytes(session)
    out = []
    with pytest.raises(ValueError) as e:
        SS.set_stimfile(session, association=association, out=out.append)
    assert str(e.value) == message
    assert out == [] and file_bytes(session) == before and not mlr.is_open


# ----------------------------------------------------------------------------------------------
# Edit > Scan > Set Stimfiles... (port only): the dialog, headless
# ----------------------------------------------------------------------------------------------
def test_dialog_rows_and_presets(session):
    set_links(session, [S2, "", "", ""])
    open_session(session)
    v = new_view()
    view_set(v, "newGroup", "MotionComp")
    view_set(v, "curGroup", 2)                       # (the window on another group: group 1)
    d = SS.SetStimfileDialog(v)
    assert d.title == "Set stimfiles for the scans of group 1 (Raw)"
    entries = ["None",
               "261204_stim01.mat: [10 vols] 04-Dec-2026 10:00:00 (End: 04-Dec-2026 10:00:16)",
               "261204_stim02.mat: [12 vols] 04-Dec-2026 10:01:00 (End: 04-Dec-2026 10:01:19)",
               "261204_stim03.mat: [8 vols] 04-Dec-2026 10:02:00"]
    assert d.entries == entries
    rows = d.rows()
    assert [r[0] for r in rows] == ["Scan01", "stimfile01", "Scan02", "stimfile02", "Scan03",
                                    "stimfile03", "Scan04", "stimfile04"]
    # scans 2-3 are not linked now: their presets are guesses by order (expectation changed on
    # purpose: the note)
    assert [r[1] for r in rows[::2]] == ["wedges cw: 10 volumes",
                                         "wedges ccw: 12 volumes (not linked now)",
                                         "rings: 8 volumes (not linked now)",
                                         "localizer: 6 volumes"]
    assert all(r[2] == "type=statictext" for r in rows[::2])
    assert all(r[1] == entries and r[2] == "type=popupmenu" for r in rows[1::2])
    # the start: scan 1's link kept, scans 2-3 by order, scan 4 none
    assert d.defaults() == {"stimfile01": entries[2], "stimfile02": entries[2],
                            "stimfile03": entries[3], "stimfile04": "None"}
    from mrpytools.core.paramsinfo import defaults_of, parse_params_info
    parsed = parse_params_info(rows)
    assert [p.kind for p in parsed] == ["statictext", "popupmenu"] * 4
    assert set(defaults_of(parsed)) == {"stimfile01", "stimfile02", "stimfile03", "stimfile04"}


def test_dialog_names_a_current_link_that_ok_would_replace(session):
    """A scan linked to a file that is no listed stimfile (an event-times file) gets 'Keep:
    <link>' last in its popup, preset (expectation changed on purpose, R1: it was preset to the
    by-order stimfile with '(linked now: ...)', which OK replaced); a name without '.mat' is the
    stimfile's (MATLAB's stripext rule) and its text row says OK saves it with '.mat'; a scan
    not linked now whose preset is a guess by order says '(not linked now)'."""
    set_links(session, [S2, "events_run02.mat", "", "261204_stim03"])
    open_session(session)
    v = new_view()
    d = SS.SetStimfileDialog(v)
    assert d.start == [1, SS.KEEP, 2, 2]
    assert [d.scan_text(s) for s in range(1, 5)] == [
        "wedges cw: 10 volumes",
        "wedges ccw: 12 volumes",
        "rings: 8 volumes (not linked now)",
        "localizer: 6 volumes (linked now: 261204_stim03)"]
    rows = d.rows()
    assert [r[1] for r in rows[::2]] == [d.scan_text(s) for s in range(1, 5)]
    assert rows[3][1] == d.entries + ["Keep: events_run02.mat"]
    assert all(r[1] == d.entries for r in (rows[1], rows[5], rows[7]))
    assert d.defaults()["stimfile02"] == "Keep: events_run02.mat"
    assert "'Keep: ...' keeps the link the scan has now" in rows[3][3]


def test_dialog_ok_applies_the_choices(session):
    open_session(session)
    v = new_view()
    d = SS.SetStimfileDialog(v)
    values = d.defaults()
    values.update(stimfile01=d.entries[3], stimfile03="None", stimfile04=S1)
    assert d.association(values) == [2, 1, None, 0]
    assert d.apply(values) == [S3, S2, "", S1] and links(session) == [S3, S2, "", S1]
    assert view_get(v, "stimFileName", 1, 1) == [os.path.join(session, "Etc", S3)]
    with pytest.raises(ValueError, match=r"stimfile02: 'nope' is not one of the stimfiles"):
        d.association({"stimfile02": "nope"})


def test_set_stimfiles_command_headless_and_cancel(session, headless_ui, monkeypatch):
    open_session(session)
    v = new_view()
    before = file_bytes(session)
    monkeypatch.setattr(headless_ui, "params_dialog", lambda *a, **k: None)
    assert SS.set_stimfiles_command(v) is None and file_bytes(session) == before
    monkeypatch.undo()
    assert SS.set_stimfiles_command(v) == [S1, S2, S3, ""]      # (no GUI: the start)
    (call,) = headless_ui.calls_to("params_dialog")
    assert call.args[0] == "Set stimfiles for the scans of group 1 (Raw)"
    assert call.kwargs["defaults"]["stimfile04"] == "None" and call.kwargs["modal"] is True
    assert links(session) == [S1, S2, S3, ""]


def test_set_stimfiles_command_without_stimfiles_warns(tmp_path, headless_ui):
    root = make_session(tmp_path / "s", stimfiles={})
    open_session(root)
    v = new_view()
    with pytest.warns(UserWarning, match=r"Could not find any stimfiles in Etc"):
        assert SS.set_stimfiles_command(v) is None
    assert headless_ui.warnings == ["(setStimfile) Could not find any stimfiles in Etc"]
    assert headless_ui.calls_to("params_dialog") == []
    mlr.reset()


def test_read_only_session_refuses(session):
    from mrpytools.io.writeguard import ReadOnlySessionError
    from mrpytools.plugins import registry as R
    open_session(session)
    v = new_view()
    mlr.read_only = True
    before = file_bytes(session)
    d = SS.SetStimfileDialog(v)
    with pytest.raises(ReadOnlySessionError):
        d.apply(d.defaults())
    assert file_bytes(session) == before
    assert view_get(v, "stimFileName", 1, 1) == []              # (nothing changed in memory)
    assert R.read_only_refusal("setStimfile", v) == (
        "Set stimfiles: not run -- the session is open read-only (--read-only), and it writes "
        "into the session. Open the session without --read-only to run it.")
    mlr.read_only = False


def test_registry_entry_after_unlink_stimfile():
    from mrpytools.plugins import registry as R
    entry = R.menu_entry("setStimfile")
    assert (entry.label, entry.menu, entry.title, entry.writes_session, entry.concurrent) == \
        ("Set Stimfiles...", "/Edit/Scan", "Set stimfiles", True, False)
    labels = [e.label for e in R.menu_entries("/Edit/Scan")]
    assert labels[labels.index("Unlink Stimfile") + 1] == "Set Stimfiles..."
    assert entry.done_text(None) is None
    assert entry.done_text([S1, "", S2, ""]) == \
        "Set stimfiles: 2 of the 4 scans of group 1 linked to a stimfile"
    assert R.check_registry() == []


# ----------------------------------------------------------------------------------------------
# Review fixes (2026-12-05): a link that is no listed mgl stimfile is kept (R1, R2), -1, the
# guesses by order marked, a stimfile numbered 00 (R3), the answer parser's size limit (R4),
# read-only checked first (R5)
# ----------------------------------------------------------------------------------------------
SUB = "sub/261204_stim01.mat"
FULL = "/elsewhere/Etc/261204_stim03.mat"
EVENTS = "events_run04.mat"


def write_events(etc, name=EVENTS):
    """An event-times stimfile (viewGetLoadStimFile's 'eventtimes': a mylog with stimtimes_s)."""
    mylog = MatStruct(stimtimes_s=cell_row([np.array([[0.0, 12.0]]), np.array([[6.0]])]),
                      stimdurations_s=cell_row([np.array([[3.0, 3.0]]), np.array([[3.0]])]))
    matfile.savemat(os.path.join(etc, name), {"mylog": mylog})


@pytest.fixture
def other_links(tmp_path):
    """The session with an event-times file in Etc and a stimfile in a folder of Etc; scan 1
    linked to that folder's file, scan 3 to a full path, scan 4 to the event-times file, scan 2
    not linked."""
    root = make_session(tmp_path / "s")
    etc = os.path.join(root, "Etc")
    write_events(etc)
    write_stimfile(os.path.join(etc, "sub"), "261204_stim01.mat", 10.0, "a", "b")
    set_links(root, [SUB, "", FULL, EVENTS])
    yield root
    mlr.reset()


def test_links_that_are_no_listed_stimfile_are_kept_by_y(other_links):
    """R1, R2: an event-times file, a stimfile in a folder of Etc and a full path are no
    stimfiles listed in Etc: each scan keeps its link, the listing says so, the help's example
    shows -1 for them, and y keeps them (MATLAB's start gave scans 1 and 3 the top-level files of
    the same name and unlinked scan 4, and y saved that). Scan 2's stimfile is a guess by order,
    which the help says. The event-times file still loads as one after the save."""
    names, lines = run(other_links, ["y"])
    assert names == [SUB, S2, FULL, EVENTS] and links(other_links) == names
    i = lines.index(HELP := SS.HELP_LINES[0])
    assert lines[i - 6:i] == [
        "261204_stim01.mat Time: 04-Dec-2026 10:00:00 (End: 04-Dec-2026 10:00:16) Numvols: 10 ",
        "261204_stim02.mat->2 Time: 04-Dec-2026 10:01:00 (End: 04-Dec-2026 10:01:19) Numvols: 12 "
        "Scan: 10 ",
        "261204_stim03.mat Time: 04-Dec-2026 10:02:00 Numvols: 8 ",
        f"Scan 1 keeps its link {SUB} (not an mgl stimfile listed above)",
        f"Scan 3 keeps its link {FULL} (not an mgl stimfile listed above)",
        f"Scan 4 keeps its link {EVENTS} (not an mgl stimfile listed above)"]
    assert HELP == "To change the association, make an array that contains the"
    assert lines[i + 3:i + 5] == [
        "One number for each of the 4 scans of group Raw, e.g. [-1 2 -1 -1] (the association "
        "shown above); -1 keeps a scan's current link.",
        "Scan 2 is not linked now: the stimfile shown for it is a guess by order (scan n, the "
        "n-th stimfile)."]
    assert lines[i + 5] == SS.PROMPT + "y"
    open_session(other_links)
    v = new_view()
    assert view_get(v, "stimfile", 4, 1)[0].filetype == "eventtimes"


def test_typed_minus_one_keeps_the_current_link(other_links):
    """-1 for any scan keeps whatever it is linked to now -- nothing for scan 2 (not linked
    now) --; another number chooses the top-level stimfile; 0 removes the link."""
    names, lines = run(other_links, ["[-1 -1 -1 -1]", "y"])
    assert names == [SUB, "", FULL, EVENTS] and links(other_links) == names
    i = lines.index(SS.PROMPT + "[-1 -1 -1 -1]")
    assert lines[i + 1:i + 4] == [f"{sf} {info}" for sf, info in (
        (S1, "Time: 04-Dec-2026 10:00:00 (End: 04-Dec-2026 10:00:16) Numvols: 10 "),
        (S2, "Time: 04-Dec-2026 10:01:00 (End: 04-Dec-2026 10:01:19) Numvols: 12 "),
        (S3, "Time: 04-Dec-2026 10:02:00 Numvols: 8 "))]
    names, lines = run(other_links, ["[1 -1 0 -1]", "y"])
    assert names == [S1, "", "", EVENTS] and links(other_links) == names
    i = lines.index(SS.PROMPT + "[1 -1 0 -1]")
    assert lines[i + 1].startswith(f"{S1}->1 Time: ") and \
        lines[i + 4] == f"Scan 4 keeps its link {EVENTS} (not an mgl stimfile listed above)"


def test_minus_one_for_a_listed_stimfile_keeps_it(session):
    """-1 for a scan linked to a listed stimfile keeps that stimfile, listed with it."""
    set_links(session, ["", S3, "", ""])
    names, lines = run(session, ["[1 -1 0 0]", "y"])
    assert names == [S1, S3, "", ""] and links(session) == names
    i = lines.index(SS.PROMPT + "[1 -1 0 0]")
    assert lines[i + 3].startswith(f"{S3}->2 Time: ")


def test_several_links_are_kept(session):
    """A scan copied with the links of its originals (a cell of two names) keeps them."""
    open_session(session)
    v = new_view()
    view_set(v, "auxParam", "stimFileName", cell_row([S1, S2]), 2, 1)
    from mrpytools.core.mlr import save_session
    save_session()
    delete_view(v)
    names, lines = run(session, ["y"])
    assert names == [S1, f"{S1}, {S2}", S3, ""]
    assert f"Scan 2 keeps its links {S1}, {S2} (not one mgl stimfile listed above)" in lines
    g = as_list(matfile.loadmat(os.path.join(session, "mrSession.mat"))["groups"])[0]
    assert [str(x) for x in as_list(as_list(g.auxParams)[1].stimFileName)] == [S1, S2]


def test_scripts_keep_with_minus_one_or_the_stored_name(other_links):
    """A script's association: -1 or the scan's link as stored keep it (also as the text of an
    answer); a stored name of another scan is no stimfile of Etc (refused, nothing saved); a
    listed name links the top-level file."""
    names = SS.set_stimfile(other_links, association=[SUB, 2, -1, EVENTS], out=lambda t: None)
    assert names == [SUB, S2, FULL, EVENTS] and links(other_links) == names
    names = SS.set_stimfile(other_links, association="[-1 0 -1 -1]", out=lambda t: None)
    assert names == [SUB, "", FULL, EVENTS] and links(other_links) == names
    names = SS.set_stimfile(other_links, association=np.array([-1.0, 0.0, 3.0, -1.0]),
                            out=lambda t: None)
    assert names == [SUB, "", S3, EVENTS] and links(other_links) == names
    with pytest.raises(ValueError, match=r"No stimfile events_run04\.mat in Etc"):
        SS.set_stimfile(other_links, association=[EVENTS, 0, 0, 0], out=lambda t: None)
    names = SS.set_stimfile(other_links, association=[S1, SS.KEEP, 0, SS.KEEP],
                            out=lambda t: None)
    assert names == [S1, "", "", EVENTS] and links(other_links) == names


def test_dialog_keep_entries(other_links):
    """The dialog: each scan whose link is no listed stimfile gets 'Keep: <link>' last in its
    popup, preset; OK keeps those links; None removes one, a stimfile replaces one; -1, the
    stored name and the entry all keep."""
    open_session(other_links)
    v = new_view()
    d = SS.SetStimfileDialog(v)
    assert d.start == [SS.KEEP, 1, SS.KEEP, SS.KEEP] and d.current == [SS.KEEP, None, SS.KEEP,
                                                                       SS.KEEP]
    defaults = d.defaults()
    assert defaults == {"stimfile01": f"Keep: {SUB}", "stimfile02": d.entries[2],
                        "stimfile03": f"Keep: {FULL}", "stimfile04": f"Keep: {EVENTS}"}
    rows = d.rows()
    assert rows[1][1] == d.entries + [f"Keep: {SUB}"] and rows[3][1] == d.entries
    assert [r[1] for r in rows[::2]] == ["wedges cw: 10 volumes",
                                         "wedges ccw: 12 volumes (not linked now)",
                                         "rings: 8 volumes", "localizer: 6 volumes"]
    assert d.association({"stimfile01": -1, "stimfile03": FULL, "stimfile04": "None"}) == \
        [SS.KEEP, 1, SS.KEEP, None]
    assert d.apply(defaults) == [SUB, S2, FULL, EVENTS] and links(other_links) == \
        [SUB, S2, FULL, EVENTS]
    values = dict(defaults, stimfile01=d.entries[1], stimfile04="None")
    assert d.apply(values) == [S1, S2, FULL, ""] and links(other_links) == [S1, S2, FULL, ""]
    with pytest.raises(ValueError, match="is not one of the stimfiles"):
        d.association({"stimfile02": f"Keep: {SUB}"})           # (scan 1's entry, not scan 2's)


def test_a_stimfile_numbered_00(tmp_path):
    """R3: 0 always means none. The by-order rule leaves scan 1 unlinked rather than linking
    261204_stim00.mat (MATLAB links it, and its save links it to every scan given 0); the help
    says how to choose it; a scan linked to it now shows -1, not 0, in the example, and the
    example typed back keeps it; a script links it by name."""
    stim = {"261204_stim00.mat": (8.0, "04-Dec-2026 09:59:00", None), S1: STIM[S1], S2: STIM[S2]}
    root = make_session(tmp_path / "s", stimfiles=stim)
    names, lines = run(root, ["[0 1 2 0]", "y"])
    assert names == ["", S1, S2, ""] and links(root) == names
    i = lines.index(SS.HELP_LINES[2])
    assert lines[i + 1:i + 4] == [
        "One number for each of the 4 scans of group Raw, e.g. [0 1 2 0] (the association shown "
        "above); -1 keeps a scan's current link.",
        "Scans 2 and 3 are not linked now: the stimfiles shown for them are a guess by order (scan "
        "n, the n-th stimfile).",
        "261204_stim00.mat has the number 00, which cannot be typed (0 means no stimfile): choose "
        "it in mrLoadRet's Edit > Scan > Set Stimfiles... or by name in a script (set_stimfile); "
        "-1 keeps a scan linked to it."]
    assert lines[i - 5].startswith("261204_stim00.mat Time: ")            # (no scan)
    names = SS.set_stimfile(root, association=["", S1, S2, "261204_stim00.mat"],
                            out=lambda t: None)
    assert names == ["", S1, S2, "261204_stim00.mat"]
    names, lines = run(root, ["[0 1 2 -1]", "y"])
    assert names == ["", S1, S2, "261204_stim00.mat"]
    assert ("One number for each of the 4 scans of group Raw, e.g. [0 1 2 -1] (the association "
            "shown above); -1 keeps a scan's current link.") in lines
    _, lines = run(root, ["[5 0 0 0]", "q"])
    assert "(setStimfile) No stimfile has number 5 (the stimfiles' numbers: 1 2). " \
        + SS.UNCHANGED in lines


def test_the_answer_parser_refuses_large_arrays_before_evaluating(monkeypatch):
    """R4: an operator is allowed only where one operand is a single number, so no answer makes
    a large array -- "[1:10000]'+[1:3000]" broadcast to 30 million values (946 MB measured)
    before it was refused; refused now without evaluating anything. ('*' between two arrays was
    refused by the evaluator already; '.*' was not.)"""
    import tracemalloc
    from mrpytools.combine import mexpr
    big = ["[1:10000]'+[1:3000]", "(1:10000)'*(1:10000)", "(1:10000)'.*(1:10000)",
           "[1:10000]'==[1:10000]", "-(1:10000)'+(1:10000)", "[1:10000]'./[1:10000]",
           "([1:10000]')+([1:3000])", "2*[1:10000]'+[1:3000]", "[1 2]+[3 4]"]
    tracemalloc.start()
    try:
        for text in big:
            assert SS._answer_values(text) is None, text
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 2_000_000, peak
    real = mexpr.evaluate
    called = []
    monkeypatch.setattr(mexpr, "evaluate", lambda *a, **k: called.append(a) or real(*a, **k))
    for text in big:
        assert SS._answer_values(text) is None
    assert called == []                                           # (refused before evaluating)
    for text, values in (("2*[1 1 1 0]", [2, 2, 2, 0]), ("[1 2 0 3]==1", [1, 0, 0, 0]),
                         ("(1:3)+1", [2, 3, 4]), ("-[1:3]", [-1, -2, -3]), ("[1:3]'*2", [2, 4, 6]),
                         ("[2 1 0 3]'", [2, 1, 0, 3]), ("[1 1+1 3 0]", [1, 2, 3, 0]),
                         ("[3]*[1 2]", [3, 6]), ("1:10000", list(range(1, 10001)))):
        assert SS._answer_values(text) == [float(x) for x in values], text


def test_read_only_refuses_before_printing_or_asking(session):
    """R5: a session open read-only: set_stimfile raises before printing or asking anything (it
    printed the listing, asked, said 'Saving stimfile association' and then refused); with a
    script's association too; Set Stimfiles... refuses before its dialog."""
    from mrpytools.io.writeguard import ReadOnlySessionError
    open_session(session)
    keep = new_view()
    mlr.read_only = True
    before = file_bytes(session)
    out = []

    def ask(prompt):
        raise AssertionError("asked")
    for association in (None, [1, 2, 3, 0]):
        with pytest.raises(ReadOnlySessionError, match="not written -- the session is open "
                                                       "read-only"):
            SS.set_stimfile(session, association, ask=ask, out=out.append)
    assert out == [] and file_bytes(session) == before
    assert mlr.live_views() == [keep]                            # (its own view deleted)

    def dialog(*a, **k):
        raise AssertionError("dialog shown")
    saved = mlr.ui.params_dialog
    mlr.ui.params_dialog = dialog
    try:
        with pytest.raises(ReadOnlySessionError):
            SS.set_stimfiles_command(keep)
    finally:
        mlr.ui.params_dialog = saved
    mlr.read_only = False
