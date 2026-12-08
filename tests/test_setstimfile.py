"""setStimfile (edit/setstimfile.py, the port of the lab's gru/mrTools/setStimfile.m) and
groupInfo's printout (edit/info.py group_info_lines, mrLoadRet/File/groupInfo.m) on synthetic
sessions in tmp_path: the stimfiles of Etc and their numbers, the association setStimfile starts
with, the listing and groupInfo's text against literal transcriptions of the MATLAB code, every
kind of answer to the question (MATLAB's traps refused: docs/differences.md "setStimfile: linking
stimfiles to scans"), the links saved in mrSession.mat, the scripted association, and Edit > Scan
> Set Stimfiles...'s dialog headless; port only (2026-12-06): the volume flags -- a line after the
listing, a mark in the dialog's popup entries, for a scan whose stimfile counted another number of
volumes than the scan's totalFrames -- and the by-order guess skipping stimfiles with at most a
tenth of the volumes (mrInit's rule). The comparison with MATLAB itself:
tests/test_setstimfile_reference.py (validation/setstimfile_check.m)."""

import os
import re

import numpy as np
import pytest

from mrpytools.core.mlr import mlr, open_session
from mrpytools.core.mrinit import mr_init
from mrpytools.core.ui import HeadlessUI, use_ui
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


def make_session(root, frames=FRAMES, stimfiles=STIM, extras=True, junk=JUNK):
    """run01..run0N.nii (``frames`` each) made a session by mr_init (descriptions DESCRIPTIONS,
    junkFrames ``junk`` -- JUNK, 0 past its end --, nFrames = frames - junk), then the stimfiles
    in Etc and -- ``extras`` -- two files of Etc that are no stimfiles. Returns the folder
    (str)."""
    root = str(root)
    ts = os.path.join(root, "Raw", "TSeries")
    os.makedirs(ts)
    n = len(frames)
    for k, nt in enumerate(frames, 1):
        write_run(os.path.join(ts, f"run{k:02d}.nii"), nt)
    saved_warn = mlr.warn
    mlr.warn = lambda m: None
    try:
        # (under a no-GUI interface of its own: mrReadme's question 'Do you want to append any
        #  notes?' takes its default whatever interface the test installed -- under test_gui.py's
        #  bare_ui it was a real modal message box waiting for a click)
        with use_ui(HeadlessUI()):
            sp, gp = mr_init(home_dir=root, just_get_params=True, default_params=True)
            junk = [junk[k] if k < len(junk) else 0 for k in range(n)]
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


def flag_line(scan, name, frames, volumes):
    """The port's volume flag after the listing (2026-12-06), written out: scan ``scan`` has
    ``frames`` volumes (totalFrames, junk frames included), its stimfile ``name`` counted
    ``volumes`` (myscreen.volnum)."""
    why = ("a stopped run, missed volume pulses or another run's stimfile" if volumes < frames
           else "extra volume pulses or another run's stimfile")
    return (f"Scan {scan} has {frames} volume{'' if frames == 1 else 's'}, junk frames included, "
            f"but {name} counted {volumes} ({why}?)")


def flagged(entry, volumes, frames):
    """A dialog popup entry with the port's volume flag for its scan (2026-12-06), written out:
    none when the stimfile's count is the scan's totalFrames."""
    if volumes == frames:
        return entry
    return f"{entry} -- {'fewer' if volumes < frames else 'more'} than the scan's {frames}"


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
    """MATLAB's lines, as the transcription prints them, then -- port only, 2026-12-06 -- one line
    per scan, in scan order, whose stimfile counted another number of volumes than the scan's
    totalFrames: [1 2 3 0] is the session's true association (stimfile 2 counted 12, scan 2's
    12 frames with its 2 junk frames, where MATLAB's line says 'Numvols: 12 Scan: 10'), so it
    gets none."""
    open_session(session)
    v = new_view()
    sfs = SS.get_stim_files(view_get(v, "etcDir"))
    assoc, problems = SS._number_problems(numbers, sfs)
    assert problems == []
    n_frames = [view_get(v, "nFrames", s, 1) for s in range(1, 5)]
    assert n_frames == [10, 10, 8, 6]                       # (scan 2: 12 frames, 2 junked)
    total = [view_get(v, "totalFrames", s, 1) for s in range(1, 5)]
    assert total == [10, 12, 8, 6]
    matlab = matlab_list_stimfiles(os.path.join(session, "Etc"), numbers, n_frames).split("\n")
    listing = SS.list_stimfiles(v, sfs, assoc).split("\n")
    assert listing[:len(matlab)] == matlab
    name = {1: S1, 2: S2, 3: S3}
    volnum = {n: int(STIM[name[n]][0]) for n in name}
    assert listing[len(matlab):] == [flag_line(s, name[n], int(total[s - 1]), volnum[n])
                                     for s, n in enumerate(numbers, 1)
                                     if n and volnum[n] != total[s - 1]]
    assert (listing == matlab) == (numbers == [1, 2, 3, 0] or numbers == [0, 0, 0, 0])


def test_listing_lines(session):
    open_session(session)
    v = new_view()
    sfs = SS.get_stim_files(view_get(v, "etcDir"))
    assert SS.list_stimfiles(v, sfs, [0, None, 0, None]).split("\n") == [
        "261204_stim01.mat->1 3 Time: 04-Dec-2026 10:00:00 (End: 04-Dec-2026 10:00:16) "
        "Numvols: 10 Scan: 10 8 ",
        "261204_stim02.mat Time: 04-Dec-2026 10:01:00 (End: 04-Dec-2026 10:01:19) Numvols: 12 ",
        "261204_stim03.mat Time: 04-Dec-2026 10:02:00 Numvols: 8 ",
        "Scan 3 has 8 volumes, junk frames included, but 261204_stim01.mat counted 10 (extra "
        "volume pulses or another run's stimfile?)"]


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
    """The start accepted: groupInfo's lines, the listing, MATLAB's help and the port's, saved.
    Stimfiles 1-3 counted scans 1-3's totalFrames (scan 2: 12, with 2 junk frames), so no volume
    flag follows the listing."""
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
    assert lines[first - 9:first - 5] == [
        LINE1,
        "261204_stim02.mat->2 Time: 04-Dec-2026 10:01:00 (End: 04-Dec-2026 10:01:19) Numvols: 12 "
        "Scan: 10 ",
        "261205_stim01.mat->3 Time: 05-Dec-2026 00:05:00 (End: 05-Dec-2026 00:05:09) Numvols: 6 "
        "Scan: 8 ",
        flag_line(3, "261205_stim01.mat", 8, 6)]           # (the guess counted 6: port only)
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
    assert all(r[2] == "type=popupmenu" for r in rows[1::2])
    # each popup: the entries, each stimfile's flagged where its count is not the scan's
    # totalFrames (10, 12, 8, 6; the stimfiles counted 10, 12 and 8: port only, 2026-12-06)
    popups = [[entries[0]] + [flagged(e, n, frames) for e, n in zip(entries[1:], (10, 12, 8))]
              for frames in (10, 12, 8, 6)]
    assert [r[1] for r in rows[1::2]] == popups
    assert popups[0][2] == entries[2] + " -- more than the scan's 10"
    assert popups[1][3] == entries[3] + " -- fewer than the scan's 12"
    assert [d.popup_entries(s) for s in range(1, 5)] == popups
    # the start: scan 1's link kept (counted 12 for its 10 frames: flagged), scans 2-3 by order,
    # scan 4 none
    assert d.defaults() == {"stimfile01": popups[0][2], "stimfile02": entries[2],
                            "stimfile03": entries[3], "stimfile04": "None"}
    assert d.association(d.defaults()) == [1, 1, 2, None]
    assert "'-- fewer/more than the scan's N'" in rows[1][3]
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

    def popup(frames):                       # (the stimfiles counted 10, 12 and 8: their flags)
        return [d.entries[0]] + [flagged(e, n, frames) for e, n in zip(d.entries[1:], (10, 12, 8))]
    assert rows[3][1] == popup(12) + ["Keep: events_run02.mat"]
    assert [rows[k][1] for k in (1, 5, 7)] == [popup(10), popup(8), popup(6)]
    assert d.defaults()["stimfile02"] == "Keep: events_run02.mat"
    assert d.defaults()["stimfile04"] == d.entries[3] + " -- more than the scan's 6"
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

    def popup(frames):                       # (the stimfiles counted 10, 12 and 8: their flags)
        return [d.entries[0]] + [flagged(e, n, frames) for e, n in zip(d.entries[1:], (10, 12, 8))]
    assert rows[1][1] == popup(10) + [f"Keep: {SUB}"] and rows[3][1] == popup(12)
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
    assert lines[i - 7].startswith("261204_stim00.mat Time: ")            # (no scan)
    assert lines[i - 4:i - 2] == [flag_line(2, S1, 12, 10), flag_line(3, S2, 8, 12)]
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


# ----------------------------------------------------------------------------------------------
# Volume counts (port only, the user's request of 2026-12-06): a scan whose stimfile counted
# another number of volumes than the scan's totalFrames is flagged -- after the listing, in the
# dialog's popup entries --; the by-order guess skips a stimfile whose count is at most a tenth
# of the totalFrames of the scan it would go to (mrInit's rule for its stimFile list).
# mgl adds one to myscreen.volnum for every volume pulse (mgl/task/tickScreen.m:63-72), junk
# frames included, so a complete run's stimfile counts its scan's totalFrames (the file's
# frames), not the nFrames after 'Scan:' in MATLAB's line.
# ----------------------------------------------------------------------------------------------
#: a part of every volume flag line (flag_line)
FLAG_TEXT = ", junk frames included, but "


def tutorial_like(root, volumes=(20, 20, 2, 20, 20), frames=(20, 20, 20, 20), junk=(2,) * 4):
    """Tutorial 4's case, small: runs of ``frames`` (``junk`` junk frames each) and stimfiles
    261211_stim01... counting ``volumes`` -- by default the third a run stopped after 2 volumes,
    so the four runs are stimfiles 1, 2, 4 and 5."""
    stim = {f"261211_stim{k:02d}.mat": (float(n), f"11-Dec-2026 10:{10 + 5 * k}:00", None)
            for k, n in enumerate(volumes, 1)}
    return make_session(root, frames=frames, stimfiles=stim, junk=junk, extras=False)


def stim_name(k):
    return f"261211_stim{k:02d}.mat"


def test_session_helpers_ask_nothing_of_the_installed_interface(tmp_path):
    """The helpers that build sessions with mr_init -- this module's make_session (and
    tutorial_like), tests/_session_factory.py's make_session -- run it under a no-GUI interface of
    their own: mrReadme's question 'Do you want to append any notes?' must not reach the interface
    a test installed. Under test_gui.py's bare_ui (a QtUI) it was a real modal message box that
    waited for a click: his GUI runs answered it by hand (2026-12-05: 304 s and 223 s; 2026-12-08:
    70 s and 56 s) or the 120 s watchdog closed it (2026-12-08) -- and his run of 2026-12-06 that
    seemed frozen in tests/test_gui.py most likely waited for it. Readme.txt is still written."""
    from _session_factory import make_session as factory_session
    from mrpytools.core.ui import HeadlessUI, use_ui

    class NoQuestions(HeadlessUI):
        def ask_question(self, question, choices, default=None):
            raise AssertionError(f"a session helper asked the test's interface: {question!r}")

    with use_ui(NoQuestions()):
        root = make_session(tmp_path / "s")
        assert os.path.isfile(os.path.join(root, "Readme.txt"))
        root = tutorial_like(tmp_path / "t", volumes=(4, 4), frames=(4, 4), junk=(0, 0))
        assert os.path.isfile(os.path.join(root, "Readme.txt"))
        v = factory_session(str(tmp_path / "f"), [np.zeros((2, 2, 2, 3), np.float32)])
        assert v is not None and os.path.isfile(str(tmp_path / "f" / "Readme.txt"))
        delete_view(v)


def test_stimfile_volumes():
    """A stimfile's count: myscreen.volnum when it is one finite number; none otherwise."""
    def sf(fields, note=""):
        return SS.Stimfile("261204_stim01.mat", 1, fields, note)
    assert sf({"volnum": 12.0}).volumes == 12.0 and sf({"volnum": 12.5}).volumes == 12.5
    assert sf({"volnum": np.int32(7)}).volumes == 7.0 and sf({"volnum": True}).volumes == 1.0
    assert sf({"volnum": np.array([[9.0]])}).volumes == 9.0
    for x in (None, np.zeros((0, 0)), "12", np.array([1.0, 2.0]), np.nan, np.inf, 1j):
        assert sf({"volnum": x}).volumes is None, x
    assert sf({"starttime": "a"}).volumes is None
    assert sf({}, "no myscreen variable: not an mgl stimfile").volumes is None


def test_volume_flags_after_the_listing_in_scan_order(tmp_path):
    """A line per scan whose stimfile -- linked (scan 1: stimfile 3's 8 volumes for its 10
    frames) or guessed by order (scan 2: stimfile 2's 11 for its 12) -- counted another number
    of volumes, after MATLAB's lines, in scan order with the 'keeps its link' lines (scan 4: an
    event-times file, which has no count: never flagged); listed again with each new
    association (a stimfile linked to several scans: a line per scan it does not match); y saves
    the association as before: the flags change nothing."""
    stim = {S1: STIM[S1], S2: (11.0, "04-Dec-2026 10:01:00", "04-Dec-2026 10:01:19"),
            S3: STIM[S3]}
    root = make_session(tmp_path / "s", stimfiles=stim)
    write_events(os.path.join(root, "Etc"))
    set_links(root, [S3, "", "", EVENTS])
    names, lines = run(root, ["[1 2 3 -1]", "[3 3 3 3]", "y"])
    assert names == [S3, S3, S3, S3] and links(root) == names
    i = lines.index(SS.HELP_LINES[0])
    assert lines[i - 6:i] == [
        "261204_stim01.mat Time: 04-Dec-2026 10:00:00 (End: 04-Dec-2026 10:00:16) Numvols: 10 ",
        "261204_stim02.mat->2 Time: 04-Dec-2026 10:01:00 (End: 04-Dec-2026 10:01:19) Numvols: 11 "
        "Scan: 10 ",
        "261204_stim03.mat->1 3 Time: 04-Dec-2026 10:02:00 Numvols: 8 Scan: 10 8 ",
        "Scan 1 has 10 volumes, junk frames included, but 261204_stim03.mat counted 8 (a stopped "
        "run, missed volume pulses or another run's stimfile?)",
        "Scan 2 has 12 volumes, junk frames included, but 261204_stim02.mat counted 11 (a "
        "stopped run, missed volume pulses or another run's stimfile?)",
        f"Scan 4 keeps its link {EVENTS} (not an mgl stimfile listed above)"]
    assert lines[i + 3] == ("One number for each of the 4 scans of group Raw, e.g. [3 2 3 -1] "
                            "(the association shown above); -1 keeps a scan's current link.")
    j = lines.index(SS.PROMPT + "[1 2 3 -1]")
    assert lines[j + 4:j + 6] == [flag_line(2, S2, 12, 11),
                                  f"Scan 4 keeps its link {EVENTS} (not an mgl stimfile listed "
                                  "above)"]
    assert lines[j + 6] == SS.PROMPT + "[3 3 3 3]"
    assert lines[j + 7:j + 13] == [
        "261204_stim01.mat Time: 04-Dec-2026 10:00:00 (End: 04-Dec-2026 10:00:16) Numvols: 10 ",
        "261204_stim02.mat Time: 04-Dec-2026 10:01:00 (End: 04-Dec-2026 10:01:19) Numvols: 11 ",
        "261204_stim03.mat->1 2 3 4 Time: 04-Dec-2026 10:02:00 Numvols: 8 Scan: 10 10 8 6 ",
        flag_line(1, S3, 10, 8), flag_line(2, S3, 12, 8), flag_line(4, S3, 6, 8)]
    assert flag_line(4, S3, 6, 8) == ("Scan 4 has 6 volumes, junk frames included, but "
                                      "261204_stim03.mat counted 8 (extra volume pulses or "
                                      "another run's stimfile?)")
    assert lines[j + 13] == SS.PROMPT + "y"
    open_session(root)
    v = new_view()
    sfs = SS.get_stim_files(view_get(v, "etcDir"))
    assert SS.volume_mismatches(v, sfs, [2, 1, 2, SS.KEEP]) == [(1, 2, 8.0, 10.0),
                                                               (2, 1, 11.0, 12.0)]
    assert SS.volume_mismatches(v, sfs, [None, None, 2, SS.KEEP]) == []
    mlr.reset()


def test_scripted_association_lists_the_flags(session):
    """A script's association: the listing printed with its volume flags, then saved."""
    out = []
    names = SS.set_stimfile(session, association=[2, 1, 0, 3], out=out.append)
    assert names == [S2, S1, "", S3] and links(session) == names
    assert out[-2].split("\n")[3:] == [flag_line(1, S2, 10, 12), flag_line(2, S1, 12, 10),
                                       flag_line(4, S3, 6, 8)]


def test_no_flag_or_skip_without_a_count(tmp_path):
    """A stimfile without a count -- a myscreen without volnum, a file without myscreen -- is
    never flagged and never skipped: it stays in the guess by order as in MATLAB's setStimfile
    (mrInit's list passes over the first: its NaN fails matchStimFiles' comparison; it lists no
    file without myscreen). A kept link has no count either: an event-times file's scan keeps it
    as before, unflagged, in the listing and the dialog."""
    root = make_session(tmp_path / "s", stimfiles={S1: (None, "04-Dec-2026 10:00:00", None),
                                                   S3: STIM[S3]})
    etc = os.path.join(root, "Etc")
    write_stimfile(etc, S2, myscreen=False)
    write_events(etc)
    set_links(root, ["", "", "", EVENTS])
    names, lines = run(root, ["y"])
    assert names == [S1, S2, S3, EVENTS] and links(root) == names
    i = lines.index(SS.HELP_LINES[0])
    assert lines[i - 4:i] == [
        "261204_stim01.mat->1 Time: 04-Dec-2026 10:00:00 Scan: 10 ",
        "261204_stim02.mat->2 (no myscreen variable: not an mgl stimfile) Scan: 10 ",
        "261204_stim03.mat->3 Time: 04-Dec-2026 10:02:00 Numvols: 8 Scan: 8 ",
        f"Scan 4 keeps its link {EVENTS} (not an mgl stimfile listed above)"]
    assert lines[i + 4] == ("Scans 1, 2 and 3 are not linked now: the stimfiles shown for them are "
                            "a guess by order (scan n, the n-th stimfile).")
    open_session(root)
    v = new_view()
    d = SS.SetStimfileDialog(v)
    assert [sf.volumes for sf in d.stimfiles] == [None, None, 8.0]
    popups = [d.entries[:3] + [flagged(d.entries[3], 8, frames)] for frames in (10, 12, 8, 6)]
    popups[3].append(f"Keep: {EVENTS}")
    assert [d.popup_entries(s) for s in range(1, 5)] == popups   # (no count: never flagged)
    assert popups[0][3] == d.entries[3] + " -- fewer than the scan's 10"
    assert d.defaults() == {"stimfile01": d.entries[1], "stimfile02": d.entries[2],
                            "stimfile03": d.entries[3], "stimfile04": f"Keep: {EVENTS}"}
    assert d.apply(d.defaults()) == [S1, S2, S3, EVENTS]
    mlr.reset()


def test_the_guess_skips_a_stopped_run_as_mrinits_stimfile_list(tmp_path):
    """Tutorial 4's case: four runs of 20 frames (2 junk frames each), five stimfiles, the third
    a run stopped after 2 volumes. MATLAB's setStimfile guesses scan n, the n-th stimfile --
    scans 3 and 4 on stimfiles 3 and 4 --; the port skips stimfile 3 (2 volumes, at most a tenth
    of scan 3's 20), as mrInit's stimFile list does (core/mrinit.py _match_stim_files, MATLAB's
    matchStimFiles): stimfiles 1, 2, 4 and 5, which match their runs, so nothing is flagged; the
    help line says what was skipped. Typed back, stimfile 3 is flagged."""
    from mrpytools.core.mrinit import _match_stim_files
    root = tutorial_like(tmp_path / "s")
    names, lines = run(root, ["1 2 3 4", "y"])
    assert names == [stim_name(1), stim_name(2), stim_name(3), stim_name(4)]
    i = lines.index(SS.HELP_LINES[0])
    assert lines[i - 5:i] == [
        "261211_stim01.mat->1 Time: 11-Dec-2026 10:15:00 Numvols: 20 Scan: 18 ",
        "261211_stim02.mat->2 Time: 11-Dec-2026 10:20:00 Numvols: 20 Scan: 18 ",
        "261211_stim03.mat Time: 11-Dec-2026 10:25:00 Numvols: 2 ",
        "261211_stim04.mat->3 Time: 11-Dec-2026 10:30:00 Numvols: 20 Scan: 18 ",
        "261211_stim05.mat->4 Time: 11-Dec-2026 10:35:00 Numvols: 20 Scan: 18 "]
    assert lines[i + 3:i + 6] == [
        "One number for each of the 4 scans of group Raw, e.g. [1 2 4 5] (the association shown "
        "above); -1 keeps a scan's current link.",
        "Scans 1, 2, 3 and 4 are not linked now: the stimfiles shown for them are a guess by order "
        "-- the stimfiles in order, one per scan, skipping 261211_stim03.mat (2 volumes, at most "
        "a tenth of scan 3's 20).",
        SS.PROMPT + "1 2 3 4"]
    assert lines[i + 6:i + 12] == [
        "261211_stim01.mat->1 Time: 11-Dec-2026 10:15:00 Numvols: 20 Scan: 18 ",
        "261211_stim02.mat->2 Time: 11-Dec-2026 10:20:00 Numvols: 20 Scan: 18 ",
        "261211_stim03.mat->3 Time: 11-Dec-2026 10:25:00 Numvols: 2 Scan: 18 ",
        "261211_stim04.mat->4 Time: 11-Dec-2026 10:30:00 Numvols: 20 Scan: 18 ",
        "261211_stim05.mat Time: 11-Dec-2026 10:35:00 Numvols: 20 ",
        "Scan 3 has 20 volumes, junk frames included, but 261211_stim03.mat counted 2 (a stopped "
        "run, missed volume pulses or another run's stimfile?)"]
    names, lines = run(root, ["y"])                    # (linked now: kept, scan 3 flagged)
    assert names == links(root) == [stim_name(k) for k in (1, 2, 3, 4)]
    assert [line for line in lines if FLAG_TEXT in line] == [flag_line(3, stim_name(3), 20, 2)]
    set_links(root, ["", "", "", ""])
    names, lines = run(root, ["y"])
    assert names == links(root) == [stim_name(k) for k in (1, 2, 4, 5)]
    assert not any(FLAG_TEXT in line for line in lines)
    # the same as mrInit's stimFile list (its popups' first entries)
    vols = [20.0, 20.0, 2.0, 20.0, 20.0]
    match = _match_stim_files([stim_name(k) for k in range(1, 6)], vols, [20.0] * 4)
    assert [m[0] for m in match] == names
    # the dialog: the same presets; stimfile 3 flagged in every popup
    set_links(root, ["", "", "", ""])
    open_session(root)
    v = new_view()
    d = SS.SetStimfileDialog(v)
    assert d.start == [0, 1, 3, 4] and d.skipped == [(2, 3, SS.Expectation(20.0))]
    assert d.entries[3] == "261211_stim03.mat: [2 vols] 11-Dec-2026 10:25:00"
    assert all(d.popup_entries(s) == d.entries[:3] + [d.entries[3] + " -- fewer than the scan's "
                                                      "20"] + d.entries[4:] for s in range(1, 5))
    assert d.defaults() == {f"stimfile0{s}": d.entries[k] for s, k in ((1, 1), (2, 2), (3, 4),
                                                                       (4, 5))}
    assert [d.scan_text(s) for s in range(1, 5)] == ["wedges cw: 20 volumes (not linked now)",
                                                     "wedges ccw: 20 volumes (not linked now)",
                                                     "rings: 20 volumes (not linked now)",
                                                     "localizer: 20 volumes (not linked now)"]
    assert "skipping any whose volumes are at most a tenth of its scan's" in d.rows()[0][3]
    values = dict(d.defaults(), stimfile03=d.popup_entries(3)[3])
    assert d.association(values) == [0, 1, 2, 4]
    assert d.apply(values) == [stim_name(k) for k in (1, 2, 3, 5)]
    mlr.reset()


def test_the_skip_compares_with_the_scan_the_stimfile_would_go_to(tmp_path):
    """A stimfile's count is compared with the totalFrames of the scan whose turn it is, not --
    as matchStimFiles does -- with the scan of its own position, which after a skip is another
    run, and past the last scan with none (accepted unchecked). Runs of 20, 20, 5 and 50 frames,
    stimfiles of 20, 1, 20, 5 and 50 volumes: here stimfile 2 is skipped (1 volume for scan 2's
    20) and each run gets its own; mrInit's rule compares stimfile 4 (5 volumes) with scan 4's 50
    and skips it, then takes stimfile 5 (past the last scan) for scan 3's 5 frames."""
    from mrpytools.core.mrinit import _match_stim_files
    root = tutorial_like(tmp_path / "s", volumes=(20, 1, 20, 5, 50), frames=(20, 20, 5, 50),
                         junk=(0,) * 4)
    vols = [20.0, 1.0, 20.0, 5.0, 50.0]
    match = _match_stim_files([stim_name(k) for k in range(1, 6)], vols, [20.0, 20.0, 5.0, 50.0])
    assert [m[0] for m in match] == [stim_name(1), stim_name(3), stim_name(5), "None"]
    names, lines = run(root, ["y"])
    assert names == [stim_name(k) for k in (1, 3, 4, 5)]
    assert not any(FLAG_TEXT in line for line in lines)         # (each run's own: no flag)
    assert ("Scans 1, 2, 3 and 4 are not linked now: the stimfiles shown for them are a guess by "
            "order -- the stimfiles in order, one per scan, skipping 261211_stim02.mat (1 volume, "
            "at most a tenth of scan 2's 20).") in lines


def test_a_stimfile_with_too_few_volumes_after_the_last_scan(tmp_path):
    """Four runs of 20 frames, stimfiles of 20, 1, 20, 20 and 2 volumes: the fifth, which would
    be scan 4's turn, is skipped too (mrInit's matchStimFiles takes it unchecked, past the last
    scan), so scan 4 gets no guess; the help line names both stimfiles skipped."""
    from mrpytools.core.mrinit import _match_stim_files
    root = tutorial_like(tmp_path / "s", volumes=(20, 1, 20, 20, 2), junk=(0,) * 4)
    match = _match_stim_files([stim_name(k) for k in range(1, 6)], [20.0, 1.0, 20.0, 20.0, 2.0],
                              [20.0] * 4)
    assert [m[0] for m in match] == [stim_name(k) for k in (1, 3, 4, 5)]
    names, lines = run(root, ["y"])
    assert names == [stim_name(1), stim_name(3), stim_name(4), ""]
    assert ("Scans 1, 2 and 3 are not linked now: the stimfiles shown for them are a guess by "
            "order -- the stimfiles in order, one per scan, skipping 261211_stim02.mat (1 volume, "
            "at most a tenth of scan 2's 20) and 261211_stim05.mat (2 volumes, at most a tenth of "
            "scan 4's 20).") in lines


def test_the_skip_keeps_links_and_turns(tmp_path):
    """Scans linked now keep their links -- a wrong one too, flagged (scan 1 on the stopped run's
    stimfile) -- and take their turn (scan n's turn; a scan linked now leaves its turn's stimfile
    unused); a skip at the turn of a scan after the last one not linked now changes no guess and
    is not named."""
    root = tutorial_like(tmp_path / "s")
    set_links(root, [stim_name(3), "", "", ""])
    names, lines = run(root, ["y"])
    assert names == [stim_name(k) for k in (3, 2, 4, 5)]
    i = lines.index(SS.HELP_LINES[0])
    assert lines[i - 1] == flag_line(1, stim_name(3), 20, 2)
    assert lines[i + 4] == ("Scans 2, 3 and 4 are not linked now: the stimfiles shown for them "
                            "are a guess by order -- the stimfiles in order, one per scan, "
                            "skipping 261211_stim03.mat (2 volumes, at most a tenth of scan 3's "
                            "20).")
    set_links(root, ["", "", stim_name(4), stim_name(5)])
    names, lines = run(root, ["y"])
    assert names == [stim_name(k) for k in (1, 2, 4, 5)]
    assert ("Scans 1 and 2 are not linked now: the stimfiles shown for them are a guess by order "
            "(scan n, the n-th stimfile).") in lines


def test_no_stimfile_shown_after_the_skip(tmp_path):
    """One run of 20 frames and one stimfile of 2 volumes: no guess (MATLAB's setStimfile
    guesses it); the help says why."""
    root = make_session(tmp_path / "s", frames=(20,), stimfiles={S1: (2.0, "x", None)},
                        extras=False)
    names, lines = run(root, ["y"])
    assert names == [""] and links(root) == [""]
    i = lines.index(SS.HELP_LINES[2])
    assert lines[i - 3] == "261204_stim01.mat Time: x Numvols: 2 "
    assert lines[i + 1:i + 3] == [
        "One number for the scan of group Raw, e.g. [0] (the association shown above); -1 keeps "
        "its current link.",
        "Scan 1 is not linked now, and no stimfile is shown for it: the guess by order skipped "
        "261204_stim01.mat (2 volumes, at most a tenth of scan 1's 20)."]


def test_a_stimfile_00_with_too_few_volumes_is_skipped_too(tmp_path):
    """The skip comes first: a stimfile numbered 00 with too few volumes takes no turn (one that
    can be the run's takes its turn and leaves that scan unlinked: test_a_stimfile_numbered_00)."""
    root = make_session(tmp_path / "s", frames=(20, 20),
                        stimfiles={"261204_stim00.mat": (1.0, "x", None), S1: (20.0, "y", None),
                                   S2: (20.0, "z", None)}, extras=False)
    names, _ = run(root, ["y"])
    assert names == [S1, S2]


# ----------------------------------------------------------------------------------------------
# the volume flag and the skip with volTrigRatio and totalJunkedFrames (review of 2026-12-06)
# ----------------------------------------------------------------------------------------------
def set_scan_values(root, ratios=None, junked=None):
    """Each scan of group 1's auxParam volTrigRatio (``ratios``: None leaves a scan without) and
    scanParams totalJunkedFrames (``junked``), saved -- as the lab's scripts set them (gru's
    dofmrigru.m, CNaP's changeVolTrigRatio.m and meJunkedFrames.m)."""
    from mrpytools.core.mlr import save_session
    open_session(root)
    v = new_view()
    n = int(view_get(v, "nScans", 1))
    for s in range(1, n + 1):
        if ratios is not None and ratios[s - 1] is not None:
            view_set(v, "auxParam", "volTrigRatio", ratios[s - 1], s, 1)
        if junked is not None and junked[s - 1] is not None:
            sp = view_get(v, "scanParams", s, 1)
            sp.totalJunkedFrames = float(junked[s - 1])
            view_set(v, "scanParams", sp, s, 1)
    save_session()
    delete_view(v)


def test_the_expectation_follows_mrtools_model_of_a_stimfile(tmp_path):
    """The pulses a complete run's stimfile counts: (totalFrames + totalJunkedFrames) /
    volTrigRatio -- getStimvol's model (volume = pulse*r-(r-1), then totalJunkedFrames and
    junkFrames out) --; totalFrames itself for a scan with neither; none (and why) for values
    that give none."""
    root = make_session(tmp_path / "s", frames=(20, 20, 20, 20), stimfiles={}, extras=False)
    set_scan_values(root, ratios=[1 / 30, 2.0, None, [2.0, 2.0]], junked=[4, None, 3, None])
    open_session(root)
    v = new_view()
    e1, why = SS.expectation(v, 1)
    assert why is None and e1 == SS.Expectation(20.0, 4.0, 1 / 30) and not e1.plain
    assert np.isclose(e1.pulses, 720.0)
    assert SS.expectation(v, 2)[0].pulses == 10.0
    assert SS.expectation(v, 3)[0] == SS.Expectation(20.0, 3.0, 1.0)
    e4, why = SS.expectation(v, 4)
    assert e4 is None and why == "its volTrigRatio is not one positive number ([2  2])"
    assert SS.Expectation(20.0).plain and SS.Expectation(20.0).pulses == 20.0
    # within a pulse of an expectation that is no whole number: no flag
    half = SS.Expectation(21.0, 0.0, 2.0)
    assert half.pulses == 10.5 and not half.differs(10) and not half.differs(11)
    assert half.differs(12) and SS.Expectation(20.0).differs(19.0)
    mlr.reset()


def test_no_flag_for_a_stimfile_that_fits_its_volume_pulses(tmp_path):
    """The lab's CNaP sessions: a volume pulse per slice (volTrigRatio 1/nslices) and 4 frames
    discarded before the file (totalJunkedFrames): a complete run's stimfile counts (frames + 4)
    * nslices pulses -- no flag (the plain comparison flagged every scan); one stopped early:
    flagged with the pulses it needs and why; mgl's ignored initial pulses named."""
    stim = {S1: (480.0, "a", None), S2: (450.0, "b", None)}     # (236 + 4) * 2 pulses: 480
    root = make_session(tmp_path / "s", frames=(236, 236), stimfiles=stim, extras=False)
    set_scan_values(root, ratios=[1 / 2, 1 / 2], junked=[4, 4])
    names, lines = run(root, ["y"])
    assert names == [S1, S2]
    i = lines.index(SS.HELP_LINES[0])
    assert not any(l.startswith("Scan 1 ") for l in lines[:i])
    assert lines[i - 1] == (
        "Scan 2 has 236 volumes, junk frames included, plus 4 discarded before (totalJunkedFrames), "
        "at 2 volume pulses per volume (volTrigRatio 0.5): its stimfile should count 480 volume "
        f"pulses, but {S2} counted 450 (a stopped run, missed volume pulses or another run's "
        "stimfile?)")
    open_session(root)
    v = new_view()
    sfs = SS.get_stim_files(view_get(v, "etcDir"))
    assert SS.volume_mismatches(v, sfs, [0, 1]) == [(2, 1, 450.0, 480.0)]
    d = SS.SetStimfileDialog(v)
    assert d.popup_entries(1)[1:] == [d.entries[1], d.entries[2] + " -- fewer than the 480 "
                                                                   "volume pulses the scan needs"]
    mlr.reset()
    # a stimfile whose mgl ignored its first pulses (myscreen.ignoredInitialVols): said
    ms = MatStruct(volnum=440.0, starttime="b", ignoredInitialVols=10.0, ignoreInitialVols=0.0)
    matfile.savemat(os.path.join(root, "Etc", S2), {"myscreen": ms})
    names, lines = run(root, ["q"])
    assert any(l.endswith("(a stopped run, missed volume pulses or another run's stimfile?) -- "
                          "mgl ignored the run's first 10 volume pulses (ignoreInitialVols) and "
                          "did not count them") for l in lines)


def test_a_volume_trigger_ratio_above_one_and_the_skip(tmp_path):
    """tSense (volTrigRatio 2: two volumes per pulse): a complete run of 20 frames counts 10
    pulses; the skip compares with those 10 (a stimfile of 1 pulse is skipped, one of 2 is not:
    at most a tenth of 10 is 1), and its help line says so."""
    stim = {S1: (10.0, "a", None), S2: (1.0, "b", None), S3: (10.0, "c", None)}
    root = make_session(tmp_path / "s", frames=(20, 20), stimfiles=stim, extras=False)
    set_scan_values(root, ratios=[2.0, 2.0])
    names, lines = run(root, ["y"])
    assert names == [S1, S3]
    assert not any("counted" in l for l in lines)
    assert ("Scans 1 and 2 are not linked now: the stimfiles shown for them are a guess by order "
            "-- the stimfiles in order, one per scan, skipping 261204_stim02.mat (1 volume pulse, "
            "at most a tenth of the 10 scan 2 needs).") in lines
    # without the ratio, the same stimfiles are a tenth or less of 20 frames
    root2 = make_session(tmp_path / "t", frames=(20, 20), stimfiles=stim, extras=False)
    names, lines = run(root2, ["y"])
    assert names == [S1, S3]
    assert ("Scan 1 has 20 volumes, junk frames included, but 261204_stim01.mat counted 10 (a "
            "stopped run, missed volume pulses or another run's stimfile?)") in lines


def test_a_scan_whose_values_give_no_expectation_is_not_flagged(tmp_path):
    """A volTrigRatio that is not one positive number: the scan's stimfile is not compared --
    said, with why -- and never skipped."""
    stim = {S1: (3.0, "a", None)}
    root = make_session(tmp_path / "s", frames=(20,), stimfiles=stim, extras=False)
    set_scan_values(root, ratios=[[2.0, 2.0]])
    names, lines = run(root, ["y"])
    assert names == [S1]                                  # (3 of 20, but not skipped)
    assert ("Scan 1: the 3 volume pulses 261204_stim01.mat counted are not compared with the "
            "scan, as its volTrigRatio is not one positive number ([2  2])") in lines
    assert not any("junk frames included" in l for l in lines)
