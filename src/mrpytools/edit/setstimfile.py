"""setStimfile (the lab's gru repository, gru/mrTools/setStimfile.m -- not part of mrTools): link
mgl stimfiles -- ``Etc/yymmdd_stimNN.mat`` -- to the scans of a session's first group (Raw).

MATLAB's setStimfile, typed in the session folder: groupInfo('Raw'), then one line per stimfile
of Etc -- ``name->scans Time: start (End: end) Numvols: N Scan: nFrames...`` for a linked one,
``name Time: ...`` otherwise -- and the question 'Enter association array or (y to accept
current, q to quit): ' until y (q quits without saving); any other answer, str2num'd, is the new
association (one stimfile number per scan, 0 for none), listed again. Then every scan of group 1
gets its stimfile (viewSet stimFileName) and mrSession.mat is saved.

Three ways in:

* ``mrpytools set-stimfile [session]`` (cli.py, :func:`terminal_main`): the same in the terminal;
* :func:`set_stimfile` for scripts: as MATLAB's, or -- given ``association`` -- the listing, and
  the association applied without a question;
* Edit > Scan > Set Stimfiles... in the mrLoadRet window (port only; plugins/builtin.py
  'setStimfile'): :class:`SetStimfileDialog`, Qt-free, shown through ``mlr.ui.params_dialog``.

Fixed by default -- an interactive tool, so no switch reproduces MATLAB; MATLAB's texts are kept
wherever the behaviour is the same (docs/differences.md, "setStimfile: linking stimfiles to
scans"):

* A scan linked now to something that is no mgl stimfile listed in Etc -- an event-times, AFNI
  or stimvol file of Etc (viewGet's stimfile types), a file in a folder of Etc, a link stored with
  a full path, several files -- keeps its link (:data:`KEEP`) unless another stimfile is chosen
  for it: -1 in the help's example, a line 'Scan 4 keeps its link events_run04.mat (not an mgl
  stimfile listed above)' in the listing, 'Keep: <link>' preset in the dialog. MATLAB's start
  (setStimfile.m:46-59) gives such a scan the scanNum-th stimfile, or none -- a link in a folder
  or with a full path the top-level stimfile of the same name, as it compares the last path
  component only -- and y saves that: the link replaced or removed without a word. A link counts
  as a listed stimfile only when it is the file name of one of them, or that name without its
  '.mat' (MATLAB's stripext rule: y then saves the name with '.mat', which MATLAB's loader needs).
* -1 keeps a scan's current link, in an answer and in a script's association (a scan not linked
  now stays unlinked); the help says so. The stimfile shown for a scan not linked now is a guess
  by order (setStimfile.m:55-56; here skipping the stimfiles with too few volumes: below): the
  help says which scans that is, the dialog adds '(not linked now)' to their text rows.
* 0 always means no stimfile. MATLAB's save links a stimfile numbered 00 to every scan given 0
  (``find(0 == stimFileNums)``, setStimfile.m:88), and its start links it by order. Here the
  by-order rule leaves that scan unlinked, a scan linked to it now shows -1 in the help's example
  (never a 0 that would mean the file), and the help says how to choose it: in the dialog, or by
  its name in a script.
* Enter (an empty answer) asks again; MATLAB's ``while (r ~= 'y')`` ends with r = '' and saves the
  association shown.
* y, Y, yes (any case) save; q, Q, quit quit. MATLAB saves on any answer holding a 'y' ('ny', '[1
  y]': the char comparison is elementwise), quits on 'q', 'qq', ..., and str2num's 'Y' and 'Q'
  into [] -- every scan unlinked.
* An answer that is no array of numbers is refused with a message and the association kept;
  MATLAB's str2num gives [], the listing shows every scan unlinked, and y saves that.
* Numbers that are no stimfile's are named and the answer refused; MATLAB unlinks those scans
  without a word.
* An array whose length is not the number of scans is refused (the help says: one number per
  scan, 0 for none); MATLAB unlinks the scans past its end and lists the extra numbers.
* The number of a stimfile is the two digits the pattern matched; MATLAB takes characters 12-13 of
  the name, ``str2num(name(12:13))``, which for a name with a prefix are no number
  ('x261204_stim05.mat': 'm0', and the assignment of str2num's [] errors) or the wrong digits
  ('subj01_261204_stim03.mat': 4, from the date).
* Two stimfiles with the same number (261204_stim01.mat and 261205_stim01.mat: a session past
  midnight): the association holds files, not numbers, so each file is listed with its own scans,
  and the start's links and its order are kept per file; a typed number two files share is
  refused as ambiguous. MATLAB lists both files with the scans of either, and its save passes
  both names to viewSet (``stimFileNames{whichStimFile}``, setStimfile.m:88-92), whose
  getScanAndGroup (viewSet.m:2702-2716) reads the second name as the scan and the scan number as
  the group: for a scan whose number is at most the number of groups, ``nscans >= <the name>``
  compares character codes and is false, so the scan keeps its old link without a word; for a
  larger one viewGet(view,'nscans',<scan number>) indexes a group that does not exist
  (viewSet.m:363) and setStimfile stops with 'Index exceeds the number of array elements' --
  after the scans before it were each set and saved (viewSet.m:372).
* A stimfile without ``myscreen``, or one that cannot be read, is listed with a note; MATLAB's
  listStimfiles errors -- or, after a file that has myscreen, prints that file's times (load
  keeps the earlier variable). AppleDouble files ('._<name>', macOS's metadata beside a file on a
  disk not formatted by Apple) are no stimfiles (MATLAB: an error).
* A group 1 without scans: a message (MATLAB: an error at setStimfile.m:65, scanStimFileNums
  undefined).
* Volume counts checked (port only, the user's request of 2026-12-06). mgl counts every volume
  pulse it receives (tickScreen.m:63-72: myscreen.volnum, junk frames included; only the
  ignoreInitialVols / prescan pulses are not counted), so for a complete run a stimfile's
  myscreen.volnum is the pulses mrTools' own model of a stimfile gives its scan
  (:class:`Expectation`): the scan's totalFrames -- the frames of the file, junk frames included
  --, or, for a scan with totalJunkedFrames (frames discarded before the file) or a volTrigRatio
  (volumes per pulse: tSense, a pulse per slice), ``(totalFrames + totalJunkedFrames) /
  volTrigRatio`` -- what getStimvol assumes when it turns pulse numbers into frames
  (getStimvol.m:291-353) --, while listStimfiles' 'Scan:' prints the scans' nFrames, after the
  junk frames. A scan whose stimfile (linked, or the by-order guess) counted another number is
  flagged: a line after the stimfiles' (:func:`list_stimfiles`; 'Scan 3 has 128 volumes, junk
  frames included, but 261211_stim03.mat counted 9 (...)', with totalJunkedFrames or a
  volTrigRatio '... its stimfile should count 3000 volume pulses, but ...'), and in the dialog
  each popup entry whose stimfile does not match its scan ends '-- fewer than the scan's 128' /
  '-- more than ...'. A stimfile without a count (no myscreen, no volnum) and a kept link (event
  times, AFNI, stimvol files) are never flagged (:func:`volume_mismatches`); a scan whose values
  give no expectation (a volTrigRatio that is not one positive number, ...) is not compared, and
  the listing says why (:func:`volume_unchecked`).
* The by-order guess skips a stimfile that cannot be its run's (port only, 2026-12-06), by mrInit's
  rule for its stimFile list (mrInit.m matchStimFiles; core/mrinit.py ``_match_stim_files``): at
  most a tenth of the pulses the run needs (its totalFrames, or the expectation above: mrInit
  knows neither totalJunkedFrames nor volTrigRatio) -- a run stopped after a few volumes, a test
  start --; the stimfiles left pair with the scans in order. MATLAB's setStimfile takes the
  scanNum-th stimfile whatever it holds, so one stopped run shifts every later guess. The count
  is compared with the scan the stimfile would be paired with (matchStimFiles compares the i-th
  stimfile with the i-th scan, which after a skip is another run, and accepts any stimfile past
  the last scan unchecked); a stimfile without a count is never skipped
  (:func:`initial_association`).
* The links are set in memory and mrSession.mat saved once: MATLAB's viewSet stimFileName saves
  after each scan, and saveSession once more -- the same file in the end, but here
  mrSession.mat.bak keeps the session as it was before. A session open read-only refuses before
  anything is printed or asked (MATLAB has no read-only mode).
* Also: ranges ('1:3', '[1:3 0]') as MATLAB's str2num reads them (core/mlrutil.py str2num refuses
  ranges; here a range of number literals of up to RANGE_LIMIT values, and an operator only where
  one of its operands is a single number, so that no answer can make a large array), a fourth
  help line saying how many numbers are needed, end of input (Ctrl-D) quits without saving, the
  stimfiles are read once (MATLAB reloads each at every listing), and the session folder is an
  argument (MATLAB's is pwd).
"""

from __future__ import annotations

import builtins
import os
import re
import shlex
import sys
import warnings
from dataclasses import dataclass, field

import numpy as np

from ..core.mlr import mlr
from ..core.mlrutil import get_last_dir
from ..core.ui import UserInterface
from ..core.view import view_get, view_set
from ..io.matfile import MatStruct, MatStructArray, is_empty
from ..mlab import num2str, sprintf_i

__all__ = ["Stimfile", "SetStimfileDialog", "TerminalUI", "STIMFILE_PATTERN", "PROMPT",
           "HELP_LINES", "RANGE_LIMIT", "KEEP", "KEEP_NUMBER", "FEWER_LINE", "MORE_LINE",
           "PULSES_LINE", "FEWER_ENTRY", "MORE_ENTRY", "FEWER_PULSES_ENTRY", "MORE_PULSES_ENTRY",
           "Expectation", "expectation", "get_stim_files", "stored_links", "current_association",
           "initial_association", "volume_mismatches", "volume_unchecked", "list_stimfiles",
           "parse_association", "given_association", "apply_association", "set_stimfile",
           "set_stimfiles_command", "terminal_main"]

#: getStimFiles' pattern (setStimfile.m:170), matched anywhere in the name as MATLAB's regexp;
#: the group is the stimfile's number (MATLAB reads name(12:13) instead: module docstring)
STIMFILE_PATTERN = re.compile(r"\d\d\d\d\d\d_\w\w\w\w(\d\d).mat", re.ASCII)

#: setStimfile.m:71 and :76
PROMPT = "Enter association array or (y to accept current, q to quit): "

#: setStimfile.m:68-70
HELP_LINES = ("To change the association, make an array that contains the",
              "stimfile number associated with each scan. Enter a 0 for a",
              "scan that is not associated with any stimfile.")

#: the most values a range in an answer may make ('1:3' in an association array)
RANGE_LIMIT = 10_000

#: what a refused answer adds (port)
UNCHANGED = "The association shown above is unchanged (y saves it, q quits without saving)."

#: the dialog's entry for no stimfile
NONE_ENTRY = "None"

#: the dialog's entry that keeps a scan's current link: 'Keep: <its link>'
KEEP_ENTRY = "Keep: {}"

#: the number that keeps a scan's current link, in an answer or a script's association (port)
KEEP_NUMBER = -1

#: the listing's line for a scan whose stimfile counted fewer volumes than the scan has, junk
#: frames included (port: :func:`volume_mismatches`); {frames}: '128 volumes' ('1 volume'),
#: {volumes}: the stimfile's count -- the numbers as sprintf('%i') writes them
FEWER_LINE = ("Scan {scan} has {frames}, junk frames included, but {name} counted {volumes} (a "
              "stopped run, missed volume pulses or another run's stimfile?)")

#: ... and for more volumes than the scan has
MORE_LINE = ("Scan {scan} has {frames}, junk frames included, but {name} counted {volumes} "
             "(extra volume pulses or another run's stimfile?)")

#: the end of those lines, in the parentheses
FEWER_WHY = "a stopped run, missed volume pulses or another run's stimfile?"
MORE_WHY = "extra volume pulses or another run's stimfile?"

#: the line for a scan with totalJunkedFrames or a volTrigRatio (port: :class:`Expectation`):
#: {how} e.g. 'plus 4 discarded before (totalJunkedFrames), at 30 volume pulses per volume
#: (volTrigRatio 0.033333)', {pulses} the pulses a complete run counts, {why} FEWER_WHY/MORE_WHY
PULSES_LINE = ("Scan {scan} has {frames}, junk frames included, {how}: its stimfile should count "
               "{pulses} volume pulses, but {name} counted {volumes} ({why})")

#: the dialog's popup entry of a stimfile that counted fewer volumes than the popup's scan has
FEWER_ENTRY = "{entry} -- fewer than the scan's {frames}"

#: ... and more
MORE_ENTRY = "{entry} -- more than the scan's {frames}"

#: ... for a scan with totalJunkedFrames or a volTrigRatio: the pulses it needs
FEWER_PULSES_ENTRY = "{entry} -- fewer than the {pulses} volume pulses the scan needs"
MORE_PULSES_ENTRY = "{entry} -- more than the {pulses} volume pulses the scan needs"

_YES = ("y", "yes")
_QUIT = ("q", "quit")
_GROUP = 1                  # setStimfile links the scans of group 1 (viewGet(view,'nScans',1), ...)


class _Keep:
    """The association's entry for a scan that keeps the link it has now (port): a link that is
    no mgl stimfile listed in Etc (module docstring). :func:`apply_association` leaves such a scan
    as it is. The one instance is :data:`KEEP`."""
    __slots__ = ()

    def __repr__(self):
        return "KEEP"

    def __reduce__(self):
        return "KEEP"


#: an association entry: the scan keeps its current link (port)
KEEP = _Keep()


# ----------------------------------------------------------------------------------------------
# MATLAB's sprintf of a value
# ----------------------------------------------------------------------------------------------
def _text(x) -> str:
    """sprintf('%s', x) of a myscreen field or a description: text as it is, nothing for an
    empty value, a number as num2str writes it (MATLAB would print a number's character code:
    mgl's times are always text)."""
    if isinstance(x, str):
        return x
    if x is None or is_empty(x):
        return ""
    try:
        return num2str(np.asarray(x, dtype=float))
    except (TypeError, ValueError):
        return str(x)


def _int_text(x) -> str:
    """sprintf('%i', x) of a scalar (mlab.sprintf_i; its first element for an array), '' for an
    empty value."""
    if x is None or is_empty(x):
        return ""
    try:
        return sprintf_i(x)
    except (TypeError, ValueError):
        return str(x)


def _number_text(x) -> str:
    """A number of an answer in a message: an integer as such, anything else as num2str."""
    x = float(x)
    if np.isfinite(x) and x == np.trunc(x):
        return "%d" % x
    return num2str(x)


def _count(x):
    """A volume count -- myscreen.volnum, viewGet totalFrames -- as a float: one finite real
    number (logical, integer or double); None for anything else (empty, text, several values,
    NaN, Inf)."""
    if x is None or isinstance(x, str) or is_empty(x):
        return None
    try:
        a = np.asarray(x)
    except (TypeError, ValueError):
        return None
    if a.dtype.kind not in "biuf" or a.size != 1:
        return None
    value = float(a.ravel()[0])
    return value if np.isfinite(value) else None


def _volumes_text(x) -> str:
    """'128 volumes', '1 volume' (the number as sprintf('%i') writes it)."""
    return f"{_int_text(x)} volume{'' if x == 1 else 's'}"


def _and_list(items) -> str:
    """'1', '1 and 2', '1, 2 and 3'."""
    items = [str(x) for x in items]
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


# ----------------------------------------------------------------------------------------------
# the stimfiles of Etc
# ----------------------------------------------------------------------------------------------
@dataclass
class Stimfile:
    """One stimfile of Etc: its file name, its number and the fields of its ``myscreen`` that
    listStimfiles prints (``starttime``, ``endtime``, ``volnum``: those the file has), or a
    ``note`` saying why there are none ('no myscreen variable: ...', 'could not be read: ...')."""
    name: str
    number: int
    fields: dict = field(default_factory=dict)
    note: str = ""

    @property
    def volumes(self):
        """The volumes the stimulus program counted -- myscreen.volnum: mgl adds one for every
        volume pulse it receives, junk frames included (tickScreen.m:63-72; the pulses its
        ignoreInitialVols setting or a prescan ignores are not counted) -- as a float, or None
        when the file has no count (no myscreen, no volnum, not one finite number)."""
        if self.note or "volnum" not in self.fields:
            return None
        return _count(self.fields["volnum"])

    @property
    def ignored(self) -> int:
        """The volume pulses mgl ignored at the start of the run and did not count in volnum --
        its ignoreInitialVols setting (initScreen.m:217-220 keeps it as
        myscreen.ignoredInitialVols, tickScreen.m:64-68 counts it down): ignoredInitialVols less
        what was left of ignoreInitialVols at the end, as the lab's dofmricni reads it; 0 when the
        file says none (or a prescan's -1)."""
        start = _count(self.fields.get("ignoredInitialVols"))
        left = _count(self.fields.get("ignoreInitialVols")) or 0.0
        if start is None or start - left <= 0:
            return 0
        return int(start - left)

    def listing_text(self) -> str:
        """listStimfiles' stimfileStr (setStimfile.m:133-142): 'Time: <starttime> ', '(End:
        <endtime>) ', 'Numvols: <volnum> ' -- each when myscreen has the field; the note in
        parentheses for a file without myscreen (port: MATLAB errors)."""
        if self.note:
            return f"({self.note}) "
        s = ""
        if "starttime" in self.fields:
            s += f"Time: {_text(self.fields['starttime'])} "
        if "endtime" in self.fields:
            s += f"(End: {_text(self.fields['endtime'])}) "
        if "volnum" in self.fields:
            s += f"Numvols: {_int_text(self.fields['volnum'])} "
        return s

    def entry_text(self) -> str:
        """The dialog's entry for it: '<name>: [<volnum> vols] <starttime> (End: <endtime>)', the
        text of mrInit's stimFile popup (mrInit.m getStimFiles, :378-393; its trailing blank
        left out), or '<name>: (<note>)'."""
        if self.note:
            return f"{self.name}: ({self.note})"
        s = ""
        if "volnum" in self.fields:
            s += f"[{_int_text(self.fields['volnum'])} vols] "
        if "starttime" in self.fields:
            s += f"{_text(self.fields['starttime'])} "
        if "endtime" in self.fields:
            s += f"(End: {_text(self.fields['endtime'])}) "
        return f"{self.name}: {s}".rstrip()


def _reason(e) -> str:
    """An exception as a short text for a note."""
    text = f"{type(e).__name__}: {e}" if str(e) else type(e).__name__
    return text if len(text) <= 100 else text[:97] + "..."


def _read_stimfile(path, name, number) -> Stimfile:
    """The stimfile at ``path`` with the myscreen fields listStimfiles prints (setStimfile.m:131-
    142; only ``myscreen`` is read), or a note when it has no myscreen or cannot be read."""
    from ..io.matfile import loadmat
    try:
        variables = loadmat(path, variable_names=["myscreen"])
    except Exception as e:  # noqa: BLE001  (listed with a note: MATLAB's load errors)
        return Stimfile(name, number, {}, f"could not be read: {_reason(e)}")
    if "myscreen" not in variables:
        return Stimfile(name, number, {}, "no myscreen variable: not an mgl stimfile")
    ms = variables["myscreen"]
    if isinstance(ms, MatStructArray):
        ms = ms[0] if len(ms) else None
    fields = {}
    if isinstance(ms, MatStruct):
        # (the listing prints starttime, endtime, volnum; the volume flag reads mgl's ignored
        # initial pulses: Stimfile.ignored)
        for f in ("starttime", "endtime", "volnum", "ignoredInitialVols", "ignoreInitialVols"):
            if f in ms:
                fields[f] = ms[f]
    return Stimfile(name, number, fields)


def get_stim_files(etc_dir) -> list:
    """getStimFiles (setStimfile.m:163-175) with what listStimfiles loads of each file (:131-
    142): the files of ``etc_dir`` whose names match '\\d\\d\\d\\d\\d\\d_\\w\\w\\w\\w\\d\\d.mat'
    anywhere (:data:`STIMFILE_PATTERN`), in the order MATLAB's dir lists them (sorted), each a
    :class:`Stimfile` with its number and its myscreen's starttime, endtime and volnum; [] when
    the folder does not exist or holds none.

    Deviations (module docstring): the number is the match's two digits (MATLAB's name(12:13)
    errors or misreads a name with a prefix); a file without myscreen, or one that cannot be
    read, is listed with a note (MATLAB errors, or prints the times of the file before it); a
    folder of such a name and AppleDouble files ('._<name>') are left out (MATLAB errors); each
    file is read once (MATLAB loads them again at every listing)."""
    if not etc_dir:
        return []
    try:
        names = sorted(os.listdir(etc_dir))
    except OSError:
        return []
    out = []
    for name in names:
        match = STIMFILE_PATTERN.search(name)
        if match is None or name.startswith("._"):
            continue
        path = os.path.join(etc_dir, name)
        if not os.path.isfile(path):
            continue
        out.append(_read_stimfile(path, name, int(match.group(1))))
    return out


def _numbers(association, stimfiles) -> list:
    """The number of each scan's entry in the help's example: the stimfile's number, 0 for none,
    -1 for :data:`KEEP` -- and -1 for a stimfile numbered 00, which can be there only as the
    scan's current link (the by-order rule leaves it out) and which a 0 would not choose."""
    out = []
    for a in association:
        if a is None:
            out.append(0)
        elif a is KEEP or stimfiles[a].number == 0:
            out.append(KEEP_NUMBER)
        else:
            out.append(stimfiles[a].number)
    return out


# ----------------------------------------------------------------------------------------------
# the association
# ----------------------------------------------------------------------------------------------
def _n_scans(v, group=_GROUP) -> int:
    """viewGet(view,'nScans',group) -- 0 when the session has no such group."""
    if int(view_get(v, "numberOfGroups") or 0) < group:
        return 0
    return int(view_get(v, "nScans", group) or 0)


def _flat(x) -> list:
    """The elements of a cell, its cells' elements in turn (cellArray(x,-1)); a lone value as a
    one-element list; None gives []."""
    if x is None:
        return []
    if isinstance(x, (list, tuple)) or (isinstance(x, np.ndarray) and x.dtype == object):
        items = list(x) if isinstance(x, (list, tuple)) else list(x.ravel(order="F"))
        return [y for item in items for y in _flat(item)]
    return [x]


def stored_links(v, scan, group=_GROUP) -> list:
    """The stimfile links of scan ``scan`` as stored -- its auxParams stimFileName (viewGet
    'auxParam', without viewGet stimFileName's Etc folder), those of its original scans for a
    scan made from others --: [] for none, one text, or several (a scan copied with the links of
    its originals)."""
    val = view_get(v, "auxParam", "stimFileName", scan, group)
    return [_text(x) for x in _flat(val) if not is_empty(x)]


def _listed(link, names):
    """The index in ``names`` (the stimfiles of Etc) of the stimfile a stored link is, or None: a
    link is one of them when it is its file name with no folder -- or that name without its
    '.mat' (MATLAB's ``stripext(getLastDir(link)) + '.mat'``, kept for a name without any
    extension). A link in a folder of Etc ('sub/261204_stim01.mat') or stored with a full path is
    no listed stimfile, whatever its last component (MATLAB compares that component only)."""
    if not link or link != get_last_dir(link):
        return None
    if link in names:
        return names.index(link)
    if "." not in link and link + ".mat" in names:
        return names.index(link + ".mat")
    return None


def current_association(v, stimfiles, group=_GROUP) -> list:
    """Each scan of ``group`` as it is linked now: the index in ``stimfiles`` of the stimfile it
    is linked to (:func:`_listed`), None for no link, :data:`KEEP` for a link that is no listed
    stimfile -- an event-times, AFNI or stimvol file, a file in a folder of Etc, a full path,
    several files (port; MATLAB's start sends such a scan to the by-order rule)."""
    names = [sf.name for sf in stimfiles]
    out = []
    for s in range(1, _n_scans(v, group) + 1):
        links = stored_links(v, s, group)
        if not links:
            out.append(None)
            continue
        which = _listed(links[0], names) if len(links) == 1 else None
        out.append(KEEP if which is None else which)
    return out


def initial_association(v, stimfiles, group=_GROUP) -> list:
    """The association setStimfile starts with (setStimfile.m:40-61), one entry per scan of
    ``group``: the scan's current stimfile when it has exactly one and that one is a file of the
    list (:func:`current_association`), else the scanNum-th stimfile of the list -- here the
    scanNum-th of those the by-order rule does not skip (below) --, else none. An entry is the
    index of the stimfile in ``stimfiles`` (0-based), None, or :data:`KEEP` (MATLAB keeps the
    stimfile's number, 0 for none: the same unless two stimfiles share a number -- module
    docstring).

    Deviations (module docstring): a scan linked to something that is no listed stimfile keeps
    its link (:data:`KEEP`; MATLAB takes the by-order rule for it, and for a link in a folder or
    with a full path the top-level file of the same name); the by-order rule leaves a scan
    unlinked where it would give a stimfile numbered 00 (MATLAB links it); and it skips a
    stimfile with too few volumes for the scan it would go to, as mrInit's stimFile list does
    (:func:`_by_order`; MATLAB's setStimfile skips none)."""
    return _start(v, stimfiles, group)[0]


def _total_frames(v, scan, group=_GROUP):
    """viewGet(view,'totalFrames',scan,group) -- the volumes of the scan's file, junk frames
    included -- as a float, or None."""
    return _count(view_get(v, "totalFrames", scan, group))


@dataclass(frozen=True)
class Expectation:
    """The volume pulses a complete run's stimfile counts for a scan, by mrTools' own model of a
    stimfile and its scan: getStimvol takes a stimfile's volume numbers as pulse numbers, turns
    them into volumes with volTrigRatio -- volumes per pulse, ``v*r-(r-1)`` (getStimvol.m:291-310;
    dofmrigru.m sets it from the acquisition: tSense, multi-shot; the lab's CNaP scripts set
    1/nslices for a pulse per slice) -- and subtracts totalJunkedFrames (frames discarded before
    the scan's file was made: CNaP's meJunkedFrames sets 4) and junkFrames (getStimvol.m:344-353
    with loadScan.m:117-128). So pulse 1 is the first of totalJunkedFrames + totalFrames volumes,
    and a complete run counts ``(totalFrames + totalJunkedFrames) / volTrigRatio`` pulses. Pulses
    mgl ignored at the start (its ignoreInitialVols: not counted in volnum, tickScreen.m:64-68)
    come before pulse 1 there, so they are not part of it."""
    frames: float                       # totalFrames: the file's frames, junk frames included
    junked: float = 0.0                 # totalJunkedFrames
    ratio: float = 1.0                  # volTrigRatio: volumes per volume pulse

    @property
    def pulses(self) -> float:
        return (self.frames + self.junked) / self.ratio

    @property
    def plain(self) -> bool:
        """No totalJunkedFrames, one pulse per volume: the expectation is totalFrames."""
        return self.junked == 0 and self.ratio == 1

    def differs(self, volumes) -> bool:
        """Whether ``volumes`` pulses cannot be a complete run's: another number (within less
        than one pulse of an expectation that is no whole number)."""
        p = self.pulses
        return abs(volumes - p) >= 1 if p != round(p) else volumes != p


def _number(x) -> str:
    """A number as %d when whole, else as num2str."""
    x = float(x)
    return "%d" % x if np.isfinite(x) and x == np.trunc(x) else num2str(x)


def _values_text(x) -> str:
    try:
        return "[" + num2str(np.ravel(np.asarray(x, dtype=float))) + "]"
    except (TypeError, ValueError):
        return repr(x)


def expectation(v, scan, group=_GROUP) -> tuple:
    """``(Expectation, None)`` for scan ``scan`` of ``group`` -- its totalFrames, totalJunkedFrames
    (viewGet: 0 when none) and volTrigRatio (viewGet 'auxParam': 1 when none) --, or ``(None,
    why)`` when the scan's values do not give one: no totalFrames, a totalJunkedFrames of
    several different numbers, a volTrigRatio that is not one positive number (port)."""
    frames = _total_frames(v, scan, group)
    if frames is None:
        return None, "it has no totalFrames"
    tj = view_get(v, "totalJunkedFrames", scan, group)
    junked = 0.0
    if tj is not None and not is_empty(tj):
        try:
            values = np.unique(np.ravel(np.asarray(tj, dtype=float)))
        except (TypeError, ValueError):
            values = np.array([np.nan, np.nan])
        if values.size != 1 or not np.isfinite(values[0]) or values[0] < 0:
            return None, f"its totalJunkedFrames is not one number ({_values_text(tj)})"
        junked = float(values[0])
    raw = view_get(v, "auxParam", "volTrigRatio", scan, group)
    ratio = 1.0
    if raw is not None and not is_empty(raw):
        ratio = _count(raw)
        if ratio is None or ratio <= 0:
            return None, f"its volTrigRatio is not one positive number ({_values_text(raw)})"
    return Expectation(frames, junked, ratio), None


def _too_few(stimfile, expected) -> bool:
    """mrInit's test of a stimfile for a scan (mrInit.m matchStimFiles: kept when
    ``stimFileVols(i) > totalFrames{i}/10``, 'just to reject stimfiles with only a few volumes':
    with tSense etc. a run may have more frames than volume pulses): whether its count is at
    most a tenth of the pulses the scan needs (:class:`Expectation`: the scan's totalFrames when
    it has no totalJunkedFrames and no volTrigRatio, mrInit's comparison; with them, mrTools'
    model of the pulses -- mrInit knows neither). A stimfile without a count, or a scan without
    an expectation, is never too few: nothing says the stimfile cannot be the run's, and the guess
    stays MATLAB setStimfile's (mrInit lists no file without myscreen, and gives a myscreen
    without volnum the count NaN, which fails its comparison, so its list passes over it)."""
    volumes = stimfile.volumes
    return volumes is not None and expected is not None and volumes <= expected.pulses / 10


def _by_order(v, stimfiles, group=_GROUP) -> tuple:
    """The by-order rule (setStimfile.m:55-56, 'the stimfile that matches the scanNum'), with
    mrInit's skip (port): the stimfiles in order, one for each scan in order, each stimfile whose
    count is at most a tenth of the pulses the scan it would go to needs passed over
    (:func:`_too_few`) -- compared with that scan, where matchStimFiles (mrInit.m:319-341)
    compares the i-th stimfile with the i-th scan whatever scan it pairs with (after a skip, the
    next run's frames; past the last scan, nothing: accepted unchecked). Without a skip: scan n,
    the n-th stimfile, MATLAB's rule. Every scan takes its turn, linked now or not (MATLAB's
    rule numbers by scan: a scan linked now uses its link, its turn's stimfile goes unused).

    Returns (the stimfile index for each scan of ``group`` -- None once the stimfiles have run
    out --, the stimfiles passed over: (index, the scan whose turn it was, that scan's
    :class:`Expectation`))."""
    proposals, skipped = [], []
    k = 0
    for s in range(1, _n_scans(v, group) + 1):
        expected = expectation(v, s, group)[0]
        while k < len(stimfiles) and _too_few(stimfiles[k], expected):
            skipped.append((k, s, expected))
            k += 1
        proposals.append(k if k < len(stimfiles) else None)
        k += 1
    return proposals, skipped


def _start(v, stimfiles, group=_GROUP) -> tuple:
    """(:func:`initial_association`, the stimfiles :func:`_by_order` passed over)."""
    proposals, skipped = _by_order(v, stimfiles, group)
    out = []
    for s, entry in enumerate(current_association(v, stimfiles, group), 1):
        p = proposals[s - 1]
        if entry is None and p is not None and stimfiles[p].number != 0:
            entry = p                                # (no link now: a guess by order)
        out.append(entry)
    return out, skipped


def _guesses(current, start) -> list:
    """The scans (1-based) not linked now whose start comes from the by-order rule."""
    return [s for s, (c, a) in enumerate(zip(current, start), 1) if c is None and a is not None]


def volume_mismatches(v, stimfiles, association, group=_GROUP) -> list:
    """The scans of ``group`` whose stimfile in ``association`` counted another number of
    volume pulses than the scan needs (port): (scan, stimfile index, the stimfile's count, the
    pulses the scan needs) for each, in scan order. mgl counts every volume pulse of the run,
    junk frames included (:attr:`Stimfile.volumes`); the pulses a scan needs are mrTools' model
    of its stimfile (:class:`Expectation`): its totalFrames -- the file's frames, junk frames
    included, not the nFrames listStimfiles prints after 'Scan:' -- when it has neither
    totalJunkedFrames nor volTrigRatio, else ``(totalFrames + totalJunkedFrames) /
    volTrigRatio``. Fewer: a stopped run, missed volume pulses or another run's stimfile; more:
    extra pulses or another run's stimfile. None for a scan without a stimfile, one that keeps
    its link (:data:`KEEP`: event times, AFNI and stimvol files have no count), a stimfile
    without a count, or a scan whose values give no expectation (:func:`volume_unchecked`)."""
    out = []
    for s, a in enumerate(association[:_n_scans(v, group)], 1):
        if a is None or a is KEEP:
            continue
        volumes, expected = stimfiles[a].volumes, expectation(v, s, group)[0]
        if volumes is not None and expected is not None and expected.differs(volumes):
            out.append((s, a, volumes, expected.pulses))
    return out


def volume_unchecked(v, stimfiles, association, group=_GROUP) -> list:
    """The scans of ``group`` whose stimfile in ``association`` has a count that cannot be
    compared with the scan, because its values give no expectation (:func:`expectation`): (scan,
    stimfile index, why), in scan order (port)."""
    out = []
    for s, a in enumerate(association[:_n_scans(v, group)], 1):
        if a is None or a is KEEP or stimfiles[a].volumes is None:
            continue
        expected, why = expectation(v, s, group)
        if expected is None:
            out.append((s, a, why))
    return out


def _mismatch_line(v, stimfiles, mismatch, group=_GROUP) -> str:
    """The listing's line for a :func:`volume_mismatches` entry (port): :data:`FEWER_LINE` /
    :data:`MORE_LINE` for a scan whose expectation is its totalFrames, else the same with the
    pulses it needs and why (:data:`PULSES_LINE`); followed by the pulses mgl ignored at the
    start when the stimfile says it ignored some."""
    scan, index, volumes, pulses = mismatch
    sf = stimfiles[index]
    expected = expectation(v, scan, group)[0]
    why = FEWER_WHY if volumes < pulses else MORE_WHY
    if expected is None or expected.plain:
        line = (FEWER_LINE if volumes < pulses else MORE_LINE).format(
            scan=scan, frames=_volumes_text(pulses), name=sf.name, volumes=_int_text(volumes))
    else:
        parts = []
        if expected.junked:
            parts.append(f"plus {_number(expected.junked)} discarded before (totalJunkedFrames)")
        if expected.ratio != 1:
            per = (f"a volume pulse every {_number(expected.ratio)} volumes" if expected.ratio > 1
                   else f"{_number(1 / expected.ratio)} volume pulses per volume")
            parts.append(f"at {per} (volTrigRatio {_number(expected.ratio)})")
        line = PULSES_LINE.format(scan=scan, frames=_volumes_text(expected.frames),
                                  how=", ".join(parts), pulses=_number(pulses), name=sf.name,
                                  volumes=_int_text(volumes), why=why)
    if sf.ignored:
        line += (f" -- mgl ignored the run's first {sf.ignored} volume pulse"
                 f"{'' if sf.ignored == 1 else 's'} (ignoreInitialVols) and did not count them")
    return line


def _unchecked_line(stimfiles, unchecked) -> str:
    """The listing's line for a :func:`volume_unchecked` entry (port)."""
    scan, index, why = unchecked
    sf = stimfiles[index]
    return (f"Scan {scan}: the {_int_text(sf.volumes)} volume pulses {sf.name} counted are not "
            f"compared with the scan, as {why}")


def _frames_text(v, scan, group) -> str:
    """The scan's nFrames and a blank, as listStimfiles appends it (setStimfile.m:149: '%s%i '
    -- nothing when viewGet gives [], where sprintf stops). MATLAB reads nFrames of the view's
    current group, which newView sets to 1."""
    n = view_get(v, "nFrames", scan, group)
    return "" if n is None or is_empty(n) else f"{_int_text(n)} "


def _keep_line(v, scan, group) -> str:
    """The listing's line for a scan that keeps its link (port)."""
    links = stored_links(v, scan, group)
    if not links:
        return f"Scan {scan} keeps its link: none (not linked now)"
    if len(links) == 1:
        return f"Scan {scan} keeps its link {links[0]} (not an mgl stimfile listed above)"
    return f"Scan {scan} keeps its links {', '.join(links)} (not one mgl stimfile listed above)"


def list_stimfiles(v, stimfiles, association, group=_GROUP) -> str:
    """listStimfiles (setStimfile.m:103-157): one line per stimfile -- '<name>-><scans> <info>Scan:
    <nFrames of each> ' when scans are linked to it (each number followed by a blank), '<name>
    <info>' otherwise, <info> being :meth:`Stimfile.listing_text` -- joined with newlines (what
    MATLAB's disp(printString) prints). ``association`` holds the stimfile index of each scan
    (:func:`initial_association`). Then, port only, in scan order, a line per scan that keeps a
    link that is no listed stimfile (:data:`KEEP`): 'Scan 4 keeps its link events_run04.mat (not an
    mgl stimfile listed above)', and a line per scan whose stimfile counted another number of
    volumes than the scan has (:func:`volume_mismatches`; :data:`FEWER_LINE`, :data:`MORE_LINE`):
    'Scan 3 has 128 volumes, junk frames included, but 261211_stim03.mat counted 9 (a stopped run,
    missed volume pulses or another run's stimfile?)'. These lines come after MATLAB's, which stay
    one block as MATLAB prints them, and a stimfile linked to several scans gets one line per scan
    that does not match it."""
    lines = []
    for i, sf in enumerate(stimfiles):
        scans = [s for s, a in enumerate(association, 1) if a is not KEEP and a == i]
        info = sf.listing_text()
        if scans:
            numbers = "".join(f"{s} " for s in scans)
            frames = "".join(_frames_text(v, s, group) for s in scans)
            lines.append(f"{sf.name}->{numbers}{info}Scan: {frames}")
        else:
            lines.append(f"{sf.name} {info}")
    mismatches = {m[0]: m for m in volume_mismatches(v, stimfiles, association, group)}
    unchecked = {u[0]: u for u in volume_unchecked(v, stimfiles, association, group)}
    for s, a in enumerate(association, 1):
        if a is KEEP:
            lines.append(_keep_line(v, s, group))
        elif s in mismatches:
            lines.append(_mismatch_line(v, stimfiles, mismatches[s], group))
        elif s in unchecked:
            lines.append(_unchecked_line(stimfiles, unchecked[s]))
    return "\n".join(lines)


def _literal(node):
    """The value of a number literal of combine/mexpr.py's AST, with signs and parentheses, or
    None."""
    sign = 1.0
    while node[0] in ("un", "paren"):
        if node[0] == "paren":
            node = node[1]
            continue
        if node[1] not in ("+", "-"):
            return None
        if node[1] == "-":
            sign = -sign
        node = node[2]
    return sign * float(node[1]) if node[0] == "num" else None


def _scalar(node) -> bool:
    """Whether an answer's expression is certainly one number: a number, a constant (pi, true,
    ...), a sign, transpose or operator of such, or brackets around one. A range is not (even
    '1:1')."""
    kind = node[0]
    if kind in ("num", "ident"):
        return True
    if kind == "paren":
        return _scalar(node[1])
    if kind in ("un", "post"):
        return _scalar(node[2])
    if kind == "bin":
        return _scalar(node[2]) and _scalar(node[3])
    if kind == "matrix":
        return len(node[1]) == 1 and len(node[1][0]) == 1 and _scalar(node[1][0][0])
    return False


def _plain(node) -> bool:
    """Whether an answer's expression holds only numbers, constants (pi, true, ...), operators,
    parentheses, brackets and ranges of number literals making at most RANGE_LIMIT values -- no
    function call, text or handle --, and an operator only where one of its two operands is a
    single number (:func:`_scalar`: '2*[1 1 1 0]', '[1 2 0 3]==1'): what an association array
    needs of MATLAB's str2num, without letting an answer ask for a large array --
    "[1:10000]'+[1:3000]" would broadcast to 30 million values (an operator between two arrays,
    even '[1 2]+[3 4]', is refused)."""
    kind = node[0]
    if kind in ("num", "ident"):
        return True
    if kind == "paren":
        return _plain(node[1])
    if kind in ("un", "post"):
        return _plain(node[2])
    if kind == "bin":
        return (_plain(node[2]) and _plain(node[3])
                and (_scalar(node[2]) or _scalar(node[3])))
    if kind == "matrix":
        return all(_plain(e) for row in node[1] for e in row)
    if kind == "colon":
        ends = [_literal(node[1]), 1.0 if node[2] is None else _literal(node[2]),
                _literal(node[3])]
        if any(x is None for x in ends) or not np.all(np.isfinite(ends)):
            return False
        start, step, stop = ends
        if step == 0 or (stop - start) / step < 0:
            return True                                    # (an empty range)
        return (stop - start) / step + 1 <= RANGE_LIMIT
    return False


def _answer_values(text):
    """MATLAB's ``str2num(text)`` for an association answer (setStimfile.m:74): the numbers of
    ``[text]`` -- '[1 2 0]', '1 2 0', '1,2,0', '1:3', '[1:3 0]', '1;2;0' (a column, which MATLAB
    takes too) -- as a list, or None when it is not a vector of real numbers (a typo, text, a
    matrix, a complex value; :func:`_plain` refuses functions, huge ranges and operators between
    two arrays, before anything is evaluated)."""
    from ..combine.mexpr import evaluate, parse_expression
    expr = f"[{text}]"
    try:
        node = parse_expression(expr)
        if not _plain(node):
            return None
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            value = evaluate(expr, resolve=lambda name: None)
    except Exception:  # noqa: BLE001  (str2num gives [] for whatever it cannot evaluate)
        return None
    if isinstance(value, str):
        return None
    a = np.asarray(value)
    if a.dtype.kind not in "biuf" or a.ndim > 2 or (a.ndim == 2 and min(a.shape) > 1):
        return None
    return [float(x) for x in a.ravel(order="F")]


def _plural(n, word) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def _number_problems(numbers, stimfiles, current=None, positions=None) -> tuple:
    """(association, problems) for stimfile numbers (0: none; -1: the scan's current link -- its
    entry of ``current``, :data:`KEEP` when that is not given): the problems name the numbers no
    stimfile has and those two stimfiles share. ``positions``: the scan (0-based) of each number
    (default: 0, 1, ...)."""
    by_number = {}
    for i, sf in enumerate(stimfiles):
        by_number.setdefault(sf.number, []).append(i)
    if positions is None:
        positions = range(len(numbers))
    assoc, unknown, ambiguous = [], [], []
    for k, x in zip(positions, numbers):
        x = float(x)
        if x == 0:
            assoc.append(None)
            continue
        if x == KEEP_NUMBER:
            assoc.append(current[k] if current is not None and k < len(current) else KEEP)
            continue
        files = by_number.get(int(x)) if np.isfinite(x) and x == np.trunc(x) else None
        if not files:
            unknown.append(x)
        elif len(files) > 1:
            ambiguous.append(int(x))
        else:
            assoc.append(files[0])
            continue
        assoc.append(None)
    problems = []
    if unknown:
        typed = [n for n in sorted(by_number) if n != 0]          # (00: 0 means none)
        known = " ".join(str(n) for n in typed) if typed else "none that can be typed"
        texts = list(dict.fromkeys(_number_text(x) for x in unknown))
        problems.append(f"no stimfile has number{'' if len(texts) == 1 else 's'} "
                        f"{', '.join(texts)} (the stimfiles' numbers: {known})")
    for n in dict.fromkeys(ambiguous):
        files = " and ".join(stimfiles[i].name for i in by_number[n])
        problems.append(f"stimfile number {n} is ambiguous: {files} have it (link them by name: "
                        "Edit > Scan > Set Stimfiles... in mrLoadRet, or set_stimfile with the "
                        "file names)")
    return assoc, problems


def _message(problems, tail) -> str:
    text = "; ".join(problems)
    return f"(setStimfile) {text[:1].upper()}{text[1:]}. {tail}"


def parse_association(text, stimfiles, n_scans, group_name="Raw", current=None) -> tuple:
    """An answer to setStimfile's question other than y and q, as setStimfile.m:74 takes it
    (``scanStimFileNums = str2num(r)``) -- refused, with the reason, where MATLAB goes on with
    a wrong association. Returns ``(association, None)`` -- the stimfile index of each scan, as
    :func:`initial_association` -- or ``(None, message)``: the answer is no array of numbers
    (MATLAB: [], every scan unlinked), has not one number per scan (MATLAB: the scans past its
    end unlinked), names numbers no stimfile has (MATLAB: those scans unlinked) or a number two
    stimfiles share. -1 keeps a scan's current link (port): its entry of ``current``
    (:func:`current_association`), :data:`KEEP` when that is not given."""
    values = _answer_values(text)
    if values is None:
        return None, f'(setStimfile) "{text}" is not an array of numbers. {UNCHANGED}'
    assoc, problems = _number_problems(values, stimfiles, current)
    if len(values) != n_scans:
        problems.insert(0, f"{_plural(len(values), 'number')} for the "
                           f"{_plural(n_scans, 'scan')} of group {group_name} (give one number "
                           "for each scan, 0 for none)")
    if problems:
        return None, _message(problems, UNCHANGED)
    return assoc, None


def given_association(association, stimfiles, n_scans, group_name="Raw", current=None,
                      links=None) -> list:
    """The association a script gives :func:`set_stimfile`: one entry per scan of group 1 -- a
    stimfile number (0: none; -1: keep the scan's current link), a stimfile's file name ('' or
    None: none), the scan's current link as stored (``links``: each scan's :func:`stored_links`
    -- kept), :data:`KEEP` -- or the text of an answer ('[2 1 0]'). Returns the stimfile index of
    each scan (a kept link: the scan's entry of ``current``, :data:`KEEP` when that is not given);
    raises ValueError (nothing saved) for a wrong length, a number no stimfile has or two share,
    a name not in the list."""
    if isinstance(association, str):
        assoc, message = parse_association(association, stimfiles, n_scans, group_name, current)
        if assoc is None:
            raise ValueError(message.replace(UNCHANGED, "Nothing saved."))
        return assoc
    items = list(association) if isinstance(association, (list, tuple)) else \
        list(np.ravel(np.asarray(association, dtype=object), order="F"))
    names = [sf.name for sf in stimfiles]

    def kept(k):
        return current[k] if current is not None and k < len(current) else KEEP
    assoc, missing, numbered = [], [], []          # numbered: (position, number)
    for k, item in enumerate(items):
        if item is None or (isinstance(item, str) and item == ""):
            assoc.append(None)
        elif item is KEEP:
            assoc.append(kept(k))
        elif isinstance(item, str):
            if item in names:
                assoc.append(names.index(item))
            elif links is not None and k < len(links) and links[k] == [item]:
                assoc.append(kept(k))
            else:
                assoc.append(None)
                missing.append(item)
        else:
            try:
                number = float(np.ravel(np.asarray(item, dtype=float))[0])
            except (TypeError, ValueError, IndexError):
                raise ValueError(f"(setStimfile) {item!r} is no stimfile number or file "
                                 "name. Nothing saved.") from None
            assoc.append(None)
            numbered.append((k, number))
    found, problems = _number_problems([x for _, x in numbered], stimfiles, current,
                                       [k for k, _ in numbered])
    for (k, _), a in zip(numbered, found):
        assoc[k] = a
    if missing:
        problems.insert(0, f"no stimfile {', '.join(missing)} in Etc (the stimfiles: "
                           f"{', '.join(names)})")
    if len(items) != n_scans:
        problems.insert(0, f"{len(items)} {'entry' if len(items) == 1 else 'entries'} for the "
                           f"{_plural(n_scans, 'scan')} of group {group_name} (one per scan, 0 "
                           "or '' for none)")
    if problems:
        raise ValueError(_message(problems, "Nothing saved."))
    return assoc


def apply_association(v, stimfiles, association, group=_GROUP) -> list:
    """setStimfile.m:81-97: every scan of ``group`` gets its stimfile -- the file name, or none
    ([]) for a scan the association leaves without one or that is past its end -- and
    mrSession.mat is saved. A scan whose entry is :data:`KEEP` is left as it is (port). Returns
    the stimfile link of each scan afterwards ('' for none; a kept link as stored, several joined
    by ', ').

    MATLAB sets each scan with viewSet stimFileName, which saves mrSession.mat every time, and
    saves once more at the end; here the links are set in memory (viewSet auxParam, the field
    viewSet stimFileName sets) and the file is saved once: the same file in the end, and
    mrSession.mat.bak then holds the session as it was before. A session open read-only refuses
    before anything changes (ReadOnlySessionError); save_session may raise SessionChangedError
    (another program changed the file and the user did not overwrite it), or OSError (nothing
    replaced: it writes a temporary file and renames it into place)."""
    from ..core.mlr import check_writable, save_session
    check_writable(what="Stimfile links (setStimfile)")
    names = []
    for s in range(1, _n_scans(v, group) + 1):
        a = association[s - 1] if s <= len(association) else None
        if a is KEEP:
            names.append(", ".join(stored_links(v, s, group)))
            continue
        name = stimfiles[a].name if a is not None else ""
        view_set(v, "auxParam", "stimFileName", name or None, s, group)
        names.append(name)
    save_session()
    return names


# ----------------------------------------------------------------------------------------------
# setStimfile
# ----------------------------------------------------------------------------------------------
def _same_dir(a, b) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return os.path.normpath(a) == os.path.normpath(b)


def _new_view(home, out):
    """newView on the session in ``home`` (setStimfile.m:27): the open session if it is that one
    (MATLAB's MLR, kept in memory), else ``home``'s, opened -- unless a window shows another
    session (MATLAB's newView warns then: '(newView) MLR is open to a session in directory
    ...'); None (after a message) then."""
    from ..core.mlr import open_session
    from ..core.view import new_view
    if not (mlr.is_open and _same_dir(mlr.home_dir, home)):
        if mlr.is_open and any(x is not None and x.s.get("figure") is not None
                               for x in mlr.views):
            out(f"(setStimfile) mrLoadRet's window shows the session in {mlr.home_dir}: use "
                "Edit > Scan > Set Stimfiles... there, or close it first")
            return None
        open_session(home)
    return new_view()


def _skipped_text(stimfiles, skipped) -> str:
    """'261211_stim03.mat (9 volumes, at most a tenth of scan 3's 128)' for each stimfile the
    by-order rule passed over (:func:`_by_order`), joined with 'and' -- for a scan with
    totalJunkedFrames or a volTrigRatio '(9 volume pulses, at most a tenth of the 3000 scan 3
    needs)'."""
    def one(k, s, expected):
        name, n = stimfiles[k].name, stimfiles[k].volumes
        if expected.plain:
            return (f"{name} ({_volumes_text(n)}, at most a tenth of scan {s}'s "
                    f"{_int_text(expected.frames)})")
        return (f"{name} ({_int_text(n)} volume pulse{'' if n == 1 else 's'}, at most a tenth of "
                f"the {_number(expected.pulses)} scan {s} needs)")
    return _and_list(one(*x) for x in skipped)


def _help_lines(association, current, stimfiles, n_scans, group_name, skipped=()) -> list:
    """The help lines after MATLAB's three (port): how many numbers the array needs, with the
    association shown as an example, and that -1 keeps a scan's current link; which scans are not
    linked now, their stimfiles shown being a guess by order -- 'scan n, the n-th stimfile', or,
    when ``skipped`` (:func:`_by_order`) passed over a stimfile at or before the turn of the last
    scan not linked now, 'the stimfiles in order, one per scan, skipping <name> (<n> volumes, at
    most a tenth of scan <s>'s <frames>)' (and when no stimfile is shown for any of them, what
    was skipped); a stimfile numbered 00, which no typed number chooses."""
    example = " ".join(str(n) for n in _numbers(association, stimfiles))
    if n_scans == 1:
        lines = [f"One number for the scan of group {group_name}, e.g. [{example}] (the "
                 "association shown above); -1 keeps its current link."]
    else:
        lines = [f"One number for each of the {n_scans} scans of group {group_name}, e.g. "
                 f"[{example}] (the association shown above); -1 keeps a scan's current link."]
    guesses = _guesses(current, association)
    unlinked = [s for s, c in enumerate(current, 1) if c is None]
    passed = [x for x in skipped if unlinked and x[1] <= max(unlinked)]
    rule = " (scan n, the n-th stimfile)."
    if passed:
        rule = (" -- the stimfiles in order, one per scan, skipping "
                f"{_skipped_text(stimfiles, passed)}.")
    if len(guesses) == 1:
        lines.append(f"Scan {guesses[0]} is not linked now: the stimfile shown for it is a guess "
                     f"by order{rule}")
    elif guesses:
        lines.append(f"Scans {_and_list(guesses)} are not linked now: the stimfiles shown for "
                     f"them are a guess by order{rule}")
    elif passed:
        which = (f"Scan {unlinked[0]} is not linked now, and no stimfile is shown for it"
                 if len(unlinked) == 1 else f"Scans {_and_list(unlinked)} are not linked now, "
                 "and no stimfile is shown for them")
        lines.append(f"{which}: the guess by order skipped {_skipped_text(stimfiles, passed)}.")
    zeros = [sf.name for sf in stimfiles if sf.number == 0]
    if zeros:
        lines.append(f"{_and_list(zeros)} {'has' if len(zeros) == 1 else 'have'} the number 00, "
                     "which cannot be typed (0 means no stimfile): choose it in mrLoadRet's "
                     "Edit > Scan > Set Stimfiles... or by name in a script (set_stimfile); -1 "
                     f"keeps a scan linked to {'it' if len(zeros) == 1 else 'one of them'}.")
    return lines


def _set_stimfile(v, association, ask, out):
    from ..core.mlr import check_writable
    from .info import group_info_lines
    check_writable(what="Stimfile links (setStimfile)")     # (read-only: before anything)
    stimfiles = get_stim_files(view_get(v, "etcDir"))
    if not stimfiles:
        out("(setStimfile) Could not find any stimfiles in Etc")
        return None
    n = _n_scans(v)
    if n == 0:
        out("(setStimfile) Group 1 has no scans: no stimfile to link")
        return None
    group_name = view_get(v, "groupName", _GROUP)
    current = current_association(v, stimfiles)
    assoc, skipped = _start(v, stimfiles)
    if association is not None:
        links = [stored_links(v, s) for s in range(1, n + 1)]
        assoc = given_association(association, stimfiles, n, group_name, current, links)
    lines = group_info_lines(v, "Raw")                       # groupInfo('Raw'), :64
    if lines:
        out("\n".join(lines))
    out(list_stimfiles(v, stimfiles, assoc))
    if association is None:
        for line in HELP_LINES:
            out(line)
        for line in _help_lines(assoc, current, stimfiles, n, group_name, skipped):
            out(line)
        while True:
            try:
                answer = ask(PROMPT)
            except EOFError:
                out("(setStimfile) End of input: nothing saved")
                return None
            key = (answer or "").strip()
            if key.lower() in _YES:
                break
            if key.lower() in _QUIT:
                return None
            if not key:
                out(f"(setStimfile) Nothing entered. {UNCHANGED}")
                continue
            new, message = parse_association(key, stimfiles, n, group_name, current)
            if new is None:
                out(message)
                continue
            assoc = new
            out(list_stimfiles(v, stimfiles, assoc))
    out("(setStimfile) Saving stimfile association")
    return apply_association(v, stimfiles, assoc)


def set_stimfile(session_dir=None, association=None, *, ask=None, out=None):
    """setStimfile (gru/mrTools/setStimfile.m) on the session in ``session_dir`` (default: the
    current folder, MATLAB's pwd): groupInfo('Raw') and the stimfiles of Etc with the scans of
    group 1 linked to each (:func:`list_stimfiles`, with a line for each scan whose stimfile
    counted another number of volumes; the start: :func:`initial_association`, its guesses by
    order skipping stimfiles with too few volumes), then MATLAB's three help lines, the port's
    (how many numbers, -1 keeps a scan's current link, which stimfiles shown are guesses by order,
    a stimfile 00) and the question, asked until y (saves) or q (quits); any other answer is a new
    association (:func:`parse_association`), listed again -- or refused with a message. Every
    scan of group 1 then gets its stimfile and mrSession.mat is saved (:func:`apply_association`);
    a scan that keeps its link is left as it is.

    ``association`` (scripts): the stimfile of each scan of group 1 -- numbers (0 for none, -1
    to keep the scan's current link), file names ('' for none; the scan's current link as stored
    keeps it) or the text of an answer ('[2 1 0]'): printed as above, then saved without a
    question; ValueError (before anything is printed or saved) if it does not fit. A session open
    read-only raises ReadOnlySessionError before anything is printed or asked. ``ask(prompt) ->
    str`` asks the question (default: ``input``, looked up at each call; end of input quits),
    ``out(text)`` prints (default: ``print``) -- every line goes there, as MATLAB's disp. Returns
    the stimfile link of each scan after saving ('' for none), or None when nothing was saved: q,
    end of input, no mrSession.mat ('(setStimfile) No mrSession.mat'), no stimfiles
    ('(setStimfile) Could not find any stimfiles in Etc'), no scans. The view made is deleted at
    the end (deleteView: the session closes when it was the last view). Module docstring: what
    deviates from MATLAB."""
    out = out or print
    if ask is None:
        def ask(prompt):
            return builtins.input(prompt)
    home = os.getcwd() if session_dir is None else \
        os.path.abspath(os.path.expanduser(os.fspath(session_dir)))
    path = os.path.join(home, "mrSession.mat")
    if not os.path.isfile(path):                             # setStimfile.m:17-20
        out("(setStimfile) No mrSession.mat")
        return None
    from ..io.matfile import loadmat
    try:
        variables = loadmat(path, variable_names=["session", "groups"])
    except Exception as e:  # noqa: BLE001  (MATLAB's load errors)
        out(f"(setStimfile) Could not read {path}: {_reason(e)}")
        return None
    if "groups" not in variables or "session" not in variables:     # :21-25
        out("(setStimfile) Unrecogonized mrSession format")
        return None
    from ..core.view import delete_view
    v = _new_view(home, out)
    if v is None:
        return None
    try:
        return _set_stimfile(v, association, ask, out)
    finally:
        delete_view(v)                                       # :98


# ----------------------------------------------------------------------------------------------
# Edit > Scan > Set Stimfiles... (port only)
# ----------------------------------------------------------------------------------------------
class SetStimfileDialog:
    """Edit > Scan > Set Stimfiles... (port only): setStimfile as one modal dialog, Qt-free.

    Group 1 (Raw) as MATLAB's setStimfile, whatever group the window shows (the title says so).
    Two rows per scan: 'ScanNN', a text -- the scan's description and its number of volumes,
    '<description>: <totalFrames> volumes', groupInfo's own dialog row for a scan
    (groupInfo.m:120), with ' (not linked now)' when the scan has no link and its popup starts on
    a stimfile by the by-order rule (a guess; :func:`initial_association`: the stimfiles in order,
    one per scan, skipping those with too few volumes), or ' (linked now: <file>)' when the scan's
    link is a stimfile's name without '.mat' (:meth:`scan_text`: OK would save the name with it)
    --, then 'stimfileNN', a popup of 'None' and every stimfile of Etc in MATLAB's order, each with
    its volume count and its start and end times (mrInit's stimFile popup's text:
    :meth:`Stimfile.entry_text`) -- followed by ' -- fewer than the scan's <totalFrames>' or ' --
    more than the scan's <totalFrames>' when the stimfile counted another number of volumes than
    this popup's scan has, junk frames included (:meth:`stimfile_entry`; port, 2026-12-06) --,
    and -- for a scan linked now to something that is no listed stimfile (an event-times file, a
    file in a folder of Etc, a full path) -- 'Keep: <its link>' last, preset (:data:`KEEP`); each
    popup preset to the association setStimfile starts with (:func:`initial_association`). Why
    two rows: the dialog labels a row with its parameter name only, so a popup row alone could
    not show which scan it is; the text row right above each popup puts the scan's description
    and frame count next to its choice, and the popups list the stimfiles in the same order, so
    the stimfiles' volume counts line up with the scans'. The volume flag is in the entries, not
    in the text row: a popup shows the entry chosen, so the flag follows the choice (a text row
    could only speak of the preset).

    ``mlr.ui.params_dialog(d.title, d.rows(), d.defaults())``, then :meth:`apply` with the
    answer (OK: each scan's choice linked, mrSession.mat saved); Cancel (None) changes nothing.
    Without a GUI the answer is :meth:`defaults`: the start's association."""

    TITLE = "Set stimfiles for the scans of group {num} ({name})"

    def __init__(self, v, stimfiles=None, group=_GROUP):
        self.v = v
        self.group = int(group)
        self.stimfiles = (get_stim_files(view_get(v, "etcDir")) if stimfiles is None
                          else list(stimfiles))
        self.n_scans = _n_scans(v, self.group)
        self.group_name = view_get(v, "groupName", self.group) if self.n_scans else ""
        #: the stimfiles' entries as mrInit writes them: 'None', then each stimfile's (a popup's
        #: entries add the volume flags of its scan: :meth:`popup_entries`)
        self.entries = [NONE_ENTRY] + [sf.entry_text() for sf in self.stimfiles]
        #: each scan's totalFrames (None if it has none)
        self.frames = [_total_frames(v, s, self.group) for s in range(1, self.n_scans + 1)]
        #: the volume pulses each scan's stimfile should count (:class:`Expectation`; None when
        #: the scan's values give none)
        self.expected = [expectation(v, s, self.group)[0] for s in range(1, self.n_scans + 1)]
        #: each scan as linked now (current_association)
        self.current = current_association(v, self.stimfiles, self.group)
        #: the association the dialog starts with (stimfile indices, None for none, KEEP), and
        #: the stimfiles its by-order rule passed over (_by_order)
        self.start, self.skipped = _start(v, self.stimfiles, self.group)
        #: each scan's links as stored (stored_links)
        self.links = [stored_links(v, s, self.group) for s in range(1, self.n_scans + 1)]

    @property
    def title(self) -> str:
        return self.TITLE.format(num=self.group, name=self.group_name)

    @staticmethod
    def scan_name(scan) -> str:
        """The text row of scan ``scan`` (groupInfo's 'Scan%02i')."""
        return "Scan%02i" % scan

    @staticmethod
    def popup_name(scan) -> str:
        """The popup row of scan ``scan``."""
        return "stimfile%02i" % scan

    def keep_entry(self, scan):
        """'Keep: <link>' for a scan linked now to something that is no listed stimfile (several
        links joined by ', '), else None."""
        if self.current[scan - 1] is not KEEP:
            return None
        return KEEP_ENTRY.format(", ".join(self.links[scan - 1]))

    def popup_entries(self, scan) -> list:
        """The popup of scan ``scan``: 'None', each stimfile's :meth:`stimfile_entry` for this
        scan, and its 'Keep: <link>' entry last."""
        keep = self.keep_entry(scan)
        return ([NONE_ENTRY] + [self.stimfile_entry(scan, i) for i in range(len(self.stimfiles))]
                + ([keep] if keep else []))

    def stimfile_entry(self, scan, index) -> str:
        """Stimfile ``index``'s entry in the popup of scan ``scan``: its entry of :attr:`entries`
        (mrInit's text), followed by ' -- fewer than the scan's <totalFrames>'
        (:data:`FEWER_ENTRY`) or ' -- more than the scan's <totalFrames>' (:data:`MORE_ENTRY`)
        when its count is not the scan's totalFrames -- for a scan with totalJunkedFrames or a
        volTrigRatio ' -- fewer than the <n> volume pulses the scan needs'
        (:data:`FEWER_PULSES_ENTRY`, :data:`MORE_PULSES_ENTRY`) -- (port:
        :func:`volume_mismatches`; none for a stimfile without a count or a scan whose values
        give no expectation)."""
        entry = self.entries[index + 1]
        volumes, expected = self.stimfiles[index].volumes, self.expected[scan - 1]
        if volumes is None or expected is None or not expected.differs(volumes):
            return entry
        if expected.plain:
            form = FEWER_ENTRY if volumes < expected.frames else MORE_ENTRY
            return form.format(entry=entry, frames=_int_text(expected.frames))
        form = FEWER_PULSES_ENTRY if volumes < expected.pulses else MORE_PULSES_ENTRY
        return form.format(entry=entry, pulses=_number(expected.pulses))

    def scan_text(self, scan) -> str:
        """'<description>: <totalFrames> volumes' (groupInfo.m:120's sprintf('%s: %i volumes')),
        followed by ' (not linked now)' when the scan has no link and its popup starts on a
        stimfile by the by-order rule -- a guess --, or by ' (linked now: <link>)' when its link
        is a stimfile's name without '.mat', which OK would save with it."""
        desc = view_get(self.v, "description", scan, self.group)
        frames = view_get(self.v, "totalFrames", scan, self.group)
        text = f"{_text(desc)}: {_int_text(frames)} volumes"
        current, start = self.current[scan - 1], self.start[scan - 1]
        if current is None:
            if start is not None:
                text += " (not linked now)"
        elif current is not KEEP and self.links[scan - 1] != [self.stimfiles[current].name]:
            text += f" (linked now: {', '.join(self.links[scan - 1])})"
        return text

    def _entry(self, scan, entry) -> str:
        if entry is None:
            return NONE_ENTRY
        if entry is KEEP:
            return self.keep_entry(scan)
        return self.stimfile_entry(scan, entry)

    def rows(self) -> list:
        """The paramsInfo: a 'ScanNN' text and a 'stimfileNN' popup per scan, in scan order."""
        rows = []
        for s in range(1, self.n_scans + 1):
            text_help = (f"Scan {s} of group {self.group_name}: its description and number of "
                         "volumes (junk frames included)")
            if self.current[s - 1] is None and self.start[s - 1] is not None:
                text_help += (". Not linked now: the stimfile preset below is a guess by order -- "
                              "the stimfiles in order, one per scan, skipping any whose volumes "
                              "are at most a tenth of its scan's")
            rows.append([self.scan_name(s), self.scan_text(s), "type=statictext", text_help])
            help_text = (f"The stimfile linked to scan {s} ('None': no stimfile). Each stimfile "
                         "of Etc with the number of volumes its stimulus program counted "
                         "(myscreen.volnum) and its start and end times")
            if any(self.stimfile_entry(s, i) != self.entries[i + 1]
                   for i in range(len(self.stimfiles))):
                help_text += ("; '-- fewer/more than the scan's N': that stimfile counted another "
                              "number of volumes than this scan has (N, junk frames included) -- "
                              "a stopped run, missed or extra volume pulses, or another run's "
                              "stimfile; '-- fewer/more than the N volume pulses the scan needs': "
                              "the same for a scan whose stimfile counts (totalFrames + "
                              "totalJunkedFrames) / volTrigRatio pulses")
            if self.keep_entry(s):
                help_text += ("; 'Keep: ...' keeps the link the scan has now, which is no mgl "
                              "stimfile of Etc")
            rows.append([self.popup_name(s), self.popup_entries(s), "type=popupmenu", help_text])
        return rows

    def defaults(self) -> dict:
        """The popups' values at the start: each scan's entry of :func:`initial_association`."""
        return {self.popup_name(s): self._entry(s, self.start[s - 1])
                for s in range(1, self.n_scans + 1)}

    def _index(self, scan) -> dict:
        """Each entry text of scan ``scan``'s popup -- as shown (:meth:`popup_entries`) and as
        :attr:`entries` has it -- to its stimfile index (-1 for 'None')."""
        index = {e: i - 1 for i, e in enumerate(self.entries)}
        index.update({self.stimfile_entry(scan, i): i for i in range(len(self.stimfiles))})
        return index

    def association(self, values) -> list:
        """Each scan's choice in the dialog's answer as a stimfile index (None: 'None'; KEEP: its
        'Keep: <link>' entry). A value may be an entry of the scan's popup (with or without its
        volume flag), a stimfile's file name, the scan's current link as stored or -1 (both keep
        it), or ''/None for none; anything else raises ValueError. A scan the answer leaves out
        keeps its start."""
        names = {sf.name: i for i, sf in enumerate(self.stimfiles)}
        out = []
        for s in range(1, self.n_scans + 1):
            key = self.popup_name(s)
            if key not in values:
                out.append(self.start[s - 1])
                continue
            val = values[key]
            index = self._index(s)
            if val is None or (isinstance(val, str) and val in ("", NONE_ENTRY)):
                out.append(None)
            elif isinstance(val, str) and val in index:
                out.append(index[val] if index[val] >= 0 else None)
            elif isinstance(val, str) and val in names:
                out.append(names[val])
            elif self._keeps(s, val):
                out.append(self.current[s - 1])
            else:
                raise ValueError(f"(setStimfile) {key}: {val!r} is not one of the stimfiles")
        return out

    def _keeps(self, scan, val) -> bool:
        """Whether a value of the answer keeps the scan's current link: its 'Keep: <link>'
        entry, its link as stored, :data:`KEEP` or -1."""
        if val is KEEP:
            return True
        if isinstance(val, str):
            return val == self.keep_entry(scan) or [val] == self.links[scan - 1]
        try:
            return np.ndim(val) == 0 and float(val) == KEEP_NUMBER
        except (TypeError, ValueError):
            return False

    def apply(self, values) -> list:
        """OK: each scan of group 1 gets the stimfile chosen, a kept link stays
        (:func:`apply_association`: one save of mrSession.mat). Returns the stimfile link of each
        scan ('' for none)."""
        return apply_association(self.v, self.stimfiles, self.association(values), self.group)


def set_stimfiles_command(v):
    """Edit > Scan > Set Stimfiles... (port only; plugins/builtin.py 'setStimfile', which a
    session open read-only refuses before the dialog -- and so does this, for a script):
    :class:`SetStimfileDialog` through ``mlr.ui.params_dialog``; OK links each scan's choice and
    saves mrSession.mat, Cancel changes nothing. No stimfiles in Etc, or no scan in group 1: a
    warning (MATLAB's text for the first), nothing asked. Returns the stimfile link of each scan
    ('' for none), or None."""
    from ..core.mlr import check_writable
    check_writable(what="Stimfile links (setStimfile)")
    d = SetStimfileDialog(v)
    if not d.stimfiles:
        mlr.warn("(setStimfile) Could not find any stimfiles in Etc")
        return None
    if d.n_scans == 0:
        mlr.warn("(setStimfile) Group 1 has no scans: no stimfile to link")
        return None
    values = mlr.ui.params_dialog(d.title, d.rows(), d.defaults())
    if values is None:
        return None
    return d.apply(values)


# ----------------------------------------------------------------------------------------------
# mrpytools set-stimfile [session]
# ----------------------------------------------------------------------------------------------
class TerminalUI(UserInterface):
    """``mlr.ui`` while ``mrpytools set-stimfile`` runs: what the core says goes to the terminal --
    disp messages as they are, warnings as MATLAB prints them ('Warning: ...'); questions answer
    their defaults (save_session's 'mrSession.mat changed' question: Cancel, which stops the
    save)."""

    def __init__(self, out=None):
        super().__init__()
        self._out = out or print

    def _show_info(self, msg):
        self._out(str(msg))

    def _show_warning(self, msg):
        self._out(f"Warning: {msg}")


def _stat(path):
    try:
        st = os.stat(path)
    except OSError:
        return None
    return st.st_ino, st.st_size, st.st_mtime_ns


def _os_reason(e) -> str:
    """An OSError as the terminal shows it: its reason and the file ('No space left on device:
    /path/file')."""
    reason = e.strerror or str(e) or type(e).__name__
    return f"{reason}: {e.filename}" if e.filename else reason


def terminal_main(session=".", *, ask=None, out=None) -> int:
    """``mrpytools set-stimfile [session]``: :func:`set_stimfile` in the terminal -- MATLAB's
    listing and question, the answers typed there -- with what the core says printed too
    (:class:`TerminalUI`). Exit status: 0 saved; 1 nothing saved (q, end of input, no stimfiles,
    no scans, or the save refused or failed: another program changed mrSession.mat since this
    command read it -- '(setStimfile) Not saved: another program changed mrSession.mat since this
    command read it ...' --, the session is read-only, or an OSError such as a full disk --
    '(setStimfile) Not saved: <reason> (mrSession.mat is unchanged)': the save writes a temporary
    file and renames it into place); 2 no such folder or no mrSession.mat in it (said on stderr);
    130 after Ctrl-C."""
    out = out or print
    home = os.path.abspath(os.path.expanduser(os.fspath(session)))
    path = os.path.join(home, "mrSession.mat")
    if not os.path.isdir(home):
        print(f"mrpytools set-stimfile: there is no folder {home}", file=sys.stderr)
        return 2
    if not os.path.isfile(path):
        print(f"mrpytools set-stimfile: {home} has no mrSession.mat (to make one from the NIfTI "
              f"files in its Raw/TSeries: mrpytools init {shlex.quote(home)})", file=sys.stderr)
        return 2
    from ..core.ui import use_ui
    from ..io.session import SessionChangedError
    from ..io.writeguard import ReadOnlySessionError
    before = _stat(path)
    try:
        with use_ui(TerminalUI(out)):
            names = set_stimfile(home, ask=ask, out=out)
    except KeyboardInterrupt:
        out("")
        out("(setStimfile) Interrupted: " + ("mrSession.mat had been saved"
                                             if _stat(path) != before else "nothing saved"))
        return 130
    except SessionChangedError:
        out("(setStimfile) Not saved: another program changed mrSession.mat since this command "
            "read it (MATLAB's mrLoadRet saving the session, for example), so nothing was saved "
            "and that program's changes are kept. Run the command again: mrpytools set-stimfile "
            f"{shlex.quote(home)}")
        return 1
    except ReadOnlySessionError as e:
        out(f"(setStimfile) Not saved: {e}")
        return 1
    except OSError as e:
        if _stat(path) == before:
            out(f"(setStimfile) Not saved: {_os_reason(e)} (mrSession.mat is unchanged)")
        else:
            out(f"(setStimfile) Stopped by an error after mrSession.mat was saved: "
                f"{_os_reason(e)}")
        return 1
    return 0 if names is not None else 1
