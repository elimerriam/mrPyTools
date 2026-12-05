"""mrAlign's Export to mrLoadRet-4.5 (saveSform.m) and Talairach > Export Talairach to mrLR4.5
(exportTal2mrLR.m): writing an alignment / a Talairach transform into a mrLoadRet session.

These commands WRITE INTO SESSIONS: every scan header of the chosen groups (saveSform), the
session file, mrLastView.mat, ROI and anatomy files (exportTal2mrLR). ``state.read_only``
refuses them before any dialog. The session is opened in this process through the port's
session API (core/mlr.py open_session, core/view.py new_view) and its view deleted at the end
(deleteView: the session is closed again when no other view is open).

=====================================================  ========================================
MATLAB                                                 here
=====================================================  ========================================
mrAlignGUI.m exportMrLoadRet4_Callback                 :func:`export_mrloadret4`
mrLoadRet/File/saveSform.m                             :func:`save_sform`
mrAlignGUI.m exportTal2Session_Callback                :func:`export_tal_to_mrlr`
mrAlign/exportTal2mrLR.m                               :func:`export_tal2mrlr`
=====================================================  ========================================

Data safety (not in MATLAB): before the first header is written every target file is checked --
its header readable, its file writable, not compressed (.gz: MATLAB fails half-way) -- and
mrSession.mat is checked against what this program read (core/mlr.py check_session_file); a
problem writes nothing. mrSession.mat is read again after the dialogs when another program
changed it meanwhile (when only this command's view uses it), so that a conflicting save can
only happen while the files are written. Each header is changed through align/fileops.py
:func:`~mrpytools.align.fileops.write_sform_into_header`: only the sform rows and sform_code
bytes by default (MATLAB rebuilds the header -- mlrImageReadNiftiHeader then
cbiWriteNiftiHeader -- which resets scl_slope / scl_inter, descrip, cal_min / cal_max, intent and
the slice-timing fields of every scan file: a scaled integer series then reads with other values;
``matlab=True`` writes MATLAB's header). Every header is kept before it is written: should a
write fail half-way (its read-back check too), or mrSession.mat not be saved (another program
changed it and overwriting it was cancelled), every header written is put back as it was, and
the scans' fields in memory too -- the files and mrSession.mat agree, nothing is exported -- and
the error says so. A destination with sform_code 0 is warned about before that code is written
into the scans (mrLoadRet then ignores their sform), and so is one with a code mrLoadRet does not
use -- 2 or 4 (SPM's / FSL's aligned-anatomy and MNI frames), anything but 0, 1 and 3: mrLoadRet
then places the scans by the identity matrix. mrLastView.mat: only its view's baseVolumes
field is read to list the bases, and the bases left are copied byte for byte (io/matsplice.py
remove_struct_array_elements: the graphics handles MATLAB stores in each base's ``h`` keep their
bytes, as every other field and variable does; the result is read back and checked before it
replaces the file; the names shown are checked against the file again just before); MATLAB loads
and re-saves the whole view (-V6, or -v7.3 above 2 GB, which this program cannot write). A file
mrPyTools cannot change is reported before the dialog, with how to remove the bases by hand. An
old mrLastView.mat (viewSettings.version < 2) is read as the port's lastview reads it, not
renamed to mrLastView.mat.old as MATLAB >= R2014b does.

MATLAB's bugs fixed (docs/differences.md, "mrAlign: File, ..."): the views MATLAB leaves open
(Cancel in a dialog; exportTal2mrLR never deletes its view) are deleted; the question
'mrLoadRet is open on session X? Ok to close and open on X' is asked only when this program has
another session open
-- MATLAB asks it whenever the session was chosen with the file dialog (uigetfile's folder ends
with a file separator and MLR.homeDir does not, so its strcmp never matches), and its 'No'
aborts the export; ``matlab=True`` asks as MATLAB --; exportTal2mrLR's 'different volume'
question -- ``any(strcmp(sameVol,'Skip'),strcmp(sameVol,''))`` makes the second test any()'s
dimension, 0 for every answer but a closed dialog, and MATLAB fails whatever the user answers --
does what it means (Skip or a closed dialog skips, Continue goes on, Abort stops without saving);
its sform_code test reads the view's current scan for every scan (``viewGet(v,'scansformcode')``
without scan and group: ``matlab=True`` reproduces it); its group checkboxes are looked up by
the names mrParamsDialog gives them (fixBadChars; MATLAB fails for a group name with a blank);
an empty vol2tal is refused before anything happens (MATLAB fails at viewSet). After an export a
message says that a mrLoadRet window open on the session must reopen it to see the change (not
with ``matlab=True``). Kept as MATLAB: viewSet 'scanTalInfo', which does not exist: MATLAB's
warning '(viewSet) Unknown parameter scanTalInfo' once per scan; the base loop's file dialog
shown once more after 'No' (loadAnat is called after the question whatever the answer);
mrSession.mat saved even when no scan was chosen.
"""

from __future__ import annotations

import os

import numpy as np

from ..core.mlr import check_session_file, close_session, mlr, open_session, save_session
from ..core.mlrutil import fix_bad_chars, get_last_dir
from ..core.view import View, delete_view, new_view, view_get, view_set
from ..io import matfile
from ..io import nifti as nifti_io
from ..io.matfile import MatStruct, MatStructArray, is_empty
from ..io.session import SessionChangedError
from .fileops import (_cbi_header_bytes, _header_backup, _header_key, _put_headers_back,
                      _undone_text, header_write_problem, refuse_read_only,
                      write_sform_into_header)

__all__ = ["export_mrloadret4", "save_sform", "export_tal_to_mrlr", "export_tal2mrlr",
           "last_view_base_names", "remove_last_view_bases", "last_view_removal_problem",
           "LAST_VIEW_ERROR", "SFORM_CODE_0_WARNING", "SFORM_CODE_UNUSED_WARNING", "SKIP_CHOICES",
           "MENU_COMMANDS"]

#: saveSform.m's message when mrLastView.mat cannot be loaded (MATLAB's catch)
LAST_VIEW_ERROR = ("(saveSform) Error loading mrLastView. This is probably due to some Mathworks "
                   "issues trying to load a mat file that has old-style figure handles in it. You "
                   "will need to remove the file mrLastView.mat since Mathworks can no longer seem "
                   "to load it (complain to them ;-)")
#: exportTal2mrLR's 'different volume' question's buttons (default 'Skip')
SKIP_CHOICES = ["Skip", "Continue", "Abort"]
_YES_NO_CANCEL = ["Yes", "No", "Cancel"]


# ==============================================================================================
# small helpers
# ==============================================================================================
def _isempty(x) -> bool:
    return x is None or is_empty(x)


def _isequal(a, b) -> bool:
    """MATLAB's isequal of two matrices (both empty: equal)."""
    if _isempty(a) and _isempty(b):
        return True
    if _isempty(a) or _isempty(b):
        return False
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and bool(np.array_equal(a, b))


def _has_window(v) -> bool:
    fig = v.s.get("figure") if isinstance(v.s, MatStruct) else None
    return not _isempty(fig)


def _choose_session(question_fmt, dialog_title, who, session_dir):
    """The first part of saveSform / exportTal2mrLR: ``(path, from_dialog)`` of the session to
    write into, or None. With ``session_dir`` (a script) that folder; otherwise, when pwd holds
    mrSession.mat, the question ``question_fmt % getLastDir(pwd)`` (Yes / No / Cancel: Cancel
    ends, No goes on to the file dialog), then uigetfile ``dialog_title`` for a mrSession.mat."""
    if session_dir is not None:
        return os.path.abspath(os.fspath(session_dir)), False
    path = ""
    cwd = os.getcwd()
    if os.path.isfile(os.path.join(cwd, "mrSession.mat")):
        answer = mlr.ui.ask_question(question_fmt % get_last_dir(cwd), _YES_NO_CANCEL, "Yes")
        if answer == "Cancel":
            return None
        if answer == "Yes":
            path = cwd
    if path:
        return path, False
    got = mlr.ui.get_file(dialog_title, start_path=cwd, filterspec="*.mat")
    if got is None or (isinstance(got, (list, tuple)) and not got):
        return None
    got = os.fspath(got[0] if isinstance(got, (list, tuple)) else got)
    filename = os.path.basename(got)
    if filename != "mrSession.mat":
        mlr.warn(f"({who}) {filename} is not an mrSession file")
        return None
    return os.path.dirname(os.path.abspath(got)), True


def _same_folder(a, b) -> bool:
    """Two paths name the same folder (the same file on disk; else their real paths compared)."""
    try:
        return os.path.samefile(a, b)
    except OSError:
        return os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b))


def _open_view(path, from_dialog, who, *, matlab=False):
    """``cd(path); v = newView; mrGlobals``; then MATLAB's check that MLR.homeDir is the path.

    MATLAB compares the strings, and uigetfile's folder ends with a file separator: when the
    session was chosen with the file dialog it always asks 'mrLoadRet is open on session X? Ok
    to close and open on X' -- also when nothing else is open --, and 'No' aborts the export.
    Fixed by default (open to the user's veto): the question is asked only when this program
    really has another session open (real paths compared: a link or a trailing separator is the
    same folder); in mrAlign, which runs in a process of its own, that is never the case, so
    'Yes' would close nothing. ``matlab=True`` asks as MATLAB. Yes closes the session open in
    this program (one with a window is not closed: refused) and opens the chosen one. Returns the
    new view, or None."""
    path = os.path.abspath(path)
    home = mlr.home_dir if mlr.is_open else path
    if matlab:
        ask = home != (path + os.sep if from_dialog else path)
    else:
        ask = mlr.is_open and not _same_folder(mlr.home_dir, path)
    if ask:
        answer = mlr.ui.ask_question(
            f"mrLoadRet is open on session {get_last_dir(home)}? Ok to close and open on "
            f"{get_last_dir(path)}", _YES_NO_CANCEL, "Yes")
        if answer != "Yes":
            mlr.warn(f"({who}) Could not open a view to {get_last_dir(path)}")
            return None
        if mlr.is_open:
            if any(_has_window(w) for w in mlr.live_views()):
                mlr.warn(f"({who}) mrLoadRet is open on session {get_last_dir(mlr.home_dir)} in "
                         f"this program, with a window: quit it first. Could not open a view to "
                         f"{get_last_dir(path)}")
                return None
            close_session()                       # (deleteView(v); clear global MLR)
    if not (mlr.is_open and (mlr.home_dir == path or _same_folder(mlr.home_dir, path))):
        open_session(path)
    return new_view("Volume")


def _read_again_if_changed(v, path, who):
    """Read mrSession.mat again when another program changed it while this command's dialogs
    were open -- nothing of the command is in memory yet --, so that the export works on the
    file as it is now and the time in which another program's save can conflict with this one
    is only the writing itself (not in MATLAB, which reads the session once, before its
    dialogs). Only when this command's view is the session's only view; otherwise
    check_session_file asks, as before. Returns the view to go on with."""
    from ..io import session as session_io
    if not mlr.is_open or mlr.session_stamp is None:
        return v
    if any(w is not v for w in mlr.live_views()):
        return v
    try:
        if session_io.session_change(mlr.home_dir, mlr.session_stamp) is None:
            return v
    except Exception:  # noqa: BLE001  (check_session_file reports what it finds)
        return v
    delete_view(v)                                # (the session closes with its last view)
    open_session(path)
    mlr.disp(f"({who}) mrSession.mat was changed by another program while the dialog was open: "
             "it was read again")
    return new_view("Volume")


def _scan_params(g, s):
    """MLR.groups(g).scanParams(s): the element view_set changes (by reference), or None."""
    try:
        return mlr.groups[int(g) - 1].scanParams[int(s) - 1]
    except (AttributeError, IndexError, KeyError, TypeError):
        return None


_MISSING = object()
_SCAN_FIELDS = ("niftiHdr", "vol2tal", "vol2mag")


def _remember_scan(sp) -> tuple:
    return sp, {f: sp.get(f, _MISSING) for f in _SCAN_FIELDS}


def _restore_scans(remembered) -> None:
    """The scanParams fields an export set put back as they were (memory only)."""
    for sp, fields in reversed(remembered):
        for f, value in fields.items():
            if value is _MISSING:
                sp.rmfield(f)
            else:
                sp[f] = value


#: what Export to mrLoadRet-4.5 says when the destination's sform_code is 0 (not in MATLAB)
SFORM_CODE_0_WARNING = (
    "(saveSform) The destination volume's sform_code is 0: every scan header gets sform_code 0, "
    "and mrLoadRet ignores a scan's sform when its code is 0 -- it places the scan by its qform "
    "(the scanner's), not by this alignment. Set Base Coordinate Frame on the destination (File "
    "menu) and export again to keep the alignment.")

#: what Export to mrLoadRet-4.5 says when the destination's sform_code is one mrLoadRet does not
#: use -- 2 or 4 (NIfTI's aligned-anatomy and MNI-152 codes, which SPM and FSL write), anything
#: but 0, 1 and 3 -- (not in MATLAB): ``.format(code=...)``. viewGet's scan2mag and scan2tal
#: handle only codes 0 (the qform), 1 and 3 (core/xforms.py), so base2scan falls through to the
#: identity matrix with its one-time warning 'Scan is neither in Magnet space nor in Talairach
#: Space'.
SFORM_CODE_UNUSED_WARNING = (
    "(saveSform) The destination volume's sform_code is {code}: every scan header gets "
    "sform_code {code}, and mrLoadRet uses a scan's sform only when its code is 1 (scanner "
    "anatomy) or 3 (Talairach) -- with code {code} it places the scans by the identity matrix "
    "('Scan is neither in Magnet space nor in Talairach Space'), not by this alignment. Export "
    "again with a destination whose sform_code is 1 or 3 to keep the alignment.")


def _end_view(v):
    """deleteView(v) (when MLR has no other view, the session is closed)."""
    if v is not None and mlr.views and len(mlr.views) >= v.view_num \
            and mlr.views[v.view_num - 1] is v:
        delete_view(v)


def _checkbox_dialog(title, names, describe):
    """A mrParamsDialog of one checkbox per name (default 1); its fields are named as
    mrParamsParse renames them (fixBadChars, with its message). Returns {fixed name: value} or
    None (Cancel)."""
    info = []
    for n in names:
        fixed = fix_bad_chars(n)
        if fixed != n:
            mlr.disp(f"(mrParamsParse) Changing variable name {n} to {fixed}")
        info.append([fixed, 1, "type=checkbox", describe(n)])
    return mlr.ui.params_dialog(title, info, modal=True)


# ==============================================================================================
# Export to mrLoadRet-4.5: saveSform
# ==============================================================================================
def export_mrloadret4(state, *, session_dir=None, groups=None, remove_bases=None,
                      matlab: bool = False):
    """exportMrLoadRet4_Callback (File > Export > Export to mrLoadRet-4.5):
    ``saveSform(volumeHdr.sform44 * guiXform * xform, volumeHdr.sform_code, volBase.vol2tal,
    volBase.vol2mag)`` (:func:`save_sform`). Without a destination: '(mrAlignGUI) Volume header
    does not exist yet' (or '(mrAlignGUI) No volume loaded' without its base). Writes into a
    session: use a copy when trying it."""
    if state.volume_hdr is None or is_empty(state.volume_hdr):
        mlr.warn("(mrAlignGUI) Volume header does not exist yet")
        return None
    sform = (np.asarray(state.volume_hdr.sform44, dtype=float)
             @ np.asarray(state.gui_xform, dtype=float) @ np.asarray(state.xform, dtype=float))
    sform_code = state.volume_hdr.sform_code
    if state.vol_base is None or is_empty(state.vol_base):
        mlr.warn("(mrAlignGUI) No volume loaded")
        return None
    if refuse_read_only(state, "Export to mrLoadRet-4.5", "a session's scan headers"):
        return None
    vol2tal = state.vol_base.get("vol2tal")
    vol2mag = state.vol_base.get("vol2mag")
    return save_sform(sform, sform_code, vol2tal, vol2mag, session_dir=session_dir,
                      groups=groups, remove_bases=remove_bases, matlab=matlab)


def save_sform(sform, basesformcode=1, vol2tal=None, vol2mag=None, *, session_dir=None,
               groups=None, remove_bases=None, matlab: bool = False):
    """saveSform(sform, basesformcode, vol2tal, vol2mag): the alignment ``sform`` into every scan
    of the chosen groups of a session.

    The session: pwd's when it holds mrSession.mat and the user says Yes to 'Save alignment to
    <folder>?' (Cancel ends; No goes on), else the mrSession.mat chosen in 'Choose a mrSession.mat
    file to save alignment to' (another file name: '(saveSform) <name> is not an mrSession
    file'); ``session_dir`` gives it for a script. Opened in this program (MATLAB's 'mrLoadRet is
    open on session ...' question only when another session is open here; ``matlab=True``: as
    MATLAB asks it, see :func:`_open_view`). Then 'Choose groups to export alignment to' (a
    checkbox per group, all ticked; ``groups``: the group names for a script); mrSession.mat is
    read again if another program changed it meanwhile (not with ``matlab=True``). For each scan
    of each chosen group: 'Nifti hdr for scan <s> in <group> group has been modified' when its
    stored sform differs; the scan file's header gets ``sform`` and ``basesformcode`` (exactly
    that code, also 0, as cbiWriteNiftiHeader writes it -- with a warning first,
    :data:`SFORM_CODE_0_WARNING`, not in MATLAB; likewise :data:`SFORM_CODE_UNUSED_WARNING` for a
    code mrLoadRet does not use, 2 or 4 -- anything but 0, 1 and 3 --: a warning, the export goes
    on), is read back (mlrImageReadNiftiHeader) into the
    scan's niftiHdr; a non-empty vol2tal replaces the scan's (with '(saveSform) Overwriting an
    old Tal xForm' when it had one), a non-empty vol2mag too; a missing file: '(saveSform) Could
    not open file <path>'. mrSession.mat is saved. Then, when the session has mrLastView.mat:
    'Choose bases to remove' lists its bases (none ticked; ``remove_bases``: their 1-based numbers
    for a script) and those chosen are taken out of it. The view is deleted; a message says that
    a mrLoadRet window open on the session must reopen it to see the new alignment.

    Not in MATLAB: should a header write fail half-way, or mrSession.mat not be saved (another
    program changed it and overwriting it was cancelled -- then a SessionChangedError saying so
    is raised), every scan header written is put back as it was (and the scans' fields in
    memory): nothing is exported.

    Returns the list of scan files written (None when nothing was done)."""
    chosen = _choose_session("Save alignment to %s?",
                             "Choose a mrSession.mat file to save alignment to", "saveSform",
                             session_dir)
    if chosen is None:
        return None
    path, from_dialog = chosen
    v = _open_view(path, from_dialog, "saveSform", matlab=matlab)
    if v is None:
        return None
    try:
        names = list(view_get(v, "groupNames") or [])
        if groups is None:
            params = _checkbox_dialog("Choose groups to export alignment to", names,
                                      lambda n: f"Export alignment to group {n}")
            if params is None:
                return None
        else:
            wanted = {fix_bad_chars(str(g)) for g in groups}
            params = {fix_bad_chars(n): int(fix_bad_chars(n) in wanted) for n in names}
        if not matlab:
            v = _read_again_if_changed(v, path, "saveSform")
        sform = np.asarray(sform, dtype=float)
        # the scans to update, and a check of every file before anything is written
        todo = []
        for g in range(1, int(view_get(v, "numberofGroups")) + 1):
            gname = view_get(v, "groupName", g)
            if not params.get(fix_bad_chars(gname)):
                continue
            for s in range(1, int(view_get(v, "nScans", g) or 0) + 1):
                todo.append((g, gname, s, view_get(v, "tseriesPath", s, g)))
        present = [f for _, _, _, f in todo if os.path.isfile(f)]
        problems = [p for p in (header_write_problem(f) for f in present) if p]
        if todo and not matlab and not np.all(np.isfinite(sform)):
            problems.insert(0, "the alignment's sform is not finite (NaN or Inf)")
        if problems:
            mlr.warn("(saveSform) The alignment was not exported (nothing written): "
                     + "; ".join(problems))
            return None
        if present and not matlab:
            code = _code_of(basesformcode)
            if code == 0:
                mlr.warn(SFORM_CODE_0_WARNING)
            elif code not in (1.0, 3.0):
                mlr.warn(SFORM_CODE_UNUSED_WARNING.format(code="%g" % code))
        if todo:
            check_session_file("Export to mrLoadRet-4.5")
        written, originals, remembered = [], {}, []
        change_before = mlr.unsaved_change
        filename = None
        try:
            for g, gname, s, filename in todo:
                curhdr = view_get(v, "niftiHdr", s, g)
                old = curhdr.get("sform44") if isinstance(curhdr, MatStruct) else None
                if not isinstance(curhdr, MatStruct) or "sform44" not in curhdr \
                        or not _isequal(old, sform):
                    mlr.disp(f"Nifti hdr for scan {s} in {gname} group has been modified")
                if not os.path.isfile(filename):
                    mlr.disp(f"(saveSform) Could not open file {filename}")
                    continue
                sp = _scan_params(g, s)
                if sp is not None:
                    remembered.append(_remember_scan(sp))
                key = _header_key(filename)
                if key not in originals:
                    originals[key] = (filename, _header_backup(filename))
                _write_scan_sform(filename, sform, basesformcode, matlab=matlab)
                written.append(filename)
                from ..io import mlrimage
                view_set(v, "niftiHdr", mlrimage.read_nifti_header(filename), s, g)
                if not _isempty(vol2tal):
                    if not _isempty(view_get(v, "scanvol2tal", s, g)):
                        mlr.warn("(saveSform) Overwriting an old Tal xForm")
                    view_set(v, "scanvol2tal", np.asarray(vol2tal, dtype=float), s, g)
                if not _isempty(vol2mag):
                    view_set(v, "scanvol2mag", np.asarray(vol2mag, dtype=float), s, g)
            filename = None
            save_session()
        except BaseException as e:
            failed = _put_headers_back(originals)
            _restore_scans(remembered)
            mlr.unsaved_change = change_before
            if isinstance(e, SessionChangedError):
                raise _export_cancelled(e, len(originals), failed) from e
            what = (f"(saveSform) Writing the header of {filename} failed ({type(e).__name__}: "
                    f"{e})" if filename is not None else
                    f"(saveSform) mrSession.mat could not be saved ({type(e).__name__}: {e})")
            mlr.warn(_undone_text(what + "; nothing was exported (mrSession.mat was not changed)",
                                  len(originals), failed))
            raise
        _last_view_part(path, remove_bases)
        if written and not matlab:
            mlr.disp(f"(saveSform) The alignment is saved in session {get_last_dir(path)}: a "
                     "mrLoadRet window -- mrPyTools' or MATLAB's -- that has this session open "
                     "still shows the old one; close the session there and open it again to see "
                     "the new alignment.")
        return written
    finally:
        _end_view(v)


def _code_of(code) -> float:
    """A sform_code as a number ([] -> 0)."""
    return 0.0 if _isempty(code) else float(np.ravel(np.asarray(code, dtype=float))[0])


def _export_cancelled(e, n, failed):
    """The SessionChangedError of an Export to mrLoadRet-4.5 whose save of mrSession.mat was
    declined (another program changed the file, overwriting it was cancelled) -- after the scan
    headers it had written were put back: nothing was exported, which its texts say."""
    describe = ""
    change = getattr(e, "change", None)
    if change is not None:
        try:
            describe = f" ({change.describe()})"
        except Exception:  # noqa: BLE001
            describe = ""
    text = (f"'Export to mrLoadRet-4.5' was undone: mrSession.mat was changed by another program "
            f"(MATLAB's mrLoadRet?) after mrPyTools read it{describe}, and overwriting it was "
            "cancelled. ")
    text += _undone_text("Nothing was exported", n, failed) + (
        ". Close the session in the other program (its next save of mrSession.mat would undo an "
        "export), then export again: the session is read again then.")
    summary = ("'Export to mrLoadRet-4.5' was undone: mrSession.mat was changed by another "
               "program, and overwriting it was cancelled (the scan headers were put back)")
    if failed:
        summary = text
    return SessionChangedError(text, change, summary=summary)


def _write_scan_sform(filename, sform, code, *, matlab):
    """saveSform's write of one scan's header: by default only its sform and sform_code;
    ``matlab``: the header mlrImageReadNiftiHeader makes, with the sform set, written whole
    (cbiWriteNiftiHeader)."""
    code = 0.0 if _isempty(code) else float(np.ravel(np.asarray(code, dtype=float))[0])
    if matlab:
        from ..io import mlrimage
        h = mlrimage.read_nifti_header(filename)
        h = nifti_io.set_sform(h, sform)
        h.sform_code = code
        return write_sform_into_header(filename, sform, code,
                                       matlab_header=_cbi_header_bytes(h, filename))
    return write_sform_into_header(filename, sform, code)


# ==============================================================================================
# mrLastView.mat
# ==============================================================================================
def _last_view_bases(path):
    """view.baseVolumes of mrLastView.mat, decoded alone (io/matsplice.py read_struct_field: the
    file is memory-mapped, the rest of it neither decoded nor held in memory); None when the
    view has no such field."""
    from ..io.matsplice import read_struct_field
    try:
        return read_struct_field(path, "view", "baseVolumes")
    except KeyError:
        return None


def _as_list(bases) -> list:
    if bases is None or is_empty(bases):
        return []
    if isinstance(bases, MatStruct):
        return [bases]
    if isinstance(bases, MatStructArray):
        return list(bases)
    return []


def _base_names(bases) -> list:
    return [str(b.get("name") or "") for b in _as_list(bases)]


def last_view_base_names(path) -> list:
    """The names of the bases in mrLastView.mat (viewGet(view,'baseNames') of its view)."""
    return _base_names(_last_view_bases(path))


def remove_last_view_bases(path, numbers, *, expect_names=None) -> list:
    """``view.baseVolumes(baselist) = []`` in mrLastView.mat ``path`` (``numbers``: 1-based).

    The bases left are copied byte for byte -- io/matsplice.py remove_struct_array_elements --,
    so the graphics handles MATLAB's mrSaveView stores in each base's ``h`` (MCOS objects, which
    mrPyTools' MAT writer cannot write) keep their bytes, as does the subsystem data they refer
    to; every other field of the view and viewSettings keep theirs; the file written is read back
    and checked before it replaces mrLastView.mat. ``expect_names``: the bases' names as the
    user was shown them -- the file is read again here, and when its bases are no longer those
    (another program saved it meanwhile) nothing is removed (MatFileError), since the numbers
    would name other bases. Returns the names of the bases left."""
    from ..io.matsplice import remove_struct_array_elements
    names = last_view_base_names(path)
    if expect_names is not None and list(expect_names) != names:
        raise matfile.MatFileError(
            "its bases changed since they were listed (another program saved it?): they are "
            f"now {names or 'none'}, not {list(expect_names)}; nothing was removed")
    drop = sorted({int(n) - 1 for n in numbers})
    out = remove_struct_array_elements(path, path, "view", "baseVolumes", drop, verify=True)
    return [names[i] for i in out["kept"]]


def last_view_removal_problem(path):
    """Why the bases of mrLastView.mat ``path`` cannot be removed by mrPyTools -- a MAT v7.3 or
    big-endian file, a view that is not a 1x1 struct, a baseVolumes that is not a struct array,
    a file or folder that is not writable, a file of 2 GB or more (MATLAB would save it as v7.3)
    -- or None."""
    from ..io.matsplice import struct_array_deletion_problem
    if os.path.getsize(path) >= 2e9:
        return ("it is 2 GB or more: MATLAB would save it with -v7.3, which mrPyTools cannot "
                "write")
    return struct_array_deletion_problem(path, "view", "baseVolumes")


def _last_view_part(home, remove_bases=None):
    """saveSform.m's end: mrLastView.mat's bases chosen in 'Choose bases to remove' (selectInList
    of its view's bases, none preselected; ``remove_bases`` for a script) are taken out of it.

    Not in MATLAB: when mrPyTools cannot remove them (:func:`last_view_removal_problem`) the user
    is told so before the dialog, with how to remove them by hand; the names shown are checked
    against the file again just before the removal (:func:`remove_last_view_bases`)."""
    from ..core.selectinlist import select_in_list
    path = os.path.join(home, "mrLastView.mat")
    if not os.path.isfile(path):
        return None
    try:
        bases = _last_view_bases(path)
    except Exception as e:  # noqa: BLE001  (MATLAB's try/catch around mlrLoadLastView)
        mlr.disp(LAST_VIEW_ERROR)
        mlr.disp(f"(saveSform) ({type(e).__name__}: {e})")
        return None
    names = _base_names(bases)
    if names:
        problem = last_view_removal_problem(path)
        if problem:
            mlr.warn(f"(saveSform) mrPyTools cannot remove base anatomies from mrLastView.mat "
                     f"({problem}). If some of its bases ({', '.join(names)}) have another sform "
                     "than the scans now have, remove them by hand: open the session in "
                     "mrLoadRet, View > Remove Many Base Anatomies, then quit it (mrLastView.mat "
                     "is saved again).")
            return None
    if remove_bases is None:
        stand_in = View(MatStruct(baseVolumes=bases if bases is not None else MatStructArray(
            [], [], (0, 0))))
        baselist = select_in_list(stand_in, "base", "Choose bases to remove", [])
    else:
        baselist = [int(n) for n in remove_bases]
    if not baselist:
        return None
    mlr.disp("(saveSform) Removing base anatomies from mrLastView. Note that if  you have a "
             "session open, you still have to remove the bases manually.")
    try:
        return remove_last_view_bases(path, baselist, expect_names=names)
    except (matfile.MatFileError, OSError) as e:
        mlr.warn(f"(saveSform) mrLastView.mat was not changed: {e}")
        return None


# ==============================================================================================
# Talairach > Export Talairach to mrLR4.5: exportTal2mrLR
# ==============================================================================================
def export_tal_to_mrlr(state, *, session_dir=None, types=None, groups=None, rois=None,
                       bases=None, matlab: bool = False):
    """exportTal2Session_Callback (Talairach > Export Talairach to mrLR4.5):
    ``exportTal2mrLR(volBase.vol2tal, volBase.vol2mag, volBase.talInfo)``
    (:func:`export_tal2mrlr`). Writes into a session: use a copy when trying it."""
    base = state.vol_base if isinstance(state.vol_base, MatStruct) else None
    if base is None:
        mlr.warn("(mrAlignGUI) No volume loaded")
        return None
    vol2tal = base.get("vol2tal")
    if _isempty(vol2tal):
        mlr.warn("(mrAlignGUI) The destination volume has no Talairach transform (vol2tal): "
                 "set it first (Talairach > Set Talairach Tranform)")
        return None
    if refuse_read_only(state, "Export Talairach to mrLR4.5", "a session"):
        return None
    return export_tal2mrlr(vol2tal, base.get("vol2mag"), base.get("talInfo"),
                           session_dir=session_dir, types=types, groups=groups, rois=rois,
                           bases=bases, matlab=matlab)


def _skip_question(text):
    """exportTal2mrLR's 'Skip this ...?' question (Skip / Continue / Abort, Skip preselected) as
    MATLAB means it: (skip, abort)."""
    answer = mlr.ui.ask_question(text, SKIP_CHOICES, "Skip")
    if answer in ("Skip", "", None):
        return True, False
    if answer == "Continue":
        return False, False
    return True, answer == "Abort"


_SFORM3 = ("(exportTal2mrLR) {what} with a Talairach transformation (e.g., its sform_code is 3), "
           "so changing its TalInfo will create too many problems. We may be able to support "
           "this type of change later, but for now, you need to stick with the transform youve "
           "got.")


def export_tal2mrlr(vol2tal, vol2mag, tal_info=None, *, session_dir=None, types=None,
                    groups=None, rois=None, bases=None, matlab: bool = False):
    """exportTal2mrLR(vol2tal, vol2mag, talInfo): the Talairach transform of the canonical volume
    into a session's scans, ROIs and base anatomies.

    The session as :func:`save_sform` finds it ('Save Talairach information to <folder>?', 'Choose
    a mrSession.mat file to save Talairach information to'). 'Choose types of files to export
    Talairach information to' (Bases_, ROIs_, EPIs_, all ticked; ``types``: the names for a
    script). EPIs_: 'Choose groups to export Talairach information to' (``groups``); for each
    scan: skipped with a warning when its sform_code is 3, asked about ('Scan <s> in <group>
    group is aligned to a different volume. ...': Skip, Continue, Abort) when its vol2mag differs
    from the volume's; otherwise vol2tal and vol2mag set (with MATLAB's messages) and viewSet
    'scanTalInfo' (MATLAB's unknown parameter: its warning). mrSession.mat is saved (also when no
    scan was chosen). ROIs_: the ROIs chosen in loadROI's file dialog (``rois``: their files),
    each checked the same way, given vol2tal / vol2mag and saved (saveROI, no question). Bases_:
    'Would you like to choose another base to add the Talaiarch transform to?' -- after each
    answer loadAnat's file dialog (also after No, as MATLAB; without a GUI a cancelled dialog ends
    the loop, whose question would otherwise answer Yes forever) --, or the anatomy files
    ``bases``; then each base loaded checked, given vol2tal / vol2mag and saved into the
    session's Anatomy folder (saveAnat, no question). Abort ends without saving what is left.
    The view is deleted at the end (MATLAB leaves it open). Returns a dict of what was written
    ('scans', 'rois', 'bases'), or None when nothing was."""
    chosen = _choose_session("Save Talairach information to %s?",
                             "Choose a mrSession.mat file to save Talairach information to",
                             "exportTal2mrLR", session_dir)
    if chosen is None:
        return None
    path, from_dialog = chosen
    v = _open_view(path, from_dialog, "exportTal2mrLR", matlab=matlab)
    if v is None:
        return None
    done = {"scans": [], "rois": [], "bases": []}
    try:
        list_ops = ["Bases_", "ROIs_", "EPIs_"]
        if types is None:
            info = [[op, 1, "type=checkbox", f"Export Talairach information to {op}"]
                    for op in list_ops]
            info[2][3] = "You will have a chance to choose groups later"
            tal_params = mlr.ui.params_dialog(
                "Choose types of files to export Talairach information to", info, modal=True)
            if tal_params is None:
                return None
        else:
            tal_params = {op: int(op in types or op.rstrip("_") in types) for op in list_ops}
        vol2tal = np.asarray(vol2tal, dtype=float)
        vol2mag = None if _isempty(vol2mag) else np.asarray(vol2mag, dtype=float)
        group_names = list(view_get(v, "groupNames") or [])
        remembered = []
        change_before = mlr.unsaved_change

        # --- EPIs ------------------------------------------------------------------------------
        if tal_params.get("EPIs_"):
            if groups is None:
                group_params = _checkbox_dialog(
                    "Choose groups to export Talairach information to", group_names,
                    lambda n: f"Export Talairach information to group {n}")
                if group_params is None:
                    return None
            else:
                wanted = {fix_bad_chars(str(g)) for g in groups}
                group_params = {fix_bad_chars(n): int(fix_bad_chars(n) in wanted)
                                for n in group_names}
            if not matlab:
                v = _read_again_if_changed(v, path, "exportTal2mrLR")
                group_names = list(view_get(v, "groupNames") or [])
            for g in range(1, int(view_get(v, "numberofGroups")) + 1):
                gname = view_get(v, "groupName", g)
                if not group_params.get(fix_bad_chars(gname)):
                    continue
                for s in range(1, int(view_get(v, "nScans", g) or 0) + 1):
                    code = view_get(v, "scansformcode") if matlab else \
                        view_get(v, "scansformcode", s, g)
                    cur_tal = view_get(v, "scanVol2Tal", s, g)
                    cur_mag = view_get(v, "scanVol2Mag", s, g)
                    skip = False
                    if not _isempty(code) and float(np.ravel(code)[0]) == 3:
                        mlr.warn(_SFORM3.format(
                            what=f"Scan {s} in group {group_names[g - 1]}  has been directly "
                                 f"aligned to a base"))
                        skip = True
                    elif not _isequal(cur_mag, vol2mag) and not _isempty(cur_mag):
                        skip, abort = _skip_question(
                            f"Scan {s} in {group_names[g - 1]} group is aligned to a different "
                            "volume. This is almost certainly an error. Please indicate whether "
                            "to continue anyway, or skip saving the Talairach transform to this "
                            "scan (recommended).")
                        if abort:
                            mlr.warn("(exportTal2mrLR) Exiting and not saving the Talairach "
                                     "information.")
                            return None
                        if not skip:
                            mlr.disp(f"vol2mag for scan {s} in {group_names[g - 1]} group has "
                                     "been changed")
                    if skip:
                        continue
                    if not _isequal(cur_tal, vol2tal):
                        what = "added" if _isempty(cur_tal) else "changed"
                        mlr.disp(f"vol2tal for scan {s} in {group_names[g - 1]} group has been "
                                 f"{what}")
                    if _isempty(cur_mag):
                        mlr.disp(f"vol2mag for scan {s} in {group_names[g - 1]} group has been "
                                 "added")
                    sp = _scan_params(g, s)
                    if sp is not None:
                        remembered.append(_remember_scan(sp))
                    view_set(v, "scanvol2tal", vol2tal, s, g)
                    view_set(v, "scanvol2mag", vol2mag, s, g)
                    view_set(v, "scanTalInfo", tal_info, s, g)    # (no such parameter)
                    done["scans"].append((gname, s))
        try:
            if done["scans"]:
                check_session_file("Export Talairach to mrLR4.5")
            save_session()
        except SessionChangedError as e:
            _restore_scans(remembered)
            mlr.unsaved_change = change_before
            raise _tal_cancelled(e, bool(done["scans"])) from e

        # --- ROIs ------------------------------------------------------------------------------
        if tal_params.get("ROIs_"):
            from ..roi.ops import load_roi, save_roi
            load_roi(v, rois)
            for r in range(1, int(view_get(v, "nrois") or 0) + 1):
                name = view_get(v, "roiname", r)
                code = view_get(v, "roisformcode", r)
                cur_tal = view_get(v, "roiVol2Tal", r)
                cur_mag = view_get(v, "roiVol2Mag", r)
                skip = False
                if not _isempty(code) and float(np.ravel(code)[0]) == 3:
                    mlr.warn(_SFORM3.format(what=f"ROI {name} has been defined on a base "))
                    skip = True
                elif not _isequal(cur_mag, vol2mag) and not _isempty(cur_mag):
                    skip, abort = _skip_question(
                        f"ROI {name} is defined relative to a different volume. This is almost "
                        "certainly an error. Please indicate whether to continue anyway, or skip "
                        "saving the Talairach transformation to this this ROI (recommended).")
                    if abort:
                        mlr.warn("(exportTal2mrLR) Exiting and not saving the Talairach "
                                 "information to ROIs or bases.")
                        return done
                    if not skip:
                        mlr.disp(f"vol2mag for ROI {name} has been changed")
                if skip:
                    continue
                if not _isequal(cur_tal, vol2tal):
                    what = "added" if _isempty(cur_tal) else "modified"
                    mlr.disp(f"vol2tal for ROI {name} has been {what}")
                if _isempty(cur_mag):
                    mlr.disp(f"vol2mag for ROI {name} has been added")
                view_set(v, "roivol2tal", vol2tal, r)
                view_set(v, "roivol2mag", vol2mag, r)
                written = save_roi(v, r, confirm=False)
                if written:
                    done["rois"].append(written)

        # --- bases -----------------------------------------------------------------------------
        if tal_params.get("Bases_"):
            from ..edit.filesave import save_base
            from ..io.anat import load_anat
            mlr.disp("You will now choose base anatomies one at a time to save the Talaiarach "
                     "information to.")
            if bases is not None:
                for p in bases:
                    v, _ = load_anat(v, os.path.basename(os.fspath(p)),
                                     os.path.dirname(os.path.abspath(os.fspath(p))))
            bases_over = bases is not None
            while not bases_over:
                ask = mlr.ui.ask_question("Would you like to choose another base to add the "
                                          "Talaiarch transform to?", _YES_NO_CANCEL, "Yes")
                if ask != "Yes":
                    bases_over = True
                n_before = int(view_get(v, "numbase") or 0)
                v, _ = load_anat(v)
                if not mlr.ui.draws and int(view_get(v, "numbase") or 0) == n_before:
                    # no GUI: the question's default is Yes forever -- a cancelled file dialog
                    # ends the loop (MATLAB would ask again)
                    bases_over = True
            for b in range(1, int(view_get(v, "numbase") or 0) + 1):
                name = view_get(v, "basename", b)
                code = view_get(v, "basesformcode", b)
                cur_tal = view_get(v, "baseVol2Tal", b)
                cur_mag = view_get(v, "baseVol2Mag", b)
                skip = False
                if not _isempty(code) and float(np.ravel(code)[0]) == 3:
                    mlr.warn(_SFORM3.format(what=f"Base {name} has been defined from a base "))
                    skip = True
                elif not _isequal(cur_mag, vol2mag) and not _isempty(cur_mag):
                    skip, abort = _skip_question(
                        f"Base {name} is defined relative to a different volume. This is almost "
                        "certainly an error. Please indicate whether to continue anyway, or skip "
                        "saving the Talairach transformation to this this base (recommended).")
                    if abort:
                        mlr.warn("(exportTal2mrLR) Exiting and not saving the Talairach "
                                 "information to base anatomies.")
                        return done
                    if not skip:
                        mlr.disp(f"vol2mag for Base {name} has been changed")
                if skip:
                    continue
                if not _isequal(cur_tal, vol2tal):
                    what = "added" if _isempty(cur_tal) else "modified"
                    mlr.disp(f"vol2tal for Base {name} has been {what}")
                if _isempty(cur_mag):
                    mlr.disp(f"vol2mag for Base {name} has been added")
                view_set(v, "basevol2tal", vol2tal, b)
                view_set(v, "basevol2mag", vol2mag, b)
                written = save_base(v, b, confirm=False)
                if written:
                    done["bases"].append(written)
        if not matlab and any(done.values()):
            mlr.disp(f"(exportTal2mrLR) The Talairach information is saved in session "
                     f"{get_last_dir(path)}: a mrLoadRet window -- mrPyTools' or MATLAB's -- that "
                     "has this session open still has the old one; close the session there and "
                     "open it again.")
        return done
    finally:
        _end_view(v)


def _tal_cancelled(e, scans):
    """The SessionChangedError of an Export Talairach whose save of mrSession.mat was declined:
    nothing was written -- the scans' transforms were set in memory only (put back now) and the
    ROIs and bases come after --, which its texts say."""
    describe = ""
    change = getattr(e, "change", None)
    if change is not None:
        try:
            describe = f" ({change.describe()})"
        except Exception:  # noqa: BLE001
            describe = ""
    text = (f"'Export Talairach to mrLR4.5' was not done: mrSession.mat was changed by another "
            f"program (MATLAB's mrLoadRet?) after mrPyTools read it{describe}, and overwriting it "
            "was cancelled. Nothing was written"
            + (" (the scans' Talairach transforms were not saved, no ROI or base was changed)"
               if scans else " (no ROI or base was changed)")
            + ". Close the session in the other program (its next save of mrSession.mat would "
              "undo an export), then export again: the session is read again then.")
    summary = ("'Export Talairach to mrLR4.5' was not done: mrSession.mat was changed by another "
               "program, and overwriting it was cancelled (nothing was written)")
    return SessionChangedError(text, change, summary=summary)


#: mrAlignGUI.fig's menu items (state.MENU_TAGS) this module implements: Tag -> function,
#: called as ``fn(state)``
MENU_COMMANDS = {"exportMrLoadRet4": export_mrloadret4, "exportTal2Session": export_tal_to_mrlr}
