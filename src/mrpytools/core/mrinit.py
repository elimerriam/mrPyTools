"""Creating a session: mrInit (``mrLoadRet/Init/mrInit.m``) and makeEmptyMLRDir.

==============================================  ============================================
MATLAB                                          Python
==============================================  ============================================
``mrInit(sessionParams, groupParams, ...)``     :func:`mr_init`
``makeEmptyMLRDir(dirname, ...)``               :func:`make_empty_mlr_dir`
``mrReadme(session, groups)``                   :func:`mr_readme`
``fixFramePeriods(...)``                        :func:`fix_frame_periods`
``isgroup(group)`` (2 outputs)                  :func:`isgroup`
==============================================  ============================================

Scripting, as in MATLAB::

    from mrpytools.core.mrinit import mr_init
    sp, gp = mr_init(home_dir=".", just_get_params=True, default_params=True)
    sp["subject"] = "s0123"; gp["description"] = ["cw", "ccw"]; gp["junkFrames"] = [8, 8]
    gp["nFrames"] = [160, 160]
    mr_init(sp, gp, home_dir=".")

MATLAB works in the current directory; ``home_dir`` (default: the current directory) is the
session directory. Parameter structs are dicts with MATLAB's field names (``paramInfo``
included, as mrParamsDefault returns it); grouped fields are lists, one entry per scan.

Dialogs go through ``mlr.ask`` (see core/mlr.py): the session dialog as
``mlr.ask(title, paramsInfo, defaults)`` where ``defaults`` is exactly what MATLAB's
mrParamsDefault returns; the group dialog ('Choose group parameters', one row per parameter and
a scan stepper) with the rows and the scan-1 values of :class:`MrInitGroupDialog`, which keeps
the per-scan values and runs mrInit's callbacks (mrInitJunkFrames, mrInitCopyParameters) -- so
without a GUI, mrInit() behaves like ``defaultParams=1``. In a window: ``mrpytools init
[session]`` (gui/initapp.py). askuser questions as ``mlr.ask(question, ["Yes", "No"],
default)`` with default "No" where the answer is destructive (overwrite mrSession.mat -- unless
``overwrite=True/False`` decides --, rewrite NIfTI headers, replace Readme.txt) and "Yes" for
continuing into an existing directory (makeEmptyMLRDir aborts anyway if it already holds an
mrSession.mat).
"""

from __future__ import annotations

import os
import re

import numpy as np

from ..io import matfile
from ..io import mlrimage
from ..io import nifti as nifti_io
from ..io.matfile import MatStruct, MatStructArray, as_list, is_empty
from ..mlab import as_cell_items, as_row, cell_row
from .mlr import mlr
from .mlrutil import datestr_now
from .prefs import get_pref
from .validate import isscan

__all__ = ["mr_init", "MrInitGroupDialog", "make_empty_mlr_dir", "mr_readme", "fix_frame_periods",
           "isgroup", "put_on_top_of_list", "MR_LOADRET_VERSION", "SESSION_DIALOG_TITLE"]

MR_LOADRET_VERSION = 4.7          # mrLoadRetVersion.m
MIN_FRAME_PERIOD = 0.01           # s; outside [min, max] the user is asked (fixFramePeriods)
MAX_FRAME_PERIOD = 100.0
SESSION_DIALOG_TITLE = "Initialize session for mrTools"     # mrInit.m:79 (makeEmptyMLRDir's too)


# ----------------------------------------------------------------------------------------------
# small MATLAB helpers
# ----------------------------------------------------------------------------------------------
def put_on_top_of_list(top_val, in_list):
    """putOnTopOfList(topVal, inList): ``topVal`` first, then the other entries of inList."""
    if is_empty(in_list):
        in_list = []
    if is_empty(top_val):
        return in_list
    lst = list(in_list) if isinstance(in_list, (list, tuple)) else (
        list(in_list.ravel(order="F")) if isinstance(in_list, np.ndarray) and in_list.dtype == object
        else [in_list])
    out = [top_val]
    for x in lst:
        if not _isequal(x, top_val):
            out.append(x)
    return out


def _isequal(a, b) -> bool:
    if isinstance(a, str) or isinstance(b, str):
        return isinstance(a, str) and isinstance(b, str) and a == b
    try:
        return bool(np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True))
    except TypeError:
        return a == b


def _askuser(question, default: str) -> bool:
    """askuser(question) through mlr.ask; True for 'Yes'."""
    if isinstance(question, (list, tuple)):
        question = "\n".join(question)
    return mlr.ask(question, ["Yes", "No"], default) == "Yes"


def _popup_default(value):
    """What mrParamsDefault returns for a popupmenu/string parameter given its value."""
    if isinstance(value, (list, tuple)) or (isinstance(value, np.ndarray) and value.dtype == object):
        lst = as_cell_items(value)
        if len(lst) == 0:
            return ""      # Deviation: MATLAB errors indexing an empty popup list
        return lst[0]
    return "" if is_empty(value) else value


def _string_default(value):
    """mrParamsParse: an empty default becomes ''."""
    return "" if is_empty(value) else value


def _nums(x) -> list[float]:
    if x is None:
        return []
    if isinstance(x, (list, tuple)):
        return [float(np.ravel(v)[0]) for v in x]
    return [float(v) for v in np.ravel(np.asarray(x, dtype=float), order="F")]


def _strtok(s: str, delim: str) -> str:
    """strtok(s, delim): first token, leading delimiters skipped."""
    s = s.lstrip(delim)
    for i, c in enumerate(s):
        if c in delim:
            return s[:i]
    return s


def _session_params_info(description, subject, operator, magnet, coil, pulse_sequence,
                         pulse_sequence_type: bool):
    info = [
        ["description", description, "type=string",
         "Description of the session. Can be anything to help you remember what the session was"],
        ["subject", subject, "type=string",
         "Subject ID. Use an identifier that does not break the subject confidentiality"],
        ["operator", operator, "type=string", "Person who operated the scanner"],
        ["magnet", magnet, "type=popupmenu", "Choose which magnet you scanned on"],
        ["coil", coil, "type=popupmenu", "Choose which coil you used"],
        ["pulseSequence", pulse_sequence] + (["type=popupmenu"] if pulse_sequence_type else [])
        + ["Choose which pulse sequence you scanned with"],
        ["pulseSequenceText", "",
         "Optional: enter some text to describe or qualify the pulseSequence text. This will get "
         "appended to the pulseSequence name chosen above"],
    ]
    defaults = {
        "description": _string_default(description),
        "subject": _string_default(subject),
        "operator": _string_default(operator),
        "magnet": _popup_default(magnet),
        "coil": _popup_default(coil),
        "pulseSequence": _popup_default(pulse_sequence),
        "pulseSequenceText": "",
        "paramInfo": info,
    }
    return info, defaults


def _make_session(sp, base=None) -> MatStruct:
    s = MatStruct() if not isinstance(base, MatStruct) else base.copy(deep=False)
    s.mrLoadRetVersion = MR_LOADRET_VERSION
    s.description = sp["description"]
    s.subject = sp["subject"]
    s.operator = sp["operator"]
    s.magnet = sp["magnet"]
    s.coil = sp["coil"]
    s.protocol = f"{_str(sp['pulseSequence'])}: {_str(sp['pulseSequenceText'])}"
    return s


def _str(x) -> str:
    return "" if is_empty(x) else str(x)


def isgroup(group):
    """isgroup.m (2 outputs): ``(tf, group)`` with auxParams [] added and fields sorted."""
    if not isinstance(group, MatStruct):
        return False, group
    g = group.copy(deep=False)
    tf = all(f in g for f in ("name", "scanParams"))
    if "auxParams" not in g:
        g.auxParams = None
    g.orderfields()
    return tf, g


# ----------------------------------------------------------------------------------------------
# mrInit
# ----------------------------------------------------------------------------------------------
def mr_init(session_params=None, group_params=None, *, home_dir=None,
            just_get_params: bool = False, default_params: bool = False, make_readme: bool = True,
            overwrite=None, magnet=None, coil=None, pulse_sequence=None, subject=None,
            operator=None, description=None, stimfile_match_list=None):
    """[sessionParams groupParams] = mrInit(sessionParams,groupParams,...)

    Creates ``<home_dir>/mrSession.mat`` with a 'Raw' group holding every 3-D/4-D image in
    ``Raw/TSeries`` (and Readme.txt). Returns ``(session_params, group_params)`` (dicts), or
    ``(None, None)`` if cancelled / no scans.

    ``overwrite`` (port only) decides what happens when mrSession.mat already exists: None
    asks, as MATLAB's askuser (No without a GUI); True replaces it without asking (the old file
    becomes mrSession.old.mat, as for Yes); False never replaces it (0 and 1 count as False and
    True; anything else is refused with a TypeError before anything is asked or read -- a text
    such as 'no' would otherwise be true). When the old file is kept,
    '(mrInit) mrSession.mat already exists and was not overwritten: nothing saved' is said
    (MATLAB says nothing then). A scan whose junkFrames + nFrames exceed its frames, or whose
    junkFrames or nFrames is not a number of frames (NaN, Inf, negative), is saved as given,
    with a warning (MATLAB saves it without one); so are abnormal frame periods the user keeps
    (No to fixFramePeriods' question, the answer without a GUI).
    """
    overwrite = _overwrite_choice(overwrite)
    home = os.path.abspath(os.path.expanduser(os.fspath(home_dir))) if home_dir else os.getcwd()
    session_file = os.path.join(home, "mrSession.mat")
    # MATLAB's 'load mrSession' (done when either params struct is missing and the file
    # exists) leaves session and groups in the workspace; the save code then modifies them,
    # so their other fields, other groups and old auxParams are kept
    loaded = None

    # ---- session params
    if is_empty(session_params):
        if os.path.isfile(session_file):
            loaded = matfile.loadmat(session_file)
            s = loaded["session"]
            magnet = put_on_top_of_list(s.magnet, get_pref("magnet"))
            coil = put_on_top_of_list(s.coil, get_pref("coil"))
            pulse_sequence = put_on_top_of_list(s.protocol, get_pref("pulseSequence"))
            description, subject, operator = s.description, s.subject, s.operator
        else:
            # MATLAB tests isempty('magnet') (the literal string, never empty), so these always
            # go through putOnTopOfList -- which returns the pref list when the argument is []
            magnet = put_on_top_of_list(magnet, get_pref("magnet"))
            coil = put_on_top_of_list(coil, get_pref("coil"))
            pulse_sequence = put_on_top_of_list(pulse_sequence, get_pref("pulseSequence"))
        info, defaults = _session_params_info(description, subject, operator, magnet, coil,
                                              pulse_sequence, pulse_sequence_type=False)
        if default_params:
            session_params = defaults
        else:
            session_params = mlr.ask(SESSION_DIALOG_TITLE, info, defaults)
        if is_empty(session_params):
            return None, None
        session_params = dict(session_params)

    # ---- group params
    if is_empty(group_params):
        tseries_dir = os.path.join(home, "Raw", "TSeries")
        if os.path.isfile(session_file):
            loaded = matfile.loadmat(session_file)
            g1 = as_list(loaded["groups"])[0]
            sps = as_list(g1.scanParams) if g1.scanParams is not None else []
            scan_names = [sp.fileName for sp in sps]
            descriptions = [sp.description for sp in sps]
            total_frames = [sp.totalFrames for sp in sps]
            n_frames = [sp.nFrames for sp in sps]
            junk_frames = [sp.junkFrames for sp in sps]
        else:
            scan_names, descriptions, total_frames, n_frames, junk_frames = [], [], [], [], []
            for name in mlrimage.get_all_filenames(tseries_dir, must_not_have_dot_in_filename=True):
                h = mlrimage.header_load(os.path.join(tseries_dir, name))
                n_dim = int(np.ravel(h.nDim)[0]) if h is not None else 0
                if n_dim in (3, 4):
                    scan_names.append(name)
                    descriptions.append("")
                    nt = float(np.ravel(h.dim)[3]) if n_dim == 4 else 1.0
                    total_frames.append(nt)
                    n_frames.append(nt)
                    junk_frames.append(0.0)
                else:
                    mlr.disp(f"(mrInit) File {name} is not a 4D Nifti file")
        n_scans = len(scan_names)
        if n_scans == 0:
            mlr.disp("(mrInit) Could not find any valid scans in Raw/TSeries")
            return None, None

        info = [
            ["scanNum", 1, "incdec=[-1 1]", f"minmax=[1 {n_scans}]", "The scanNumber", "editable=0"],
            ["name", scan_names, "group=scanNum", "type=string", "editable=0", "Names of scans"],
            ["totalFrames", total_frames, "group=scanNum", "type=numeric", "Number of frames in scan",
             "editable=0"],
            ["description", descriptions, "group=scanNum", "type=string", "Description of scans"],
            ["nFrames", n_frames, "group=scanNum", "type=numeric", "Number of frames to use in scan"],
            ["junkFrames", junk_frames, "group=scanNum", "type=numeric",
             "Number of frames to junk at beginning of each scan", "callback", "mrInitJunkFrames"],
        ]
        defaults = {"scanNum": 1.0, "name": list(scan_names),
                    # mrParamsDefault: grouped numeric params become numeric row vectors
                    "totalFrames": as_row([float(x) for x in total_frames]),
                    "description": list(descriptions),
                    "nFrames": as_row([float(x) for x in n_frames]),
                    "junkFrames": as_row([float(x) for x in junk_frames])}
        stim_names, stim_vols = _get_stim_files(os.path.join(home, "Etc"))
        stim_match = None
        if stim_names:
            if is_empty(stimfile_match_list):
                stim_match = _match_stim_files(stim_names, stim_vols, total_frames)
            else:
                stimfile_match_list = as_cell_items(stimfile_match_list)
                stim_match = []
                for i in range(len(total_frames)):
                    match = []
                    if len(stimfile_match_list) > i:
                        pre = stimfile_match_list[i]
                        match = [k for k, n in enumerate(stim_names) if n[:len(pre)] == pre]
                    k = match[0] if match else 0
                    stim_match.append(put_on_top_of_list(stim_names[k], stim_names))
            info.append(["stimFile", stim_match, "group=scanNum", "Stimfile to use for this scan"])
            defaults["stimFile"] = [m[0] for m in stim_match]
        info.append(["copy", "", "type=pushbutton", "callback", "mrInitCopyParameters",
                     "buttonString=Copy parameters", "Copy parameters to selected scans",
                     "passParams=1"])
        defaults["copy"] = ""
        defaults["paramInfo"] = info
        if default_params:
            group_params = defaults
        else:
            # mrParamsDialog(paramsInfo,'Choose group parameters'): the per-scan rows switched by
            # the scan stepper and mrInit's two callbacks are MrInitGroupDialog's; without a GUI
            # the answer is its scan-1 values and params() is exactly ``defaults``
            dialog = MrInitGroupDialog(scan_names, total_frames, descriptions, n_frames,
                                       junk_frames, stim_match, info)
            answer = mlr.ask(MrInitGroupDialog.TITLE, dialog.rows(), dialog.defaults())
            if is_empty(answer):
                return None, None
            dialog.finish(dict(answer))
            group_params = dialog.params()
        if is_empty(group_params):
            return None, None
        group_params = dict(group_params)

    if just_get_params:
        return session_params, group_params
    if is_empty(session_params) or is_empty(group_params):
        mlr.disp("(mrInit) No session information saved")
        return session_params, group_params

    # ---- build and save the session
    mlr.disp("(mrInit) Saving session information")
    session = _make_session(session_params,
                            loaded["session"] if loaded is not None and "session" in loaded else None)
    total = _nums(group_params["totalFrames"])
    names = as_cell_items(group_params["name"])
    descs = as_cell_items(group_params["description"])
    junk = _nums(group_params["junkFrames"])
    nfr = _nums(group_params["nFrames"])
    tseries_rel = os.path.join("Raw", "TSeries")
    tseries_dir = os.path.join(home, tseries_rel)
    scan_params = []
    weird = [0.0] * len(total)
    for i in range(len(total)):
        path = os.path.join(tseries_dir, names[i])
        hdr = mlrimage.read_nifti_header(path)
        if hdr is not None:
            _relative_names(hdr, os.path.join(tseries_rel, names[i]))
        if hdr is None:
            from .viewget_analysis import MatlabError
            raise MatlabError(f"(mrInit) Could not read header of {path}")
        sp = MatStruct()
        sp.dataSize = np.asarray(hdr.dim, dtype=float).ravel()[[1, 2, 3]].reshape(1, 3)
        sp.description = descs[i]
        sp.fileName = names[i]
        sp.originalFileName = cell_row([names[i]])
        sp.originalGroupName = cell_row(["Raw"])
        sp.fileType = "Nifti"
        unit = int(float(hdr.xyzt_units)) & 0x38
        pix5 = float(np.ravel(hdr.pixdim)[4])
        if unit == 8:            # seconds
            sp.framePeriod = pix5 / 1
        elif unit == 16:         # milliseconds
            sp.framePeriod = pix5 / 1000
        elif unit == 24:         # microseconds
            # Deviation: mrInit.m:220 divides by 10e6, which is 1e7, so a 2 s TR would become
            # 0.2 s -- inside [MIN_FRAME_PERIOD, MAX_FRAME_PERIOD], so nothing warns.
            sp.framePeriod = pix5 / 1e6
        else:
            # Deviation: MATLAB leaves framePeriod unset ([] for later scans; for the first
            # scan the next line errors). We store [] for every such scan.
            sp.framePeriod = None
        fp = sp.framePeriod
        if fp is not None and (fp > MAX_FRAME_PERIOD or fp < MIN_FRAME_PERIOD):
            weird[i] = fp
        sp.junkFrames = junk[i]
        sp.nFrames = nfr[i]
        sp.niftiHdr = hdr
        sp.totalFrames = float(np.ravel(hdr.dim)[4])
        sp.voxelSize = np.asarray(hdr.pixdim, dtype=float).ravel()[[1, 2, 3]].reshape(1, 3)
        scan_params.append(sp)
        _warn_frames(i + 1, names[i], junk[i], nfr[i], hdr)
        _warn_compressed(i + 1, names[i])

    if any(w != 0 for w in weird):
        scan_params = fix_frame_periods(scan_params, weird, MIN_FRAME_PERIOD, MAX_FRAME_PERIOD,
                                        tseries_rel, home_dir=home, warn_kept="(mrInit)")

    validated, aux = [], []
    stim = as_cell_items(group_params.get("stimFile")) if "stimFile" in group_params else None
    for i, sp in enumerate(scan_params):
        tf, v = isscan(sp)
        if not tf:
            mlr.disp(f"(mrInit) Scan params for {i + 1} did not validate")
        validated.append(v)
        if stim is not None:
            name = stim[i] if stim[i] != "None" else None
            aux.append(MatStruct(stimFileName=_strtok(name, ":") if name is not None else ""))
    groups = _build_groups(loaded, validated, aux if stim is not None else None)

    if os.path.isfile(session_file):
        # (port: overwrite=True / False answers MATLAB's askuser without asking)
        replace = (_askuser("(mrInit) mrSession.mat already exists. Overwrite?", "No")
                   if overwrite is None else overwrite)
        if replace:
            # (a session open read-only refuses before the old file is moved: io/writeguard.py)
            from ..io.writeguard import check_write
            check_write(session_file, what="mrSession.mat")
            check_write(os.path.join(home, "mrSession.old.mat"), what="mrSession.old.mat")
            mlr.disp("(mrInit) Copying old mrSession.mat mrSession.old.mat")
            os.replace(session_file, os.path.join(home, "mrSession.old.mat"))
            mlr.disp("(mrInit) Saving new mrSession")
            matfile.savemat(session_file, {"session": session, "groups": groups})
            if make_readme:
                mr_readme(session, groups, home_dir=home)
        else:
            # (MATLAB says nothing when the answer is No)
            mlr.disp("(mrInit) mrSession.mat already exists and was not overwritten: nothing saved")
    else:
        mlr.disp("(mrInit) Saving new mrSession")
        matfile.savemat(session_file, {"session": session, "groups": groups})
        mlr.disp("(mrInit) Creating Readme")
        if make_readme:
            mr_readme(session, groups, home_dir=home)
    return session_params, group_params


def _overwrite_choice(overwrite):
    """mr_init's ``overwrite``: None, True or False (0 and 1 as False and True); anything else
    raises TypeError -- bool('no') is True, and the old mrSession.mat would be replaced."""
    if overwrite is None or isinstance(overwrite, (bool, np.bool_)):
        return None if overwrite is None else bool(overwrite)
    if isinstance(overwrite, (int, np.integer)) and overwrite in (0, 1):
        return bool(overwrite)
    raise TypeError(f"(mrInit) overwrite must be None, True or False, not {overwrite!r}")


def _fmt_n(x) -> str:
    """A frame count in a message: an integer as such, anything else as %g (NaN as MATLAB)."""
    v = float(x)
    return _nan_inf(v) or (str(int(v)) if v.is_integer() else f"{v:g}")


def _warn_frames(scan, name, junk, n_frames, hdr):
    """Port only: warn when junkFrames or nFrames is not a number of frames -- NaN, Inf or
    negative ('(mrInit) Scan 2 (run02.nii): nFrames NaN is not a number of frames', one warning
    per such value) -- or else when junkFrames + nFrames is more than the frames of the scan's
    file (a 4-D image's dim(5), else 1) -- MATLAB saves such a scan without a word, and the
    analyses then take frames junkFrames+1 .. junkFrames+nFrames past its last one
    (averageTSeries.m:174, loadScan.m:111). The scan is saved as given."""
    bad = False
    for what, x in (("junkFrames", junk), ("nFrames", n_frames)):
        if not (np.isfinite(x) and x >= 0):
            mlr.warn(f"(mrInit) Scan {scan} ({name}): {what} {_fmt_n(x)} is not a number of "
                     "frames")
            bad = True
    if bad:
        return
    dim = np.ravel(np.asarray(hdr.dim, dtype=float))
    frames = float(dim[4]) if dim.size > 4 and int(dim[0]) >= 4 else 1.0
    if junk + n_frames > frames:
        mlr.warn(f"(mrInit) Scan {scan} ({name}): junkFrames {_fmt_n(junk)} + nFrames "
                 f"{_fmt_n(n_frames)} = {_fmt_n(junk + n_frames)} is more than its "
                 f"{_fmt_n(frames)} frame{'' if frames == 1 else 's'}")


def _warn_compressed(scan, name):
    """Port only: warn when a scan is a compressed NIfTI file (x.nii.gz). mlrImageGetAllFilenames
    lists it (when there is no x.nii) and mrInit makes a scan of it as MATLAB's does, but its time
    series cannot be read later -- cbiReadNiftiHeader: 'No support for zipped NIFTI-1 format
    under Matlab' (io/nifti.py the same) -- and the session names the .gz file. Saved as given
    (``mrpytools init`` refuses such a folder before its dialogs: gui/initapp.py)."""
    if str(name).lower().endswith(".gz"):
        mlr.warn(f"(mrInit) Scan {scan} ({name}) is a compressed NIfTI file: its time series "
                 "cannot be read (in MATLAB neither). Decompress it in Raw/TSeries (gunzip) and "
                 "make the session again")


# ----------------------------------------------------------------------------------------------
# mrInit's group dialog ('Choose group parameters')
# ----------------------------------------------------------------------------------------------
def _number(value, old):
    """A number from the dialog (or a caller's answer) -- a float, an int, a 1-element array,
    numeric text -- as a float; ``old`` for None (nothing given); NaN for anything that is no
    number (mrParamsGet's NaN for a grouped numeric field that holds none, mrParamsGet.m)."""
    if value is None:
        return old
    try:
        a = np.ravel(np.asarray(value, dtype=float))
    except (TypeError, ValueError):
        return float("nan")
    return float(a[0]) if a.size else float("nan")


def _text(value, old):
    """A text from the dialog (None: nothing given, ``old`` kept). ``old`` itself -- the value
    the dialog was given and shows unedited, a description that is no text included (a number
    in an mrSession.mat) -- stays as it is, as mrParamsDefault keeps it; anything else given that
    is no text becomes its text."""
    if value is None or value is old:
        return old
    return value if isinstance(value, str) else str(value)


class MrInitGroupDialog:
    """mrInit's second dialog, 'Choose group parameters' (mrInit.m:136-179), Qt-free: the state
    MATLAB's mrParamsDialog keeps for its ``group=scanNum`` rows, and mrInit's two callbacks.

    MATLAB's dialog shows one scan at a time: 'scanNum' (a stepper, not editable) picks the scan,
    and the grouped rows -- 'name' and 'totalFrames' (not editable), 'description', 'nFrames',
    'junkFrames' and, with mgl stimfiles in Etc, the 'stimFile' popup -- show that scan's values;
    when scanNum changes, buttonHandler keeps what each row shows for the scan it showed and shows
    the new scan's (mrParamsDialog.m:609-686). This class holds the per-scan lists; its rows
    (:meth:`rows`) carry callbacks that a parameter dialog with field callbacks runs (core/ui.py
    FieldCallbacks: QtUI's dialog, gui/paramsdialog.py), and ``mlr.ui.params_set`` shows a scan's
    values in that dialog (mrParamsSet), as analysis/motioncompgui.py does for motion compensation
    -- so the generic dialog needs no per-scan table of its own. The stimFile popup, a list per
    scan, is switched by the dialog itself (core/paramsinfo.py ContingentPopup, which keeps each
    scan's choice); its callback stores the choice of the scan shown.

    mrInit's callbacks: 'junkFrames' runs mrInitJunkFrames (:meth:`junk_frames_changed`: nFrames
    of the scan shown becomes totalFrames - junkFrames), the push button 'Copy parameters' runs
    mrInitCopyParameters (:meth:`copy_parameters`). 'description' and 'nFrames' have callbacks
    that store the edit for the scan shown (in MATLAB the dialog's group code keeps them). In the
    callback round of a scan switch these three take nothing (:meth:`scan_num_changed`): MATLAB
    runs no field callback then, and the round's values hold the old scan's rows.

    Use: ``answer = mlr.ask(MrInitGroupDialog.TITLE, d.rows(), d.defaults())``, then
    ``d.finish(answer)`` (the scan shown at OK, as the user left it) and ``d.params()`` -- the
    group params in exactly the form mr_init returns them with default_params (mrParamsDefault /
    mrParamsGet: per-scan lists and 1 x N rows). Without a GUI the answer is :meth:`defaults` and
    :meth:`params` equals mrParamsDefault's struct.
    """

    TITLE = "Choose group parameters"                 # mrInit.m:178
    COPY_TITLE = "Copy parameters to scans:"          # mrInit.m:292 (buttondlg's header)

    def __init__(self, scan_names, total_frames, descriptions, n_frames, junk_frames,
                 stim_match=None, info=None):
        """The lists mr_init computes (one entry per scan; ``descriptions`` and ``scan_names``
        kept as given), ``stim_match`` the stimFile popup's list per scan (None: no stimfiles)
        and ``info`` the MATLAB-format paramsInfo, kept as the params' 'paramInfo'."""
        self.names = list(scan_names)
        self.n_scans = len(self.names)
        if self.n_scans == 0:
            raise ValueError("(mrInit) The group dialog needs at least one scan")
        nan = float("nan")
        self.total_frames = [_number(x, nan) for x in total_frames]
        self.descriptions = list(descriptions)
        self.n_frames = [_number(x, nan) for x in n_frames]
        self.junk_frames = [_number(x, nan) for x in junk_frames]
        self.stim_lists = (None if stim_match is None
                           else [[str(s) for s in as_cell_items(m)] for m in stim_match])
        #: each scan's stimFile choice (the first entry of its list until the user picks one)
        self.stim_files = (None if self.stim_lists is None
                           else [m[0] if m else "" for m in self.stim_lists])
        self.info = info
        self.scan = 1                     # the scan the rows show (scanNum)
        #: the values of the callback round in which scanNum changed (scan_num_changed): the
        #: other callbacks of that round take nothing from them (_edited)
        self._switch_values = None

    # -- the dialog's rows and values ----------------------------------------------------------
    def rows(self):
        """The dialog's paramsInfo: MATLAB's rows in MATLAB's order with its help texts
        (mrInit.m:138-172), the grouped rows holding scan 1's value (``group=scanNum`` kept), each
        with the callback of this class that keeps the per-scan values."""
        n = self.n_scans
        rows = [
            ["scanNum", 1.0, "incdec=[-1 1]", f"minmax=[1 {n}]", "The scanNumber", "editable=0",
             "callback", self.scan_num_changed],
            ["name", self.names[0], "group=scanNum", "type=string", "editable=0",
             "Names of scans"],
            ["totalFrames", self.total_frames[0], "group=scanNum", "type=numeric",
             "Number of frames in scan", "editable=0"],
            ["description", self.descriptions[0], "group=scanNum", "type=string",
             "Description of scans", "callback", self.description_changed],
            ["nFrames", self.n_frames[0], "group=scanNum", "type=numeric",
             "Number of frames to use in scan", "callback", self.n_frames_changed],
            ["junkFrames", self.junk_frames[0], "group=scanNum", "type=numeric",
             "Number of frames to junk at beginning of each scan", "callback",
             self.junk_frames_changed],
        ]
        if self.stim_lists is not None:
            rows.append(["stimFile", [list(m) for m in self.stim_lists], "group=scanNum",
                         "Stimfile to use for this scan", "callback", self.stim_file_changed])
        rows.append(["copy", "", "type=pushbutton", "callback", self.copy_parameters,
                     "buttonString=Copy parameters", "Copy parameters to selected scans",
                     "passParams=1"])
        return rows

    def defaults(self) -> dict:
        """The values the dialog starts with: scan 1's."""
        out = {"scanNum": 1.0}
        out.update(self.shown_values(1))
        if self.stim_files is not None:
            out["stimFile"] = self.stim_files[0]
        return out

    def shown_values(self, scan=None) -> dict:
        """What the grouped text and number rows show for ``scan`` (default: the scan shown):
        name, totalFrames, description, nFrames, junkFrames."""
        k = (self.scan if scan is None else int(scan)) - 1
        return {"name": self.names[k], "totalFrames": self.total_frames[k],
                "description": self.descriptions[k], "nFrames": self.n_frames[k],
                "junkFrames": self.junk_frames[k]}

    def _scan_of(self, values):
        """The scan the dialog's scanNum names (a float, an int or a 1-element array), kept in
        1..n; the scan shown last when the values hold none."""
        try:
            k = int(round(float(np.ravel(np.asarray(values["scanNum"], dtype=float))[0])))
        except (KeyError, TypeError, ValueError, IndexError, OverflowError):
            return self.scan
        return min(max(k, 1), self.n_scans)

    def _take(self, scan, values):
        """What the dialog's editable text and number rows show into ``scan``'s entries: its
        description, nFrames and junkFrames as the user left them (buttonHandler stores what each
        grouped field shows before it switches, mrParamsDialog.m:628-659)."""
        k = scan - 1
        if "description" in values:
            self.descriptions[k] = _text(values["description"], self.descriptions[k])
        if "nFrames" in values:
            self.n_frames[k] = _number(values["nFrames"], self.n_frames[k])
        if "junkFrames" in values:
            self.junk_frames[k] = _number(values["junkFrames"], self.junk_frames[k])

    # -- the callbacks -------------------------------------------------------------------------
    def scan_num_changed(self, values):
        """The scan stepper moved: the description, nFrames and junkFrames the rows show are kept
        for the scan they showed, then the new scan's name, totalFrames, description, nFrames and
        junkFrames are shown (mrParamsDialog.m:609-686, done by MATLAB's dialog for its grouped
        rows). The stimFile popup was switched by the dialog before this runs.

        A dialog calls every callback of a round with the same ``values`` (core/ui.py
        FieldCallbacks: those of the fields that changed): they are kept, so that the callbacks
        of description, nFrames and junkFrames take nothing in this round should their fields
        look changed too -- the values hold the old scan's rows, and MATLAB runs no field
        callback on a scan switch (buttonHandler runs only the callback of the control used,
        mrParamsDialog.m:706-716)."""
        self._switch_values = values
        new = self._scan_of(values)
        self._take(self.scan, values)
        self.scan = new
        mlr.ui.params_set(self.shown_values(new))

    def _edited(self, values) -> bool:
        """What the rows show, kept for the scan the values name; nothing in the round in which
        scanNum changed (:meth:`scan_num_changed`). True when kept."""
        if values is self._switch_values:
            return False
        scan = self._scan_of(values)
        self._take(scan, values)
        self.scan = scan
        return True

    def description_changed(self, values):
        """The description of the scan shown was edited: kept for that scan."""
        self._edited(values)

    def n_frames_changed(self, values):
        """nFrames of the scan shown was edited: kept for that scan."""
        self._edited(values)

    def junk_frames_changed(self, values):
        """mrInitJunkFrames (mrInit.m:310-314): the junkFrames typed for the scan shown, and its
        nFrames reset to totalFrames - junkFrames, shown with mrParamsSet (nothing in a round in
        which scanNum changed: :meth:`scan_num_changed`)."""
        if not self._edited(values):
            return
        k = self.scan - 1
        self.n_frames[k] = self.total_frames[k] - self.junk_frames[k]
        mlr.ui.params_set({"nFrames": self.n_frames[k]})

    def stim_file_changed(self, values):
        """The stimFile popup's choice, kept for the scan the values name. FieldCallbacks runs
        the callbacks of the fields that changed in the rows' order, so after a scan switch this
        runs after :meth:`scan_num_changed`, with the popup the dialog switched to the new scan's
        list -- its choice is the new scan's own, so it is kept in that round too (nothing else
        is taken from these values: they still hold the old scan's description, nFrames and
        junkFrames)."""
        if self.stim_files is None or values.get("stimFile") is None:
            return
        scan = self._scan_of(values)
        self.stim_files[scan - 1] = _text(values["stimFile"], self.stim_files[scan - 1])

    def copy_parameters(self, values):
        """The 'Copy parameters' button, mrInitCopyParameters (mrInit.m:289-305): the scans to
        copy to are chosen in a list of the scans' names (MATLAB's buttondlg: here
        ``mlr.ui.select_from_list``; Cancel -- or OK with none chosen -- changes nothing); each
        chosen scan gets the description and junkFrames of the scan shown, and its nFrames
        becomes its own totalFrames - junkFrames. The stimfile is not copied, and the scan shown
        is one of the chosen when ticked (its nFrames is reset too) -- both as MATLAB. Then the
        scan shown's values are shown again (mrParamsSet). MATLAB keeps the callback's output, the
        params struct, as the button's value after any press, Cancel included (the callback
        returns its input then, mrInit.m:295; buttonHandler stores it, mrParamsDialog.m:544-548),
        so MATLAB's group params hold that struct as 'copy' once the button was pressed; nothing
        reads it, and params()['copy'] stays '' (mrParamsDefault's)."""
        self._edited(values)
        chosen = mlr.ui.select_from_list(self.COPY_TITLE, [str(x) for x in self.names])
        if not chosen:
            return None
        k = self.scan - 1
        for i in chosen:
            j = int(i) - 1
            if 0 <= j < self.n_scans:
                self.descriptions[j] = self.descriptions[k]
                self.junk_frames[j] = self.junk_frames[k]
                self.n_frames[j] = self.total_frames[j] - self.junk_frames[j]
        shown = self.shown_values()
        mlr.ui.params_set({f: shown[f] for f in ("description", "nFrames", "junkFrames")})
        return None

    # -- the answer ----------------------------------------------------------------------------
    def _whole(self, name, value):
        """``value`` as one entry per scan when it is a grouped row's whole list -- the params'
        own form, as mrParamsGet and default_params give it --, else None (one value: the scan
        shown's). A text row's list or cell, a number row's list or array of more than one
        value; one of another length than the scans' is refused."""
        if name in ("description", "stimFile"):
            whole = isinstance(value, (list, tuple)) or (isinstance(value, np.ndarray)
                                                        and value.dtype == object)
        else:
            whole = isinstance(value, (list, tuple, np.ndarray)) and np.size(value) > 1
        if not whole:
            return None
        items = (list(np.ravel(value, order="F")) if isinstance(value, np.ndarray)
                 else list(value))
        if len(items) != self.n_scans:
            raise ValueError(f"(mrInit) {name}: {len(items)} values for {self.n_scans} scans")
        return items

    def finish(self, values):
        """The dialog's answer at OK: the scan shown and its rows as the user left them (the other
        scans' values are what the callbacks kept). An answer that gives a row one entry per scan
        (a caller answering mlr.ask itself with the params' own form) sets every scan's value of
        that row."""
        scan = self._scan_of(values)
        rest = dict(values)
        for name, store, read in (("description", self.descriptions, _text),
                                  ("nFrames", self.n_frames, _number),
                                  ("junkFrames", self.junk_frames, _number),
                                  ("stimFile", self.stim_files, _text)):
            items = self._whole(name, rest.get(name)) if store is not None else None
            if items is not None:
                for k, x in enumerate(items):
                    store[k] = read(x, store[k])
                del rest[name]
        self._take(scan, rest)
        if self.stim_files is not None and rest.get("stimFile") is not None:
            self.stim_files[scan - 1] = _text(rest["stimFile"], self.stim_files[scan - 1])
        self.scan = scan

    def params(self) -> dict:
        """The group params as mr_init returns them (mrParamsDefault's / mrParamsGet's struct):
        scanNum (the scan shown at OK), the names, totalFrames / nFrames / junkFrames as 1 x N
        rows, the descriptions, each scan's stimFile choice (with stimfiles), copy '' and the
        MATLAB-format paramInfo."""
        out = {"scanNum": float(self.scan), "name": list(self.names),
               "totalFrames": as_row(list(self.total_frames)),
               "description": list(self.descriptions),
               "nFrames": as_row(list(self.n_frames)),
               "junkFrames": as_row(list(self.junk_frames))}
        if self.stim_files is not None:
            out["stimFile"] = list(self.stim_files)
        out["copy"] = ""
        out["paramInfo"] = self.info
        return out


def _relative_names(hdr: MatStruct, rel_path: str):
    """MATLAB reads 'Raw/TSeries/<file>' relative to the session directory, so the stored
    niftiHdr.hdr_name/img_name are relative (same .hdr/.img vs .nii rule as
    mlrImageReadNiftiHeader)."""
    from .mlrutil import getext, setext
    if getext(rel_path) == "hdr":
        hdr.hdr_name, hdr.img_name = setext(rel_path, "hdr"), setext(rel_path, "img")
    else:
        hdr.hdr_name = hdr.img_name = setext(rel_path, "nii")


def _build_groups(loaded, validated, aux):
    """groups(1).name = 'Raw'; groups(1).scanParams(i) = ...; groups(1).auxParams(i).stimFileName
    = ...  -- applied to the loaded groups if mrSession.mat was loaded, else to a new struct."""
    if loaded is not None and "groups" in loaded and not is_empty(loaded["groups"]):
        glist = [g.copy(deep=False) for g in as_list(loaded["groups"])]
        fields = list(glist[0].fieldnames)
    else:
        glist = [MatStruct()]
        fields = []
    g1 = glist[0]
    g1.name = "Raw"
    old = as_list(g1.scanParams) if "scanParams" in g1 and not is_empty(g1.scanParams) else []
    new = list(old)
    for i, v in enumerate(validated):
        if i < len(new):
            new[i] = v
        else:
            new.append(v)
    if new:
        names = validated[0].fieldnames if validated else new[0].fieldnames
        g1.scanParams = MatStructArray(new, names, (1, len(new)))
    if aux is not None:
        old_aux = as_list(g1.auxParams) if "auxParams" in g1 and isinstance(
            g1.auxParams, (MatStruct, MatStructArray)) else []
        afields = list(old_aux[0].fieldnames) if old_aux else []
        if "stimFileName" not in afields:
            afields.append("stimFileName")
        elems = [a.copy(deep=False) for a in old_aux]
        for i, a in enumerate(aux):
            if i >= len(elems):
                elems.append(MatStruct())
            elems[i].stimFileName = a.stimFileName
        for e in elems:            # a struct array: every element has every field
            for f in afields:
                if f not in e:
                    e[f] = None
        g1.auxParams = MatStructArray([MatStruct({f: e[f] for f in afields}) for e in elems],
                                      afields, (1, len(elems)))
    if "auxParams" not in g1:
        g1.auxParams = None
    for f in g1.fieldnames:
        if f not in fields:
            fields.append(f)
    out = []
    for g in glist:
        out.append(MatStruct({f: g[f] if f in g else None for f in fields}))
    return MatStructArray(out, fields, (1, len(out)))


def _get_stim_files(stimfile_dir):
    """getStimFiles (subfunction of mrInit): mgl stimfiles ``yymmdd_stimNN.mat`` in Etc.

    Returns (names "file: [N vols] start (End: end) ", vols). MATLAB quirk kept: a file
    without ``myscreen`` is skipped only while no earlier file defined one (the variable
    survives from the previous load). Deviations: an unreadable file is skipped (MATLAB
    errors), and the unused stimfile-number parse that errors for names like
    'x261204_stim01.mat' is not done."""
    try:
        entries = sorted(os.listdir(stimfile_dir))
    except OSError:
        return [], []
    names, vols = [], []
    myscreen = None
    for name in entries:
        if not re.search(r"\d\d\d\d\d\d_\w\w\w\w\d\d.mat", name):
            continue
        try:
            d = matfile.loadmat(os.path.join(stimfile_dir, name))
        except Exception:
            d = {}
        if "myscreen" in d:
            myscreen = d["myscreen"]
        if is_empty(myscreen):
            mlr.disp(f"(mrInit) {name} does not look like an mgl stimfile (does not have a myscreen variable)")
            continue
        info = ""
        if isinstance(myscreen, MatStruct) and "volnum" in myscreen:
            vn = float(np.ravel(myscreen.volnum)[0])
            info += f"[{_fmt_i(vn)} vols] "
            vols.append(vn)
        else:
            vols.append(float("nan"))
        if isinstance(myscreen, MatStruct) and "starttime" in myscreen:
            info += f"{myscreen.starttime} "
        if isinstance(myscreen, MatStruct) and "endtime" in myscreen:
            info += f"(End: {myscreen.endtime}) "
        names.append(f"{name}: {info}")
    return names, vols


def _nan_inf(v: float):
    if np.isnan(v):
        return "NaN"
    if np.isinf(v):
        return "Inf" if v > 0 else "-Inf"
    return None


def _fmt_i(x: float) -> str:
    """sprintf('%i', x) for a double: integer form when integral, else %e (MATLAB)."""
    special = _nan_inf(float(x))
    if special:
        return special
    return str(int(x)) if float(x).is_integer() else f"{x:e}"


def _match_stim_files(names, vols, total_frames):
    """matchStimFiles (subfunction of mrInit): match stimfiles to scans in order."""
    match = []
    for i in range(len(names)):
        if len(vols) <= i or len(total_frames) <= i or vols[i] > float(total_frames[i]) / 10:
            match.append(put_on_top_of_list(names[i], list(names) + ["None"]))
            if len(match) == len(total_frames):
                break
    for _ in range(len(match), len(total_frames)):
        match.append(put_on_top_of_list("None", list(names) + ["None"]))
    return match


# ----------------------------------------------------------------------------------------------
# fixFramePeriods
# ----------------------------------------------------------------------------------------------
def fix_frame_periods(scan_params, weird, min_fp, max_fp, tseries_dir, home_dir=None, *,
                      warn_kept=None):
    """fixFramePeriods: offer to rescale frame periods outside [min_fp, max_fp] by 1000 and, if
    accepted, rewrite pixdim(5)/xyzt_units in the files' headers (default answer: No).
    ``tseries_dir`` as MATLAB passes it ('Raw/TSeries', relative to ``home_dir``).

    ``warn_kept`` (port only; mr_init passes '(mrInit)'): when the answer is No -- also the
    answer without a GUI, which a script never sees -- a warning with that prefix names the
    frame periods kept, '(mrInit) Abnormal frame period(s) kept as they are: run01.nii 1500 s,
    run02.nii 0.0015 s'; MATLAB says nothing. None: nothing said (importTSeries)."""
    question = ["Abnormal frame periods have been detected",
                "Do you want to change the following values ?"]
    new = list(weird)
    for i, w in enumerate(weird):
        if w:
            if w < min_fp:
                new[i] = w * 1000
            elif w > max_fp:
                new[i] = w / 1000
            question.append(f"Change {w:f} s into {new[i]:f} s in file {scan_params[i].fileName}")
    if _askuser(question, "No"):
        for i in range(len(weird)):
            if new[i]:
                rel = os.path.join(os.fspath(tseries_dir), scan_params[i].fileName)
                filename = os.path.join(os.fspath(home_dir), rel) if home_dir else rel
                hdr = mlrimage.read_nifti_header(filename)
                _relative_names(hdr, rel)
                xyzt = int(float(hdr.xyzt_units))
                space_unit = xyzt & 0x07
                # Deviation: MATLAB only knows 8/16/32 here and errors (undefined timeUnit) for
                # NIfTI's microseconds code 24
                time_unit = {8: "sec", 16: "msec", 24: "microsec", 32: "microsec"}.get(xyzt & 0x38, "unknown")
                mlr.disp(f"Changing frame period from {weird[i]:f} {time_unit} to {new[i]:f} sec in "
                         f"file {scan_params[i].fileName}")
                scan_params[i].framePeriod = new[i]
                pd = np.array(hdr.pixdim, dtype=float).reshape(-1, 1)
                pd[4, 0] = new[i]
                hdr.pixdim = pd
                hdr.xyzt_units = float(8 + space_unit)
                scan_params[i].niftiHdr = hdr
                nifti_io.write_header(hdr, filename)
    elif warn_kept:
        kept = [f"{scan_params[i].fileName} {w:g} s" for i, w in enumerate(weird) if w]
        mlr.warn(f"{warn_kept} Abnormal frame period(s) kept as they are: {', '.join(kept)}")
    return scan_params


# ----------------------------------------------------------------------------------------------
# mrReadme
# ----------------------------------------------------------------------------------------------
def _fmt_d(x) -> str:
    """sprintf('%d', x) for a MATLAB double (integral -> integer, else %e)."""
    if x is None or (isinstance(x, np.ndarray) and x.size == 0):
        return ""
    v = float(np.ravel(x)[0])
    special = _nan_inf(v)
    if special:
        return special
    return str(int(v)) if v.is_integer() else f"{v:e}"


def _fmt_g(x) -> str:
    if x is None or (isinstance(x, np.ndarray) and x.size == 0):
        return ""
    v = float(np.ravel(x)[0])
    return _nan_inf(v) or f"{v:g}"


def mr_readme(session: MatStruct, groups, home_dir=None):
    """mrReadme(session, groups): write ``<home_dir>/Readme.txt`` (session fields and a table of
    the scans in each group). Inside the folder of a session open read-only nothing is asked or
    written (ReadOnlySessionError: io/writeguard.py)."""
    from ..io.writeguard import check_write
    home = os.fspath(home_dir) if home_dir else os.getcwd()
    path = os.path.join(home, "Readme.txt")
    check_write(path)
    if os.path.exists(path):
        if not _askuser("(mrReadme) Readme.txt already exists. Do you want to create a new file "
                        "called Readme.txt?", "No"):
            try:
                with open(path, "a") as f:
                    f.write("** NB!\n")
                    f.write("** this readme file may be out of sync with the current mrSession.mat\n")
            except OSError as e:
                mlr.warn(str(e))
            return
    try:
        f = open(path, "w")
    except OSError as e:
        mlr.warn(str(e))
        return
    with f:
        f.write(f"Description: {_str(session.description)}\n")
        f.write(f"Subject: {_str(session.subject)}\n")
        f.write(f"Operator: {_str(session.operator)}\n")
        f.write(f"Magnet: {_str(session.magnet)}\n")
        f.write(f"Coil: {_str(session.coil)}\n")
        f.write(f"Protocol name: {_str(session.protocol)}\n")
        for g in as_list(groups):
            f.write(f"\n{g.name}\n")
            f.write("\n" + "\t".join(["scan", "description", "fileName", "voxelSize", "dataSize",
                                      "totalFrames", "junkFrames", "nFrames", "framePeriod"]) + "\t\n")
            sps = as_list(g.scanParams) if g.scanParams is not None else []
            for i, sp in enumerate(sps, start=1):
                vs = np.ravel(np.asarray(sp.voxelSize, dtype=float))
                ds = np.ravel(np.asarray(sp.dataSize, dtype=float))
                f.write(f"{i}\t{_str(sp.description)}\t{_str(sp.fileName)}\t")
                f.write(f"[{_fmt_g(vs[0])} {_fmt_g(vs[1])} {_fmt_g(vs[2])}]\t")
                f.write(f"[{_fmt_d(ds[0])} {_fmt_d(ds[1])} {_fmt_d(ds[2])}]\t")
                f.write(f"{_fmt_d(sp.totalFrames)}\t{_fmt_d(sp.junkFrames)}\t{_fmt_d(sp.nFrames)}\t")
                f.write(f"{_fmt_g(sp.framePeriod)}\t\n")
            f.write("\n\n")
        f.write(f"** Readme created: {datestr_now()} **\n\n")
    # 'Do you want to append any notes?' -> file dialog; without a GUI the answer is No
    if _askuser("Do you want to append any notes?", "No"):
        notes = mlr.ask("Select notes to append to Readme.txt",
                        {"dialog": "getfile", "startPath": home, "filterspec": "*.*"}, None)
        if not is_empty(notes):
            with open(notes, "rb") as fi, open(path, "ab") as fo:
                fo.write(fi.read())


# ----------------------------------------------------------------------------------------------
# makeEmptyMLRDir
# ----------------------------------------------------------------------------------------------
def make_empty_mlr_dir(dirname, default_group: str = "Raw", description: str = "",
                       subject: str = "", operator: str = "", default_params: bool = False):
    """makeEmptyMLRDir(dirname,'defaultGroup=Raw','description=',...,'defaultParams=0')

    Creates ``dirname`` with ``<defaultGroup>/TSeries``, Anatomy, Etc and an mrSession.mat
    holding one empty group. Returns the mrSession.mat path, or None if aborted."""
    dirname = os.path.abspath(os.path.expanduser(os.fspath(dirname)))
    if os.path.isfile(dirname):
        mlr.warn(f"(makeEmptyMLRDir) {dirname} exists. Aborting")
        return None
    if os.path.isdir(dirname):
        if not _askuser(f"(makeEmptyMLRDir) Directory {dirname} exists, continue?", "Yes"):
            return None
    else:
        os.makedirs(dirname)
    session_file = os.path.join(dirname, "mrSession.mat")
    if os.path.isfile(session_file):
        mlr.disp(f"(makeEmptyMLRDir) {dirname} already has an mrSession.mat. Aborting")
        return None
    for d in (default_group, os.path.join(default_group, "TSeries"), "Anatomy", "Etc"):
        os.makedirs(os.path.join(dirname, d), exist_ok=True)
    info, defaults = _session_params_info(description, subject, operator, get_pref("magnet"),
                                          get_pref("coil"), get_pref("pulseSequence"),
                                          pulse_sequence_type=True)
    if default_params:
        sp = defaults
    else:
        sp = mlr.ask("Initialize session for mrTools", info, defaults)
    if is_empty(sp):
        return None
    session = _make_session(dict(sp))
    _, group = isgroup(MatStruct(name=default_group, scanParams=None))
    groups = MatStructArray([group], group.fieldnames, (1, 1))
    matfile.savemat(session_file, {"session": session, "groups": groups})
    return session_file
