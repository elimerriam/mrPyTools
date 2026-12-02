"""Edit > Scan > Transforms (sform, scan2base) and Edit > Base Anatomy > Transforms (sform,
base2scan): mrLoadRetGUI.m's four editable dialogs -- sformScanMenuItem_Callback (:1171),
scan2BaseMenuItem_Callback (:1203), baseSformMenuItem_Callback (:1634) and
base2scanMenuItem_Callback (:1667). Qt-free: the dialogs through ``mlr.params_dialog``, the
question through ``mlr.ask``. (GLM_v2's Copy sform / Paste sform of the same submenu are
edit/objects.py's.)

Each shows the matrix -- the scan's sform (viewGet 'scanSform': the qform while its sform_code is
0), ``inv(base2scan)``, the base's sform (viewGet 'baseSform': its stored sform44 whatever the
code), base2scan -- as a 4 x 4 grid with MATLAB's help text, the sform code beside it (editable
in the two sform dialogs, ``incdec=[-1 1]``, ``minmax=[0 inf]``; read-only in the other two),
then asks MATLAB's 'Are you sure you want to change the sform ...' question (Yes / No / Cancel;
anything but Yes changes nothing). Yes: MATLAB's viewSets -- 'scanSform' + 'sformCode',
'scan2base' (the scan's sform, code 1), 'baseSform' + 'baseSformCode', 'base2scan' (the base's
sform, code 1) --, saveSession (core/mlr.py save_session: the session guard asks first if another
program changed mrSession.mat; the base dialogs save it too, as MATLAB, though a base lives in
the view: File > Base anatomy > Save writes it into its file -- except in a session open
read-only, the GUI's --read-only, where a base dialog changes the base in memory only and says
that nothing was saved, while the window refuses the scan dialogs, whose change is
mrSession.mat's), the roi/overlay/base caches cleared as MATLAB clears them -- the port's
display keeps no such caches (its memos are keyed on the arrays and transforms themselves), so
this changes nothing there --, and the redraw.

Called from a script with the values (``edit_scan_sform(v, sform, 1)``), a command asks nothing:
no dialog, no question. What differs from MATLAB (docs/differences.md, "File and Edit menu
items"):

* the voxel size follows the sform only when the sform is used -- its final sform code 1 or 3:
  MATLAB's viewSet 'scanSform' / 'baseSform' reset the voxel size (pixdim(2:4), a scan's
  voxelSize) from the matrix whatever the code, so OK on a base whose code is 0 -- whose sform,
  when never set, reads eye(4) -- gave it 1 mm voxels while it is still shown with its qform,
  and every ROI drawn on it then the wrong voxel size. ``matlab=True`` resets as MATLAB; the
  magnitudes |diag(R)| either way unless core.viewset_session.MATLAB_PIXDIM_SIGNS;
* OK keeps every number not edited exactly (MATLAB reads each field back from the '%.6f' text
  it shows: rounded to 6 decimals);
* without a scan or a base (or a transform to start from) the command says so and stops (MATLAB
  shows an empty dialog that changes nothing, or fails in viewSet 'scan2base' / 'base2scan');
  a singular base2scan is refused (MATLAB's inv gives Inf, which then goes into the sform).
"""

from __future__ import annotations

import numpy as np

from ..core.mlr import check_writable, mlr, save_session
from ..core.view import view_get, view_set
from ..core.viewset_session import set_base_sform, set_scan_sform
from ..io.matfile import is_empty

__all__ = ["edit_transform", "edit_scan_sform", "edit_scan2base", "edit_base_sform",
           "edit_base2scan", "scan_sform_params", "scan2base_params", "base_sform_params",
           "base2scan_params", "SCAN_QUESTION", "BASE_QUESTION", "TITLES",
           "READ_ONLY_NOT_SAVED"]

#: the question of the scan dialogs (mrLoadRetGUI.m:1187, :1213), MATLAB's text as it is
SCAN_QUESTION = ("Are you sure you want to change the sform (Normally you should fix problems "
                 "with the sform by rerunning mrAlign. Also, any changes made here are only made "
                 "to the mrSession variable they are not saved in the nifti header and will be "
                 "overwritten if you ever call mrUpdateNifitHdr)?")
#: the question of the base dialogs (mrLoadRetGUI.m:1651, :1680), MATLAB's text as it is
BASE_QUESTION = ("Are you sure you want to change the sform (Normally you should fix problems "
                 "with the sform by rerunning mrAlign.")
#: each dialog's title (mrParamsDialog's second argument)
TITLES = {"scan sform": "scanSform", "scan2base": "scan2base transformation",
          "base sform": "baseSform", "base2scan": "base2scan transformation"}

_SCAN_SFORM_HELP = (
    "The sform is usually set by mrAlign to specify the transformation from the scan coordinates "
    "to the volume anatomy coordinates. Only change this here if you know what you are doing! "
    "Also, any fix made here only changes the mrSession it does not change the original nifti "
    "header, so if you run mrUpdateNiftiHdr your change here will be overwritten.")
_BASE_SFORM_HELP = (
    "The sform is usually set by mrAlign to specify the transformation from the base coordinates "
    "to the volume anatomy coordinates. Only change this here if you really know what you are "
    "doing!")
_CODE_HELP = (
    "This gets set to 1 if mrAlign changes the sform. If it is 0 it means the sform has never "
    "been set. If you set this to 0 then mrLoadRet will ignore the sform as if it has never been "
    "set. If you want to change the above sform, make sure that this is 1")
_SCAN2BASE_HELP = (
    "This tells you the transformation from the scan coordinates to the base coordinates. If you "
    "have set the sfroms properly with mrAlign this should give an easily interpretable value. "
    "For instance if you have the same slices, but voxels are twice as big in the scan, then the "
    "diagonal elements should have 0.5 in them. This can be fixed here, but should only be done "
    "if you really know what you are doing. Otherwise this should be fixed by rerunning mrAlign. "
    "Also, any fix made here only changes the mrSession it does not change the original nifti "
    "header, so if you run mrUpdateNiftiHdr your change here will be overwritten.")
_BASE2SCAN_HELP = (
    "This tells you the transformation from the base coordinates to the scan coordinates. If you "
    "have set the sfroms properly with mrAlign this should give an easily interpretable value. "
    "For instance if you have the same slices, but voxels are twice as big in the scan, then the "
    "diagonal elements should have 0.5 in them. This can be fixed here, but should only be done "
    "if you really know what you are doing. Otherwise this should be fixed by rerunning mrAlign.")
_FIXED_CODE_HELP = (
    "This gets set to 1 if mrAlign changes the sform (3 for talairach). If it is 0 it means the "
    "sform has never been set. If you change the base2scan, it will automatically be set to 1.")


# ---------------------------------------------------------------------------------- helpers
def _code(x):
    """An sform code as a float, or None for [] / '' (a header without one)."""
    if x is None or isinstance(x, str) or is_empty(x):
        return None
    return float(np.ravel(np.asarray(x, dtype=float))[0])


def _matrix(m, name) -> np.ndarray:
    a = np.asarray(m, dtype=float) if m is not None and not isinstance(m, str) else None
    if a is None or a.shape != (4, 4) or not np.all(np.isfinite(a)):
        raise ValueError(f"({name}) The {name} must be a 4 x 4 matrix of numbers")
    return a.copy()


def _shown(m) -> np.ndarray:
    """A stored matrix as the dialog shows it (an empty one as cbiReadNiftiHeader makes it)."""
    return np.eye(4) if m is None or is_empty(m) else np.array(m, dtype=float)


def _sure(question) -> bool:
    """questdlg(question): Yes, No, Cancel; MATLAB preselects Yes."""
    return mlr.ask(question, ["Yes", "No", "Cancel"], "Yes") == "Yes"


def _used(code) -> bool:
    """Whether a header with this sform code is placed with its sform: viewGet scan2mag /
    base2mag use the sform for codes 1 and 3, the qform for 0 (and nothing for another)."""
    return code in (1.0, 3.0)


def _has_scan(v) -> bool:
    n = view_get(v, "nScans")
    return not is_empty(n) and float(np.ravel(n)[0]) > 0 and not is_empty(view_get(v, "curScan"))


def _has_base(v) -> bool:
    return not is_empty(view_get(v, "curBase"))


def _ask(title, info):
    """The modal dialog: its values, or None (Cancel)."""
    return mlr.params_dialog(title, info, None, modal=True)


def _finish(v, *, base=False) -> bool:
    """saveSession, the caches MATLAB clears (roiCache, overlayCache, baseCache: the port's
    display has none, core/caches.py keeps MATLAB's names working) and refreshMLRDisplay. The
    redraw happens also when the session guard's question was answered Cancel (the change is in
    memory; the guard's SessionChangedError then goes on to the caller). Returns whether
    mrSession.mat was saved: a base dialog's save (``base``) -- MATLAB's, incidental: a base lives
    in the view, not in mrSession.mat -- is skipped while the session is open read-only (core/mlr.py
    ``mlr.read_only``, the GUI's --read-only): the base's change stays in memory, as Paste sform's
    does, and nothing is written. (A scan dialog's save is refused there: the window refuses those
    items before their dialogs.)"""
    saved = False
    try:
        if not (base and mlr.read_only):
            save_session()
            saved = True
    finally:
        for cache in ("roiCache", "overlayCache", "baseCache"):
            view_set(v, cache, "init")
        mlr.refresh_display(view_get(v, "viewNum"))
    return saved


def _scan_label(v) -> str:
    return "scan %i of %s" % (int(np.ravel(view_get(v, "curScan"))[0]), view_get(v, "groupName"))


def _base_label(v) -> str:
    return str(view_get(v, "baseName"))


# ------------------------------------------------------------------------------- the dialogs
def scan_sform_params(v):
    """sformScanMenuItem_Callback's paramsInfo for the current scan."""
    return [["sform", _shown(view_get(v, "scanSform")), _SCAN_SFORM_HELP],
            ["sformCode", view_get(v, "sformCode"), "incdec=[-1 1]", "minmax=[0 inf]",
             _CODE_HELP]]


def edit_scan_sform(v, sform=None, sform_code=None, *, matlab: bool = False):
    """Edit > Scan > Transforms > sform (sformScanMenuItem_Callback): the current scan's sform
    and sform code, edited in the dialog 'scanSform', then -- after MATLAB's question --
    viewSet 'scanSform' and 'sformCode', saveSession and the redraw (module docstring). Given
    ``sform`` and/or ``sform_code`` (a script), those values without a dialog or a question (the
    other one as it is). The scan's voxel size follows the new sform only when its sform code is
    then 1 or 3 (``matlab=True``: always, as MATLAB). Returns the status-bar text, or None when
    nothing was changed."""
    if not _has_scan(v):
        mlr.warn("(mrLoadRetGUI) No scan in group %s: no sform to change"
                 % view_get(v, "groupName"))
        return None
    # the scan's sform lives in mrSession.mat: a session open read-only refuses before anything
    # changes in memory (the window refuses the menu item itself before this)
    check_writable(what="the scan's sform (mrSession.mat)")
    if sform is None and sform_code is None:
        params = _ask(TITLES["scan sform"], scan_sform_params(v))
        if params is None or not _sure(SCAN_QUESTION):
            return None
        sform, sform_code = params["sform"], params["sformCode"]
    else:
        sform = _shown(view_get(v, "scanSform")) if sform is None else sform
        sform_code = view_get(v, "sformCode") if sform_code is None else sform_code
    sform = _matrix(sform, "sform")
    code = _code(sform_code)
    final = code if code is not None else _code(view_get(v, "sformCode"))
    set_scan_sform(v, sform, reset_voxel_size=matlab or _used(final))
    if code is not None:
        view_set(v, "sformCode", code)
    _finish(v)
    return "Changed the sform of %s (sform code %s); mrSession.mat saved" % (
        _scan_label(v), "%g" % final if final is not None else "none")


def scan2base_params(v):
    """scan2BaseMenuItem_Callback's paramsInfo: ``inv(viewGet(v,'base2scan'))`` and the scan's
    sform code (read-only). Raises for a singular base2scan."""
    b2s = np.asarray(view_get(v, "base2scan"), dtype=float)
    try:
        s2b = np.linalg.inv(b2s)
    except np.linalg.LinAlgError:
        raise RuntimeError("(scan2base) The base2scan transform is singular (a base or scan "
                           "sform without a scale): there is no scan2base to edit; fix the "
                           "sforms first (Transforms > sform)") from None
    return [["scan2base", s2b, _SCAN2BASE_HELP],
            ["sformCode", view_get(v, "sformCode"), "editable=0", _FIXED_CODE_HELP]]


def _transform_ready(v, what, need) -> bool:
    """A scan and a base, and the transform ``need`` ('base2mag' / 'scan2mag') that viewSet
    'scan2base' / 'base2scan' builds on: else a message, False."""
    if not _has_scan(v) or not _has_base(v):
        mlr.warn(f"(mrLoadRetGUI) {what} needs a scan and a base anatomy")
        return False
    if is_empty(view_get(v, "base2scan")) or is_empty(view_get(v, need)):
        mlr.warn(f"(mrLoadRetGUI) {what}: the {'base' if need == 'base2mag' else 'scan'} has no "
                 "transform to magnet coordinates (its sform code is neither 0, 1 nor 3)")
        return False
    return True


def edit_scan2base(v, scan2base=None):
    """Edit > Scan > Transforms > scan2base (scan2BaseMenuItem_Callback): the transform from the
    current scan to the current base, edited in 'scan2base transformation', then -- after
    MATLAB's question -- viewSet 'scan2base' (the scan's sform becomes ``base2mag * scan2base *
    inv(shiftOriginXform)``, its code 1, its voxel size from that sform), saveSession and the
    redraw. Given ``scan2base`` (a script): no dialog, no question. Returns the status-bar text,
    or None."""
    if not _transform_ready(v, "scan2base", "base2mag"):
        return None
    check_writable(what="the scan's sform (mrSession.mat)")      # (as edit_scan_sform)
    if scan2base is None:
        params = _ask(TITLES["scan2base"], scan2base_params(v))
        if params is None or not _sure(SCAN_QUESTION):
            return None
        scan2base = params["scan2base"]
    view_set(v, "scan2base", _matrix(scan2base, "scan2base"))
    _finish(v)
    return ("Changed the sform of %s from its scan2base (sform code 1); mrSession.mat saved"
            % _scan_label(v))


def base_sform_params(v):
    """baseSformMenuItem_Callback's paramsInfo for the current base."""
    return [["sform", _shown(view_get(v, "baseSform")), _BASE_SFORM_HELP],
            ["sformCode", view_get(v, "baseSformCode"), "incdec=[-1 1]", "minmax=[0 inf]",
             _CODE_HELP]]


#: what a base dialog's status-bar text adds in a session open read-only (its incidental save of
#: mrSession.mat skipped: _finish)
READ_ONLY_NOT_SAVED = ("nothing saved: the session is open read-only (--read-only); File > Base "
                       "anatomy > Save As... can write the base outside the session's folder")


def _in_memory(v, saved=True) -> str:
    if not saved:
        return "in memory only -- " + READ_ONLY_NOT_SAVED
    return ("in memory: File > Base anatomy > Save writes %s into its file" % _base_label(v))


def edit_base_sform(v, sform=None, sform_code=None, *, matlab: bool = False):
    """Edit > Base Anatomy > Transforms > sform (baseSformMenuItem_Callback): the current base's
    sform and sform code, edited in 'baseSform', then -- after MATLAB's question -- viewSet
    'baseSform' and 'baseSformCode', saveSession and the redraw. Given ``sform`` and/or
    ``sform_code`` (a script): no dialog, no question. The base's voxel size follows the new
    sform only when its sform code is then 1 or 3 (``matlab=True``: always, as MATLAB). The base
    changes in memory (File > Base anatomy > Save writes it); in a session open read-only the
    save of mrSession.mat is skipped and the text says that nothing was saved (_finish). Returns
    the status-bar text, or None."""
    if not _has_base(v):
        mlr.warn("(mrLoadRetGUI) No base anatomy: no sform to change")
        return None
    if sform is None and sform_code is None:
        params = _ask(TITLES["base sform"], base_sform_params(v))
        if params is None or not _sure(BASE_QUESTION):
            return None
        sform, sform_code = params["sform"], params["sformCode"]
    else:
        sform = _shown(view_get(v, "baseSform")) if sform is None else sform
        sform_code = view_get(v, "baseSformCode") if sform_code is None else sform_code
    sform = _matrix(sform, "sform")
    code = _code(sform_code)
    final = code if code is not None else _code(view_get(v, "baseSformCode"))
    set_base_sform(v, sform, reset_voxel_size=matlab or _used(final))
    if code is not None:
        view_set(v, "baseSformCode", code)
    saved = _finish(v, base=True)
    return "Changed the sform of %s (sform code %s; %s)" % (
        _base_label(v), "%g" % final if final is not None else "none", _in_memory(v, saved))


def base2scan_params(v):
    """base2scanMenuItem_Callback's paramsInfo: viewGet 'base2scan' and the base's sform code
    (read-only)."""
    return [["base2scan", np.array(view_get(v, "base2scan"), dtype=float), _BASE2SCAN_HELP],
            ["baseSformCode", view_get(v, "baseSformCode"), "editable=0", _FIXED_CODE_HELP]]


def edit_base2scan(v, base2scan=None):
    """Edit > Base Anatomy > Transforms > base2scan (base2scanMenuItem_Callback): the transform
    from the current base to the current scan, edited in 'base2scan transformation', then --
    after MATLAB's question -- viewSet 'base2scan' (the base's sform becomes ``scan2mag *
    base2scan * inv(shiftOriginXform)``, its code 1, its voxel size from that sform),
    saveSession and the redraw. Given ``base2scan`` (a script): no dialog, no question. In a
    session open read-only the save of mrSession.mat is skipped (the base changes in memory;
    _finish). Returns the status-bar text, or None."""
    if not _transform_ready(v, "base2scan", "scan2mag"):
        return None
    if base2scan is None:
        params = _ask(TITLES["base2scan"], base2scan_params(v))
        if params is None or not _sure(BASE_QUESTION):
            return None
        base2scan = params["base2scan"]
    view_set(v, "base2scan", _matrix(base2scan, "base2scan"))
    saved = _finish(v, base=True)
    return "Changed the sform of %s from its base2scan (sform code 1; %s)" % (
        _base_label(v), _in_memory(v, saved))


_COMMANDS = {"scan sform": edit_scan_sform, "scan2base": edit_scan2base,
             "base sform": edit_base_sform, "base2scan": edit_base2scan}


def edit_transform(v, which):
    """The menu items: ``which`` 'scan sform' or 'scan2base' (Edit > Scan > Transforms), 'base
    sform' or 'base2scan' (Edit > Base Anatomy > Transforms), each with its dialog and question.
    Returns the status-bar text, or None when nothing was changed."""
    return _COMMANDS[which](v)
