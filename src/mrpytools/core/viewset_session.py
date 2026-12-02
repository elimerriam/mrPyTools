"""Session / group / scan / base-anatomy view_set parameters (ported from viewSet.m).

Covers every ``case`` of viewSet.m from the start of the ``switch`` through the base section
(up to, not including, ``'newanalysis'``): homedir, viewtype, curscan, curgroup,
loadedanalyses, groupscannum, renamegroup, groupname, newgroup, deletegroup, stimfilename,
eyepos, auxparam, spikeinfo, frameperiod, niftihdr, scanparams, scanvol2tal, scanvol2mag,
scanxform, base2scan, scan2base, scansform, sformcode, scanvoxelsize, newscan/updatescan,
deletescan and all base setters (newbase ... basename).

Conventions (notes/05_phase1_design.md):

* setters ``(v, param, val, args)`` mutate ``v.s`` / ``mlr`` in place and return ``None``
  (or ``False`` for MATLAB's ``tf = 0``);
* ``mrErrorDlg`` / ``error`` raise :class:`MatlabError`; ``mrWarnDlg`` -> ``mlr.warn``;
  ``disp`` -> ``mlr.disp``; ``mlrGuiSet`` -> ``mlr.gui_set`` (same param strings);
  ``questdlg`` / ``mrParamsDialog`` -> ``mlr.ask`` with the answer MATLAB's dialog preselects;
* GUI-only calls without an mlrGuiSet equivalent (``drawnow``, ``mrInterrogator``,
  ``mlrAdjustGUI``, ``mlrSetRotate3d``) are omitted (marked ``# GUI only``);
* MATLAB's automatic growth of struct arrays / numeric vectors on indexed assignment is
  reproduced (:func:`_sa_set_field`, shared with viewset_analysis, and :func:`_massign`).
  A stored array is never modified in place -- a changed value is a new array -- and in strict
  mode (core/memo.py) whatever the base setters store is made read-only.
"""

from __future__ import annotations

import os
import shutil

import numpy as np

from ..io import mlrimage
from ..io import nifti as nifti_io
from ..io.matfile import MatStruct, MatStructArray, as_list, is_empty
from ..mlab import cell_row, mlength, mround
from . import memo, xforms
from .mlr import check_writable, mlr, save_session
from .mlrutil import fix_bad_chars
from .prefs import get_pref
from .registry import setter, arg, set_get_scan_and_group, set_get_base_num, _scalar
from .validate import isbase, isscan
from .view import view_get, view_set, from_cell
from .viewget_analysis import MatlabError
# MATLAB sa(k).field = x with value semantics: one implementation for both viewSet modules
from .viewset_analysis import _sa_set_field


# ----------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------
def _num(x):
    """MATLAB numeric scalar -> int/float (bools -> int); None for []; vectors as is."""
    if is_empty(x):
        return None
    return _scalar(x)


def _if(x) -> bool:
    """MATLAB ``if x``: false for empty, else true iff all elements are nonzero."""
    if is_empty(x):
        return False
    try:
        return bool(np.all(np.asarray(x) != 0))
    except Exception:
        return bool(x)


def _valid_index(i, n) -> bool:
    """MATLAB ``(i > 0) & (i <= n)`` used as an ``if`` condition ([] -> false)."""
    i = _num(i)
    if i is None or isinstance(i, str):
        return False
    a = np.asarray(i, dtype=float)
    return bool(a.size and np.all((a > 0) & (a <= n)))


def _scan_ok(v, s, g) -> bool:
    """``nscans = viewGet(view,'nscans',g); if (nscans >= s) & (s > 0)``."""
    nscans = view_get(v, "nscans", g)
    s = _num(s)
    if nscans is None or s is None:
        return False
    return bool(nscans >= s and s > 0)


def _empty_like_struct(fields) -> MatStruct:
    return MatStruct({f: None for f in fields})


def _sa_grow(arr, n: int, fields=()):
    """Struct array (or [] / struct) grown to at least ``n`` elements, MATLAB style: new
    elements have every field ``[]``. Returns a MatStructArray (row unless a column)."""
    if arr is None or (isinstance(arr, np.ndarray) and arr.size == 0):
        arr = MatStructArray([], list(fields), (0, 0))
    elif isinstance(arr, MatStruct):
        arr = MatStructArray([arr], arr.fieldnames, (1, 1))
    while len(arr) < n:
        arr.append(_empty_like_struct(arr.fieldnames))
    return arr


def _sa_assign(arr, idx1: int, elem: MatStruct):
    """MATLAB ``arr(idx1) = elem`` for struct arrays (dissimilar structures are an error).
    Returns a new struct array and leaves ``arr`` alone (value semantics, as _sa_set_field)."""
    idx1 = int(idx1)
    if arr is None or len(arr) == 0:
        arr = MatStructArray([], elem.fieldnames, (0, 0))
    else:
        arr = _sa_grow(arr, 0).copy(deep=False)
        if set(arr.fieldnames) != set(elem.fieldnames):
            raise MatlabError("Subscripted assignment between dissimilar structures.")
    while len(arr) < idx1 - 1:
        arr.append(_empty_like_struct(arr.fieldnames or elem.fieldnames))
    # MATLAB stores the element with the array's field order
    e = MatStruct({f: elem[f] for f in (arr.fieldnames or elem.fieldnames)})
    if idx1 == len(arr) + 1:
        arr.append(e)
    else:
        arr[idx1 - 1] = e
    return arr


def _sa_select(arr, keep):
    """MATLAB ``arr(logicalMask)`` for a vector struct array (keeps the orientation)."""
    elems = [e for e, k in zip(as_list(arr), keep) if k]
    column = arr is not None and len(arr.shape) == 2 and arr.shape[1] == 1 and arr.shape[0] > 1
    fields = arr.fieldnames if arr is not None else []
    shape = (len(elems), 1) if column else (1, len(elems))
    return MatStructArray(elems, fields, shape)


def _massign(x, idx, val):
    """MATLAB ``x(idx) = val`` (linear, 1-based) on a numeric array, growing vectors like
    MATLAB (``[]`` grows as a row, padding with zeros). Returns a new array."""
    idx = [int(i) for i in np.atleast_1d(idx)]
    vals = np.asarray(val)
    if is_empty(x):
        a = np.zeros((1, 0))
    else:
        a = np.array(x, copy=True)
        if a.ndim == 0:
            a = a.reshape(1, 1)
        elif a.ndim == 1:
            a = a.reshape(1, -1)
    if vals.size not in (1, len(idx)):
        raise MatlabError("Unable to perform assignment because the left and right sides have "
                          "a different number of elements.")
    dtype = np.result_type(a.dtype, vals.dtype, np.float64)   # MATLAB doubles
    n = max(idx)
    if n > a.size:
        if a.size == 0 or (a.ndim == 2 and a.shape[0] == 1):
            b = np.zeros((1, n), dtype=dtype)
            b[0, :a.size] = a.ravel()
        elif a.ndim == 2 and a.shape[1] == 1:
            b = np.zeros((n, 1), dtype=dtype)
            b[:a.size, 0] = a.ravel()
        else:
            raise MatlabError("Attempt to grow array along ambiguous dimension.")
        a = b
    else:
        a = a.astype(dtype, copy=False)
    flat = a.ravel(order="F").copy()
    flat[[i - 1 for i in idx]] = vals.ravel(order="F") if vals.size > 1 else vals.ravel()[0]
    return flat.reshape(a.shape, order="F")


def _group(g) -> MatStruct:
    return mlr.groups[int(g) - 1]


def _aux_set(g, s, field, value):
    """MLR.groups(g).auxParams(s).(field) = value"""
    grp = _group(g)
    grp.auxParams = _sa_set_field(grp.get("auxParams"), s, field, value)


def _sp_elem(g, s) -> MatStruct:
    """MLR.groups(g).scanParams(s) (by reference, for nested field assignment)."""
    return _group(g).scanParams[int(s) - 1]


def _base_set(v, b, field, value):
    """view.baseVolumes(b).(field) = value"""
    v.s.baseVolumes = _sa_set_field(v.s.baseVolumes, _num(b), field, value)


def _base_elem(v, b) -> MatStruct:
    """view.baseVolumes(b) by reference (grown if b is past the end, as MATLAB would)."""
    v.s.baseVolumes = _sa_grow(v.s.baseVolumes, int(_num(b)))
    return v.s.baseVolumes[int(_num(b)) - 1]


def _base_names(v) -> list:
    return [b.name for b in as_list(v.s.baseVolumes)]


def _is_live_view(x) -> bool:
    """isview(MLR.views{v}) for a slot of mlr.views."""
    return x is not None


def _call_callbacks(v, name):
    """``if ~isempty(viewGet(view,'figNum')), callbacks = viewGet(view,'callback',name); feval``"""
    if not is_empty(view_get(v, "figNum")):
        for cb in view_get(v, "callback", name):
            cb(v)  # MATLAB: view = feval(cb, view); Python views are shared objects


def _reconcile(v):
    """reconcileAnalyses(view) (provided by viewset_analysis)."""
    from . import viewset_analysis
    f = getattr(viewset_analysis, "reconcile_analyses", None)
    if f is not None:
        f(v)


#: viewSet 'baseSform' and 'scanSform' reset the header's pixdim(2:4) -- and a scan's voxelSize
#: -- to the diagonal of R in ``[q r] = qr(sform)`` (viewSet.m:522-526, 1269-1272). LAPACK's
#: Householder QR (MATLAB's and numpy's) gives each entry a sign by a fixed rule, which has
#: nothing to do with voxel sizes: R(k,k) is minus the sign of the diagonal entry of the column
#: it reduces, unless that column is already zero below the diagonal (then the entry keeps its
#: own sign). So a radiological sform (x flipped, -0.9 alone in its column) gives [-0.9 0.9 0.9],
#: the example session's anat01_mr_0050 [-0.7 0.7 0.7], the 7T session's EPI [1.8 -1.8 1.8], a
#: FreeSurfer LIA volume [-1 -1 1]. viewGet baseVoxelSize / scanVoxelSize then return the
#: negative sizes -- to every ROI drawn afterwards (its voxelSize, saved in its ROI file), to
#: mrLastView.mat's copy of the base header, to mrSession.mat (a scan's voxelSize and pixdim) --
#: and xformROIcoords mis-samples whenever an ROI's and its target's sizes differ in sign
#: (xformROIcoords.m:55 makes the supersampling rate negative, :138 the number of voxels kept):
#: an ROI drawn on the base before the paste, (0.9 0.9 0.9), shows no voxel on it afterwards
#: ([-0.9 0.9 0.9]); one drawn after it has no voxel in a 3 mm scan; two negative sizes (LIA's)
#: sample each voxel once instead of 5 x 5 x 5 times, so other voxels are chosen. (The 3-D
#: view's daspect(1./baseVoxelSize), refreshMLRDisplay.m:145, gets the negative size too.) The
#: NIfTI files written are not affected: cbiWriteNifti's cbiCreateNiftiHeader -> cbiSetNiftiQform
#: (io/nifti.py create_header too) recomputes pixdim from the qform of any header that has one.
#: FIX: the magnitudes |diag(R)| -- the voxel sizes of an sform made of a rotation and scaling;
#: True reproduces MATLAB's signs (docs/differences.md, "File and Edit menu items"). Edit > Base
#: Anatomy > Transforms > Paste sform and the four Transforms dialogs set sforms this way.
MATLAB_PIXDIM_SIGNS = False


def _qr_pixdim(val) -> np.ndarray:
    """``[q r] = qr(val); pixdim = diag(r(1:3,1:3))`` (3x1 column) -- its magnitudes unless
    :data:`MATLAB_PIXDIM_SIGNS`."""
    _, r = np.linalg.qr(np.asarray(val, dtype=float))
    d = np.diag(r[:3, :3]).reshape(3, 1).copy()
    return d if MATLAB_PIXDIM_SIGNS else np.abs(d)


def implied_voxel_size(sform) -> np.ndarray:
    """The voxel size viewSet 'baseSform' / 'scanSform' would store for ``sform`` (1 x 3: QR's
    diagonal, see :data:`MATLAB_PIXDIM_SIGNS`)."""
    return _qr_pixdim(sform).T.copy()


def set_base_sform(v, sform, *args, reset_voxel_size: bool = True):
    """viewSet(v, 'baseSform', sform, [baseNum]) (viewSet.m:1244-1273): the base header's sform44
    and srow_x/y/z, its sform_code kept, and pixdim(2:4) reset from the sform (QR, with the message
    MATLAB prints) -- unless ``reset_voxel_size`` is False: then pixdim is kept, for an sform that
    is not the base's transform (sform_code 0: viewGet baseXform is its qform), where MATLAB's
    reset gives the base -- and every ROI drawn on it -- the voxel size of a matrix that is not
    used (edit/objects.py paste_base_sform, edit/transforms.py)."""
    _base_sform(v, sform, args, reset_voxel_size)


def set_scan_sform(v, sform, *args, reset_voxel_size: bool = True):
    """viewSet(v, 'scanSform', sform, [scanNum], [groupNum]) (viewSet.m:504-527): the scan header's
    sform44 and its pixdim(2:4) and voxelSize reset from the sform (QR, with MATLAB's message) --
    unless ``reset_voxel_size`` is False (pixdim and voxelSize kept: an sform that is not the
    scan's transform, as :func:`set_base_sform`)."""
    _scan_sform(v, sform, args, reset_voxel_size)


# mlrImageReadNiftiHeader (header of a tseries file, as stored in scanParams.niftiHdr) lives in
# io/mlrimage.py; the old name is kept for callers/tests.
mlr_image_read_nifti_header = mlrimage.read_nifti_header


# ----------------------------------------------------------------------------------------------
# Session / view
# ----------------------------------------------------------------------------------------------
@setter("homedir", "homedirectory", "sessiondirectory")
def _set_homedir(v, param, val, args):
    """view = viewSet(view,'homedir',string);"""
    mlr.home_dir = val


@setter("viewtype", "type")
def _set_viewtype(v, param, val, args):
    """view = viewSet(view,'viewtype',string);"""
    v.s.viewType = val


# ----------------------------------------------------------------------------------------------
# Group
# ----------------------------------------------------------------------------------------------
@setter("currentscan", "curscan")
def _set_curscan(v, param, val, args):
    """view = viewSet(view,'currentScan',n);"""
    n_scans = view_get(v, "nScans")
    val = _num(val)
    # MATLAB: ((val >= 0) && (val <= nScans)) -- note 0 is accepted
    if val is not None and val >= 0 and val <= n_scans:
        if view_get(v, "curScan") != val:
            v.s.curScan = float(val)
            mlr.gui_set(v, "scan", val)
    else:
        mlr.disp(f"(viewSet) Scan {val} out of range [1:{n_scans}]")


@setter("currentgroup", "curgroup")
def _set_curgroup(v, param, val, args):
    """view = viewSet(view,'currentGroup',n); / viewSet(view,'currentGroup','groupName')"""
    if isinstance(val, str):
        group_num = view_get(v, "groupNum", val)
        if is_empty(group_num):
            mlr.warn(f"(viewSet:curGroup) No group {val} found")
        val = group_num
    val = _num(val)
    n_groups = view_get(v, "nGroups")
    # MATLAB quirk: 0 passes this test
    if val is None or val < 0 or val > n_groups:
        raise MatlabError(f"(viewSet) groupNum {val} out of range: [1 {n_groups}]")
    if _num(v.s.curGroup) != val:
        cur_group = _num(v.s.curGroup)
        # save loaded analysis if there are any - ordering by which one is current
        view_set(v, "loadedAnalyses", v.s.analyses, cur_group)
        # save the current displayed analysis
        v.s.groupSettings = _sa_set_field(v.s.get("groupSettings"), view_get(v, "curgroup"),
                                          "curAnalysis", _cur_analysis_value(v))
        # save the current scan number
        view_set(v, "groupScanNum", view_get(v, "curScan"), cur_group)
        # set the current group
        v.s.curGroup = float(val)
        v.s.analyses = []
        v.s.curAnalysis = None
        # Update the gui
        mlr.gui_set(v, "group", val)
        n_scans = view_get(v, "nScans", val)
        mlr.gui_set(v, "nScans", n_scans)
        # current scan for this group, no more than the number of scans in the group
        scan_num = min(view_get(v, "groupScanNum", _num(v.s.curGroup)), n_scans)
        # but not 0 if there is at least one scan in the group
        if not scan_num and n_scans:
            scan_num = 1
        # (drawnow for MATLAB >= 2014a: GUI only)
        mlr.gui_set(v, "scan", scan_num)
        v.s.curScan = float(scan_num)
        mlr.gui_set(v, "analysis", 1)
        mlr.gui_set(v, "analysisPopup", ["none"])
        mlr.gui_set(v, "overlay", 1)
        mlr.gui_set(v, "overlayPopup", ["none"])
        mlr.gui_set(v, "clippingoverlays", 1)
        # update the interrogator: mrInterrogator('updateInterrogator',...) -- GUI only
        # load up saved analysis if they exist
        loaded = view_get(v, "loadedAnalyses", val)
        for a in list(from_cell(loaded) if not isinstance(loaded, list) else loaded):
            view_set(v, "newAnalysis", a)
        # set the analysis number back to the last setting if we have one
        gs = v.s.get("groupSettings")
        if (gs is not None and not isinstance(gs, np.ndarray) and mlength(gs) >= val
                and "curAnalysis" in gs.fieldnames
                and not is_empty(as_list(gs)[val - 1].curAnalysis)):
            view_set(v, "curAnalysis", as_list(gs)[val - 1].curAnalysis)
        else:
            view_set(v, "curAnalysis", 1)
        # delete the analyses from the loaded cache
        view_set(v, "loadedAnalyses", [], _num(v.s.curGroup))


def _cur_analysis_value(v):
    """viewGet(view,'curAnalysis') as MATLAB stores it (double, or [])."""
    a = view_get(v, "curAnalysis")
    return None if a is None else (float(a) if np.isscalar(a) else a)


@setter("loadedanalyses")
def _set_loadedanalyses(v, param, val, args):
    """view = viewSet(view,'loadedAnalyses',analyses,groupNum);"""
    group_num = _num(args[0])  # MATLAB: varargin{1} (errors without it)
    if group_num is not None and 1 <= group_num <= view_get(v, "numGroups"):
        la = v.s.get("loadedAnalyses")
        la = list(from_cell(la)) if not isinstance(la, list) else la
        while len(la) < group_num:
            la.append(None)      # MATLAB pads a cell with []
        if isinstance(val, list):
            val = list(val)      # value semantics (view.analyses is rebound afterwards)
        elif isinstance(val, np.ndarray) and val.dtype == object:
            val = from_cell(val)
        la[group_num - 1] = memo.freeze(val)
        v.s.loadedAnalyses = la


@setter("groupscannum")
def _set_groupscannum(v, param, val, args):
    """view = viewSet(view,'groupScanNum',scanNum,groupNum);"""
    group_num = _num(args[0])
    if group_num is not None and 1 <= group_num <= view_get(v, "numGroups"):
        if not is_empty(val):
            v.s.groupScanNum = _massign(v.s.get("groupScanNum"), group_num, float(_num(val)))


@setter("renamegroup")
def _set_renamegroup(v, param, val, args):
    """view = viewSet(view,'renameGroup',string,[groupNum]);  (moves the group directory)"""
    if len(args) == 0:
        group_num = view_get(v, "currentGroup")
    else:
        group_num = args[0]
    # make sure groupNum is a number not a name
    group_num = view_get(v, "groupNum", group_num)
    if is_empty(group_num):
        mlr.warn(f"(viewSet:renameGroup) Could not find group {arg(args, 1)}")
        return None
    old_group_dirname = view_get(v, "datadir", group_num)
    new_group_dirname = os.path.join(view_get(v, "homeDir"), val)
    # (a session open read-only: refused before its folders are touched -- io/writeguard.py)
    check_writable(what=f"Rename group to {val}")
    # MATLAB's viewGet 'datadir' creates the old directory if missing, so the move then
    # always has a source; reproduce that here (we are writing anyway).
    if not os.path.isdir(old_group_dirname):
        os.makedirs(old_group_dirname, exist_ok=True)
    # and move directory (MATLAB movefile: moves *into* an existing destination directory)
    try:
        shutil.move(old_group_dirname, new_group_dirname)
        success = True
    except OSError:
        success = False
    # only change the group name if successful
    if success:
        mlr.groups[int(group_num) - 1].name = val
        string_list = [g.name for g in as_list(mlr.groups)]
        for w in mlr.views:
            if _is_live_view(w):
                mlr.gui_set(w, "groupPopup", string_list)


@setter("groupname")
def _set_groupname(v, param, val, args):
    """view = viewSet(view,'groupName',string);  (= set the current group by name)"""
    n = view_get(v, "groupnum", val)
    view_set(v, "currentGroup", n)


def _isgroup2(group: MatStruct) -> MatStruct:
    """[tf group] = isgroup(group): auxParams default [], orderfields."""
    g = group.copy(deep=False)
    if "auxParams" not in g:
        g.auxParams = None
    return g.orderfields()


@setter("newgroup")
def _set_newgroup(v, param, val, args):
    """view = viewSet(view,'newGroup',groupName);  (mkdir <group>/TSeries, saves)"""
    newgroup = MatStruct(name=val)
    if val in (view_get(v, "groupNames") or []):
        mlr.warn(f"(viewSet:newGroup) Group {val} already exists")
        return None
    # (a session open read-only: refused before the group is added or its folder made)
    check_writable(what=f"New group {val}")
    newgroup.scanParams = None
    newgroup.auxParams = None
    newgroup = _isgroup2(newgroup)
    # make sure all MLR.groups are valid groups
    if mlr.groups is not None and len(mlr.groups):
        mlr.groups = MatStructArray([_isgroup2(g) for g in as_list(mlr.groups)], None,
                                    (1, len(mlr.groups)))
    # Add it to MLR.groups
    if mlr.groups is None or len(mlr.groups) == 0:
        mlr.groups = MatStructArray([newgroup], newgroup.fieldnames, (1, 1))
    else:
        mlr.groups.append(newgroup)
    # Update the GUIs of all views
    string_list = [g.name for g in as_list(mlr.groups)]
    for w in mlr.views:
        if _is_live_view(w):
            mlr.gui_set(w, "groupPopup", string_list)
    # make directories
    os.makedirs(os.path.join(mlr.home_dir, val, "TSeries"), exist_ok=True)
    save_session()


@setter("deletegroup")
def _set_deletegroup(v, param, val, args):
    """view = viewSet(view,'deleteGroup',groupNum);  (refuses 'Raw', asks, saves)"""
    groupnum = _num(view_get(v, "groupNum", val))
    group_name = view_get(v, "groupName", groupnum)
    # (a session open read-only: refused before the question and before any view or MLR.groups
    # changes -- the save at the end would be refused -- io/writeguard.py)
    check_writable(what=f"Delete group {group_name}")
    # MATLAB quirk: counts the scans of the *current* group, not of the group being deleted
    n_scans = view_get(v, "nScans")
    if n_scans > 0:
        queststr = f"There are {n_scans} scans in group {group_name}. Are you sure you want to delete?"
    else:
        queststr = f"Are you sure you want to delete empty group: {group_name}?"
    # questdlg(q,title) has buttons Yes/No/Cancel with Yes preselected
    if mlr.ask(queststr, ["Yes", "No", "Cancel"], "Yes") != "Yes":
        return None
    if group_name == "Raw":
        mlr.warn("Cannot delete Raw group")
        return None
    remove_group(v, groupnum)


def remove_group(v, groupnum, *, save=True, matlab_fill=True):
    """What viewSet 'deleteGroup' does once its question is answered Yes (viewSet.m's
    deletegroup): every live view leaves the group (the one after it becomes current, the one
    before for the last group; views on later groups keep theirs, renumbered), its loaded
    analyses are dropped, the group is taken out of MLR.groups and -- ``save`` --
    mrSession.mat saved. Its folder is not touched. ``matlab_fill``: MATLAB's way of giving a
    view whose loadedAnalyses is shorter than the number of groups an entry per group -- a
    switch to the last group and back, which reinstalls every analysis of the view's group;
    False (Concatenate's rollback, analysis/concat.py, taking out the empty group it made, the
    last one, which every view would otherwise visit): the short list is padded instead. With
    ``save``, a session open read-only refuses first (ReadOnlySessionError: nothing changes)."""
    if save:
        check_writable(what=f"Delete group {view_get(v, 'groupName', groupnum)}")
    numgroups = view_get(v, "numberofgroups")
    groups_to_keep = [groupnum != i for i in range(1, numgroups + 1)]
    group_names = view_get(v, "groupNames")
    for this_view in list(mlr.views):
        if not _is_live_view(this_view):
            continue
        curgroup = view_get(this_view, "currentGroup")
        la = this_view.s.get("loadedAnalyses")
        la = list(from_cell(la)) if not isinstance(la, list) else la
        # views not updated since groups were added: switch to the last group and back so
        # that loadedAnalyses gets one entry per group
        if len(la) < numgroups and matlab_fill:
            view_set(this_view, "currentGroup", numgroups)
            view_set(this_view, "currentGroup", curgroup)
        # if the group to delete is the current one, install another one
        if curgroup == groupnum:
            curgroup = curgroup - 1 if curgroup == numgroups else curgroup + 1
            view_set(this_view, "currentGroup", curgroup)
        # if the current group was higher than the deleted group, correct in the view
        if _num(this_view.s.curGroup) >= groupnum:
            this_view.s.curGroup = float(_num(this_view.s.curGroup) - 1)
        mlr.gui_set(this_view, "group", _num(this_view.s.curGroup))
        mlr.gui_set(this_view, "groupPopup", [n for n, k in zip(group_names, groups_to_keep) if k])
        # remove loaded analyses of the deleted group.
        # Deviation: MATLAB errors here if loadedAnalyses is still shorter than numgroups
        # (current group == last group, so the switch above was a no-op); missing entries
        # are treated as empty instead (design note convention).
        la = this_view.s.get("loadedAnalyses")
        la = list(from_cell(la)) if not isinstance(la, list) else list(la)
        la = la + [None] * (numgroups - len(la))
        this_view.s.loadedAnalyses = [x for x, k in zip(la, groups_to_keep) if k]
        # (groupScanNum is left alone, as in MATLAB)
    # then remove the group to delete
    mlr.groups = _sa_select(mlr.groups, groups_to_keep)
    if save:
        save_session()


# ----------------------------------------------------------------------------------------------
# Scan
# ----------------------------------------------------------------------------------------------
@setter("stimfilename")
def _set_stimfilename(v, param, val, args):
    """view = viewSet(view,'stimFilename',stimFilename,scanNum,groupNum);  (saves; a session
    open read-only refuses before anything changes)"""
    check_writable(what="Stimfile name (viewSet stimFilename)")
    s, g = set_get_scan_and_group(v, args)
    if _scan_ok(v, s, g):
        _aux_set(g, s, "stimFileName", None if is_empty(val) else val)
    save_session()


@setter("eyepos")
def _set_eyepos(v, param, val, args):
    """view = viewSet(view,'eyepos',eyeposFilename,eyeposNum,scanNum,groupNum);"""
    s, g = set_get_scan_and_group(v, args[1:])
    if _scan_ok(v, s, g):
        if is_empty(val):
            _aux_set(g, s, "eyeposFileName", None)
            _aux_set(g, s, "eyeposNum", None)
        else:
            _aux_set(g, s, "eyeposFileName", val)
            _aux_set(g, s, "eyeposNum", args[0])


@setter("auxparam")
def _set_auxparam(v, param, val, args):
    """v = viewSet(v,'auxParam','paramName',paramValue,scanNum,groupNum)  (not saved)"""
    if len(args) < 1:
        mlr.disp("(viewSet) Must pass in a paramName and value for setting an auxParam")
        return None
    s, g = set_get_scan_and_group(v, args[1:])
    if _scan_ok(v, s, g):
        _aux_set(g, s, fix_bad_chars(val), args[0])


@setter("spikeinfo")
def _set_spikeinfo(v, param, val, args):
    """view = viewSet(view,'spikeinfo',spikeinfo,scanNum,groupNum);"""
    s, g = set_get_scan_and_group(v, args)
    if _scan_ok(v, s, g):
        _aux_set(g, s, "spikeinfo", val)


@setter("frameperiod")
def _set_frameperiod(v, param, val, args):
    """view = viewSet(view,'framePeriod',framePeriod,scanNum,groupNum);"""
    s, g = set_get_scan_and_group(v, args)
    if _scan_ok(v, s, g):
        _sp_elem(g, s).framePeriod = val


@setter("niftihdr")
def _set_niftihdr(v, param, val, args):
    """view = viewSet(view,'niftiHdr',hdr,scanNum,groupNum);"""
    s, g = set_get_scan_and_group(v, args)
    if _scan_ok(v, s, g):
        _sp_elem(g, s).niftiHdr = val


_SCAN_FIELDS_1 = ["description", "fileName", "fileType", "niftiHdr", "voxelSize", "totalFrames",
                  "junkFrames", "nFrames", "dataSize", "framePeriod", "originalFileName",
                  "originalGroupName", "totalJunkedFrames", "vol2tal", "vol2mag"]


def _isscan1(sp) -> bool:
    """tf = isscan(scanParams) (one output: all 15 fields required, no others allowed)."""
    if not isinstance(sp, MatStruct):
        return False
    tf = True
    for f in _SCAN_FIELDS_1:
        if f not in sp:
            mlr.warn(f"Invalid scanParams, missing field: {f}")
            tf = False
    if any(f not in _SCAN_FIELDS_1 for f in sp.keys()):
        tf = False
    return tf


@setter("scanparams")
def _set_scanparams(v, param, val, args):
    """view = viewSet(view,'scanParams',scanParams,scanNum,groupNum);"""
    s, g = set_get_scan_and_group(v, args)
    if _isscan1(val):
        if _scan_ok(v, s, g):
            grp = _group(g)
            grp.scanParams = _sa_assign(grp.scanParams, s, val)
    else:
        mlr.disp("(viewSet) Invalid scanParams")


def _check_4x4(val, name):
    if np.shape(val if val is not None else np.zeros((0, 0))) != (4, 4):
        raise MatlabError(f"(viewSet) {name} transform should be a 4x4 matrix")


@setter("scanvol2tal")
def _set_scanvol2tal(v, param, val, args):
    """view = viewSet(view,'scanvol2tal',vol2tal,[scanNum],[groupNum]);"""
    s, g = set_get_scan_and_group(v, args)
    nscans_ok = _scan_ok(v, s, g)
    _check_4x4(val, "scanVol2tal")
    if nscans_ok:
        _sp_elem(g, s).vol2tal = val


@setter("scanvol2mag")
def _set_scanvol2mag(v, param, val, args):
    """view = viewSet(view,'scanvol2mag',vol2mag,[scanNum],[groupNum]);"""
    s, g = set_get_scan_and_group(v, args)
    nscans_ok = _scan_ok(v, s, g)
    _check_4x4(val, "scanVol2mag")
    if nscans_ok:
        _sp_elem(g, s).vol2mag = val


@setter("scanxform")
def _set_scanxform(v, param, val, args):
    """view = viewSet(view,'scanXform',sform,scanNum,groupNum);  (sform44 + sform_code 1)"""
    s, g = set_get_scan_and_group(v, args)
    if _scan_ok(v, s, g):
        sp = _sp_elem(g, s)
        if sp.get("niftiHdr") is None:
            sp.niftiHdr = MatStruct()   # MATLAB: field assignment on [] makes a struct
        sp.niftiHdr.sform44 = val
        sp.niftiHdr.sform_code = 1.0


@setter("base2scan")
def _set_base2scan(v, param, val, args):
    """view = viewSet(view,'base2scan',base2scan)  (sets the *base* sform, code 1)"""
    scan2mag = view_get(v, "scan2mag")
    view_set(v, "baseSform", np.asarray(scan2mag) @ np.asarray(val, dtype=float)
             @ xforms.inv(xforms.shift_origin_xform()))
    view_set(v, "baseSformCode", 1.0)


@setter("scan2base")
def _set_scan2base(v, param, val, args):
    """view = viewSet(view,'scan2base',scan2base)  (sets the *scan* sform, code 1)"""
    base2mag = view_get(v, "base2mag")
    view_set(v, "scanSform", np.asarray(base2mag) @ np.asarray(val, dtype=float)
             @ xforms.inv(xforms.shift_origin_xform()))
    view_set(v, "scanSformCode", 1.0)


@setter("scansform", "sform")
def _set_scansform(v, param, val, args):
    """view = viewSet(view,'scanSform',sform,scanNum,groupNum);  (also resets pixdim/voxelSize)"""
    _scan_sform(v, val, args, True)


def _scan_sform(v, val, args, reset_voxel_size):
    s, g = set_get_scan_and_group(v, args)
    if _scan_ok(v, s, g):
        sp = _sp_elem(g, s)
        if sp.get("niftiHdr") is None:
            sp.niftiHdr = MatStruct()
        sp.niftiHdr.sform44 = val
        if not reset_voxel_size:
            return
        pixdim = _qr_pixdim(val)
        mlr.disp("(viewSet:scanSform) The implied pixel dims are being reset to "
                 f"[{pixdim[0, 0]:0.2f} {pixdim[1, 0]:0.2f} {pixdim[2, 0]:0.2f}]")
        sp.niftiHdr.pixdim = _massign(sp.niftiHdr.get("pixdim"), [2, 3, 4], pixdim)
        sp.voxelSize = pixdim.T.copy()


@setter("sformcode", "scansformcode")
def _set_sformcode(v, param, val, args):
    """view = viewSet(view,'sformcode',sformcode,scanNum,groupNum);"""
    s, g = set_get_scan_and_group(v, args)
    if _scan_ok(v, s, g):
        sp = _sp_elem(g, s)
        if sp.get("niftiHdr") is None:
            sp.niftiHdr = MatStruct()
        sp.niftiHdr.sform_code = val


@setter("scanvoxelsize")
def _set_scanvoxelsize(v, param, val, args):
    """view = viewSet(view,'scanVoxelSize',voxelSize,scanNum,groupNum);"""
    s, g = set_get_scan_and_group(v, args)
    if _scan_ok(v, s, g):
        sp = _sp_elem(g, s)
        sp.voxelSize = val
        if sp.get("niftiHdr") is None:
            sp.niftiHdr = MatStruct()
        sp.niftiHdr.pixdim = _massign(sp.niftiHdr.get("pixdim"), [2, 3, 4], val)


@setter("newscan", "updatescan")
def _set_newscan(v, param, val, args):
    """view = viewSet(view,'newScan',scanParams);  view = viewSet(view,'updateScan',scanParams,scanNum);

    scanParams.fileName must name a NIfTI file in the current group's TSeries directory; the
    header is read and the scanParams rebuilt from it (the file is not written here). Both save
    mrSession.mat: a session open read-only refuses before anything changes."""
    check_writable(what="New scan (viewSet newScan)" if param == "newscan"
                   else "Updated scan (viewSet updateScan)")
    scan_params = val.copy().orderfields()
    if "fileName" not in scan_params:
        raise MatlabError("scanParams.fileName must be specified")
    tseriesdir = view_get(v, "tseriesdir")
    path = os.path.join(tseriesdir, scan_params.fileName)
    if not os.path.exists(path):
        raise MatlabError(f"Tseries file not found: {path}")
    hdr = mlr_image_read_nifti_header(path)
    if "description" not in scan_params:
        scan_params.description = ""
    scan_params.fileType = "Nifti"
    scan_params.niftiHdr = hdr
    pd = np.asarray(hdr.pixdim, dtype=float).ravel(order="F")
    dm = np.asarray(hdr.dim, dtype=float).ravel(order="F")
    scan_params.voxelSize = pd[[1, 2, 3]].reshape(1, 3)   # hdr.pixdim([2,3,4])'
    scan_params.totalFrames = float(dm[4])
    if "junkFrames" not in scan_params:
        scan_params.junkFrames = 0.0
    if "nFrames" not in scan_params:
        scan_params.nFrames = scan_params.totalFrames
    scan_params.dataSize = dm[[1, 2, 3]].reshape(1, 3)
    # see definitions for NIFTI_UNITS in nifti1.h
    xyzt = int(_num(hdr.xyzt_units))
    nifti_time_unit = xyzt & 0x38
    if nifti_time_unit == 8:          # seconds
        scan_params.framePeriod = pd[4] / 1
    elif nifti_time_unit == 16:       # milliseconds
        scan_params.framePeriod = pd[4] / 1000
    elif nifti_time_unit == 32:       # microseconds -- MATLAB quirk: divides by 10e6 (= 1e7)
        scan_params.framePeriod = pd[4] / 10e6
    else:                             # for old Analyze files
        scan_params.framePeriod = pd[4] / 1000
    scan_params.framePeriod = float(scan_params.framePeriod)
    mlr.disp(f"(viewSet) framePeriod set to: {scan_params.framePeriod:f}")
    if str(get_pref("verbose")).lower() == "yes":
        exp = 3 * (np.log2(nifti_time_unit) - 3) if nifti_time_unit else float("-inf")
        mlr.disp(f"(viewSet) Timing. Pixdim(5) units: {nifti_time_unit}. Scaling by 10e{exp:g}")
    # original filename / group: default to the current name and group
    if "originalFileName" not in scan_params:
        scan_params.originalFileName = cell_row([scan_params.fileName])
        scan_params.originalGroupName = cell_row([view_get(v, "groupName")])
    elif isinstance(scan_params.originalFileName, str):
        # MATLAB quirk: builds an unused local cell and leaves the field a char array
        pass
    # Check for required fields and sort them
    check, scan_params = isscan(scan_params)
    if not check:
        raise MatlabError("Invalid scanParams.")
    # Add scanParams to group
    curgroup = view_get(v, "currentGroup")
    grp = _group(curgroup)
    nscans = view_get(v, "nscans")
    if param == "newscan":
        if nscans < 1:
            grp.scanParams = MatStructArray([scan_params], scan_params.fieldnames, (1, 1))
            # auxParams with a default field (struct([]) does not behave well)
            grp.auxParams = MatStructArray([MatStruct(auxParams=1.0)], ["auxParams"], (1, 1))
            view_set(v, "curscan", 1)
        else:
            grp.scanParams = _sa_assign(grp.scanParams, nscans + 1, scan_params)
            # get an empty auxParams
            ap = grp.get("auxParams")
            if "auxParams" in grp and mlength(ap) >= nscans:
                aux = MatStruct({f: None for f in as_list(ap)[nscans - 1].fieldnames})
                grp.auxParams = _sa_assign(_sa_grow(ap, 0), nscans + 1, aux)
        # Reconcile analysis params and overlay data/params with tseries files
        _reconcile(v)
        mlr.gui_set(v, "nScans", nscans + 1)
        # Do the same for all the other views
        for w in mlr.views:
            if _is_live_view(w) and w is not v:
                if view_get(w, "currentGroup") == curgroup:
                    mlr.gui_set(w, "nScans", nscans + 1)
    elif param == "updatescan":
        if len(args) != 1:
            raise MatlabError("viewGet: updatescan, requires scan number.")
        scan_num = _num(args[0])
        if is_empty(view_get(v, "scanParams", scan_num)):
            raise MatlabError(f"viewGet: Scan #{scan_num} does not exist")
        grp.scanParams = _sa_assign(grp.scanParams, scan_num, scan_params)
    save_session()


@setter("deletescan")
def _set_deletescan(v, param, val, args):
    """view = viewSet(view,'deleteScan',scanNum,[fixAuxParams]);  (saves)

    Fixed on purpose (docs/differences.md): MATLAB removes only scanParams(scanNum) and leaves
    auxParams(scanNum), so from the deleted scan on every scan of the group reads its
    predecessor's auxParams -- stimfile, dicomInfo, eye position, spike info, fid file: viewGet
    reads them by scan number -- and so does MATLAB from the saved mrSession.mat (wrong
    event-related and GLM designs, silently). Here auxParams(scanNum) is removed too when it
    exists; the struct keeps its fields (a single entry leaves a 1x0 struct, which MATLAB reads
    as no auxParams: every reader checks the length). ``fixAuxParams`` false (an argument MATLAB
    does not have) reproduces MATLAB. `mrpytools check-session` reports sessions MATLAB's
    deleteScan has shifted (groups with more auxParams than scans).

    Fixed too (viewset_analysis.MATLAB_OTHER_VIEWS, True reproduces MATLAB): the other views on
    the group -- other windows' (Window > New Window) -- get their analyses' d reconciled with
    their params (reconcileAnalyses) and their current scan moved as the calling view's is
    (one back when it was after the deleted scan or the last one); MATLAB's loop
    (viewSet.m:686-692) only tells their windows the number of scans, so their d keeps the old
    scan numbers and their current scan may be past the end. A session open read-only refuses
    before anything changes (the save at the end would be refused: io/writeguard.py)."""
    from . import viewset_analysis
    check_writable(what="Delete scan (viewSet deleteScan)")
    scannum = _num(val)
    if scannum is None:
        # MATLAB: [] ~= [1:numscans] -> size mismatch error
        raise MatlabError("Arrays have incompatible sizes for this operation.")
    fix_aux_params = True if len(args) < 1 or args[0] is None else _if(args[0])
    numscans = view_get(v, "nscans")
    curgroup = view_get(v, "currentGroup")
    curscan = view_get(v, "currentScan")
    grp = _group(curgroup)
    # Remove it (and, unless MATLAB's behaviour is asked for, its auxParams)
    grp.scanParams = _sa_select(grp.scanParams, [scannum != i for i in range(1, numscans + 1)])
    ap = grp.get("auxParams")
    if fix_aux_params and isinstance(ap, (MatStruct, MatStructArray)) \
            and _valid_index(scannum, min(numscans, mlength(ap))):
        ap = _sa_grow(ap, 0)                            # (a 1x1 struct as a struct array)
        grp.auxParams = _sa_select(ap, [scannum != i for i in range(1, len(ap) + 1)])
    _reconcile(v)
    mlr.gui_set(v, "nScans", max(numscans - 1, 0))
    if curscan > scannum or curscan == numscans:
        view_set(v, "curscan", max(curscan - 1, 0))
        mlr.gui_set(v, "scan", max(curscan - 1, 0))
    for w in mlr.views:
        if _is_live_view(w) and w is not v:
            if view_get(w, "currentGroup") == curgroup:
                mlr.gui_set(w, "nScans", max(numscans - 1, 0))
                if not viewset_analysis.MATLAB_OTHER_VIEWS:
                    _follow_deleted_scan(w, scannum, numscans)
    save_session()


def _follow_deleted_scan(w, scannum, numscans):
    """FIX (viewset_analysis.MATLAB_OTHER_VIEWS): another view on the group whose scan
    ``scannum`` of ``numscans`` was deleted keeps showing the scan it showed, as the calling view
    does (viewSet.m:681-684): its current scan goes one back when it was after the deleted one,
    or was the last one (then the one before it shows); never past the scans left. MATLAB leaves
    another view's current scan as it was."""
    curscan = view_get(w, "currentScan")
    if curscan > scannum or curscan >= numscans:
        view_set(w, "curscan", max(min(curscan - 1, numscans - 1), 0))


# ----------------------------------------------------------------------------------------------
# Base anatomy
# ----------------------------------------------------------------------------------------------
@setter("newbase")
def _set_newbase(v, param, val, args):
    """view = viewSet(view,'newbase',baseStructure);  (isbase-validated; becomes current)

    A duplicate name opens MATLAB's mrParamsDialog (fields baseName, replace). Through
    ``mlr.ask(question, paramsInfo, default)`` the answer is a dict ``{'baseName', 'replace'}``
    or None (cancel -> returns False). MATLAB's default answer (same name, replace unchecked)
    would loop forever re-asking; here an unchanged answer is treated as cancel."""
    check, base_anatomy = isbase(val)
    if not check:
        raise MatlabError("Invalid base anatomy")
    base_names = view_get(v, "baseNames") or []
    name_match = [i for i, n in enumerate(base_names) if n == base_anatomy.name]
    replace_duplicates = 0
    while name_match:
        if not replace_duplicates:
            params_info = [["baseName", base_anatomy.name, "Change the name to a unique base name"],
                           ["replace", 0, "type=checkbox",
                            "Check to replace the loaded base with the same name"]]
            default = {"baseName": base_anatomy.name, "replace": 0}
            params = mlr.ask("Non unique Base name, please change", params_info, default)
            if params is None:
                return False
            params = dict(params)
            if params.get("baseName") == base_anatomy.name and not _if(params.get("replace")):
                # Deviation: MATLAB would re-open the dialog forever
                mlr.warn(f"(viewSet:newBase) Base name {base_anatomy.name} is not unique; not loaded")
                return False
        else:
            params = {"replace": replace_duplicates, "baseName": base_anatomy.name}
        if _if(params.get("replace")):
            # MATLAB quirk: deletes the base named params.baseName (not base_anatomy.name)
            view_set(v, "deleteBase", view_get(v, "baseNum", params["baseName"]))
            name_match = []
        else:
            base_anatomy.name = params["baseName"]
            # MATLAB compares against the names read before any deletion
            name_match = [i for i, n in enumerate(base_names) if n == base_anatomy.name]
    new_base_num = view_get(v, "numberofBaseVolumes") + 1
    memo.freeze(base_anatomy)
    if new_base_num == 1:
        v.s.baseVolumes = MatStructArray([base_anatomy], base_anatomy.fieldnames, (1, 1))
    else:
        v.s.baseVolumes = _sa_assign(v.s.baseVolumes, new_base_num, base_anatomy)
    # clear the caches of any reference to a base with the same name
    view_set(v, "baseCache", "clear", base_anatomy.name)
    view_set(v, "overlayCache", "clear", base_anatomy.name)
    view_set(v, "roiCache", "clear", base_anatomy.name)
    mlr.gui_set(v, "basePopup", _base_names(v))
    _call_callbacks(v, "baseChange")        # (mlrGuiSet 'basePopup' runs them: mlrGuiSet.m:63-70)
    # Set it to be the current base Volume
    view_set(v, "curBase", new_base_num)
    _call_callbacks(v, "newBase")


@setter("deletebase")
def _set_deletebase(v, param, val, args):
    """view = viewSet(view,'deletebase',baseNum);"""
    basenum = _num(val)
    numbases = view_get(v, "numberofbasevolumes")
    curbase = view_get(v, "currentBase")
    if basenum is None:
        raise MatlabError("Arrays have incompatible sizes for this operation.")
    v.s.baseVolumes = _sa_select(v.s.baseVolumes, [basenum != i for i in range(1, numbases + 1)])
    if numbases > 1:
        if curbase is not None and curbase > basenum:
            view_set(v, "currentBase", curbase - 1)
        elif basenum == curbase:
            view_set(v, "currentBase", 1)
    else:
        v.s.curBase = None
    string_list = _base_names(v)
    if not string_list:
        string_list = ["none"]
    mlr.gui_set(v, "basePopup", string_list)
    _call_callbacks(v, "baseChange")        # (mlrGuiSet 'basePopup' runs them: mlrGuiSet.m:63-70)


@setter("currentbase", "curbase", "curanat")
def _set_curbase(v, param, val, args):
    """view = viewSet(view,'currentbase',baseNum);  (restores orientation/rotate/depth)"""
    base_num = _num(val)
    num_bases = view_get(v, "numberofBaseVolumes")
    slice_orientation = view_get(v, "sliceOrientation")
    if _valid_index(base_num, num_bases):
        v.s.curBase = float(base_num)
        mlr.gui_set(v, "baseVolume", base_num)
        base_dims = view_get(v, "baseDims", base_num)
        mlr.gui_set(v, "baseDims", base_dims)
        base_type = view_get(v, "baseType", base_num)
        base_gamma = view_get(v, "baseGamma", base_num)
        mlr.gui_set(v, "baseType", base_type)
        mlr.gui_set(v, "baseGamma", base_gamma)
        # last known settings for this base
        base_slice_orientation = view_get(v, "baseSliceOrientation", base_num)
        base_rotate = view_get(v, "baseRotate", base_num)
        bt = _num(base_type)
        # flats/surfaces can only be viewed in one configuration
        if _if(base_type):
            base_slice_orientation = 1
        # 2D image
        if np.asarray(base_dims).ravel()[2] == 1:
            base_slice_orientation = 3
        if is_empty(base_slice_orientation):
            if not is_empty(slice_orientation):
                base_slice_orientation = slice_orientation
            else:
                base_slice_orientation = 3   # first loaded base: axial
        view_set(v, "sliceOrientation", base_slice_orientation)
        if bt == 0:
            mlr.gui_set(v, "curCoords", view_get(v, "baseCurCoords", base_num))
            mlr.gui_set(v, "multiAxis", view_get(v, "baseMultiAxis", base_num))
        else:  # flat and surfaces
            base_cortical_depth = view_get(v, "baseCorticalDepth", base_num)
            if is_empty(base_cortical_depth):
                # centre of the cortical ribbon
                bins = float(get_pref("corticalDepthBins"))
                base_cortical_depth = float(mround((bins - 1) / 2)) / (bins - 1)
            view_set(v, "corticalDepth", base_cortical_depth)
        if not is_empty(base_rotate):
            mlr.gui_set(v, "rotate", base_rotate)
        base_tilt = view_get(v, "baseTilt", base_num)
        if bt == 2:
            # mlrAdjustGUI(view,'set','Export surface','Enable','on') -- GUI only
            mlr.gui_set(v, "baseTilt", base_tilt)
            # mlrSetRotate3d(view, ~interrogatorActive) -- GUI only
        # else: mlrAdjustGUI 'Export surface' off, mlrSetRotate3d(view,0) -- GUI only
    _call_callbacks(v, "curBaseChange")


@setter("displaygyrussulcusboundary")
def _set_displaygyrussulcusboundary(v, param, val, args):
    """viewSet(view,'displayGyrusSulcusBoundary',val[0/1])"""
    v.s.displayGyrusSulcusBoundary = val
    mlr.gui_set(v, "displayGyrusSulcusBoundary", val)


@setter("basecurslice", "baseslice", "curslice", "currentslice")
def _set_curslice(v, param, val, args):
    """view = viewSet(view,'curSlice',sliceNum,[baseNum]);  (writes curCoords(sliceIndex))"""
    base_dims = view_get(v, "baseDims")
    slice_index = view_get(v, "basesliceindex")
    if not is_empty(base_dims):
        if slice_index is None:
            raise MatlabError("(viewSet:curSlice) undefined slice index")
        n_slices = int(np.asarray(base_dims).ravel()[slice_index - 1])
    else:
        n_slices = 0
    val = _num(val)
    if val is not None and val > 0 and val <= n_slices:
        cur_slice = view_get(v, "curSlice")
        if is_empty(cur_slice) or cur_slice != val:
            mlr.gui_set(v, "slice", val)
            base_num = set_get_base_num(v, args)
            num_bases = view_get(v, "numberofBaseVolumes")
            if _valid_index(base_num, num_bases):
                b = _base_elem(v, base_num)
                b.curCoords = memo.freeze(_massign(b.curCoords, slice_index, float(val)))
    else:
        mlr.disp(f"(viewSet) Slice {val} out of range: [1 {n_slices}]")


@setter("basesliceorientation", "sliceorientation", "basesliceindex")
def _set_sliceorientation(v, param, val, args):
    """view = viewSet(view,'sliceorientation',n,[baseNum]);  ('basesliceindex': n is the data
    dimension, converted through the base's permutation matrix)"""
    base_num = set_get_base_num(v, args)
    if is_empty(base_num):
        return None
    if isinstance(val, str):
        val = {"sagittal": 1, "coronal": 2, "axial": 3}.get(val, val)
    val = _num(val)
    if param == "basesliceindex":
        permutation = np.asarray(view_get(v, "baseVolPermutation", base_num), dtype=float)
        e = np.zeros(3)
        if val not in (1, 2, 3):
            raise MatlabError("(viewSet:basesliceindex) undefined sliceOrientation")
        e[val - 1] = 1
        # [m,sliceOrientation] = max(permutation' * e)
        slice_orientation = int(np.argmax(permutation.T @ e)) + 1
    else:
        slice_orientation = val
    if isinstance(slice_orientation, (int, float)) and 0 < slice_orientation <= 3:
        _base_set(v, base_num, "sliceOrientation", float(slice_orientation))
        if not is_empty(view_get(v, "fignum")) and not _if(view_get(v, "baseType", base_num)):
            mlr.gui_set(v, "sliceOrientation", slice_orientation)
            base_dims = np.asarray(view_get(v, "basedims", base_num)).ravel()
            slice_index = view_get(v, "baseSliceIndex", base_num)
            n_slices = base_dims[slice_index - 1]
            coords = np.asarray(view_get(v, "baseCurCoords", base_num)).ravel(order="F")
            # MATLAB quirk: indexes curCoords by sliceOrientation, not by sliceIndex
            slc = coords[int(slice_orientation) - 1]
            view_set(v, "curSlice", min(slc, n_slices))
            mlr.gui_set(v, "nSlices", n_slices)
            mlr.gui_set(v, "slice", max(1, min(slc, n_slices)))


@setter("baserotate", "rotate")
def _set_rotate(v, param, val, args):
    """view = viewSet(view,'rotate',rotation,[baseNum]);  (.surfaceRotate for surfaces and
    multi-axis volumes)"""
    base_num = set_get_base_num(v, args)
    num_bases = view_get(v, "numberofBaseVolumes")
    # MATLAB quirk: type/multiAxis of the *current* base decide which field is set
    base_type = _num(view_get(v, "baseType"))
    base_multi_axis = _num(view_get(v, "baseMultiAxis"))
    if _valid_index(base_num, num_bases):
        if base_type == 1 or (base_type == 0 and base_multi_axis == 0):
            _base_set(v, base_num, "rotate", val)
        else:
            _base_set(v, base_num, "surfaceRotate", val)
        mlr.gui_set(v, "rotate", val)


@setter("basetilt", "tilt")
def _set_tilt(v, param, val, args):
    """view = viewSet(view,'tilt',tilt,[baseNum]);  (surfaces / multi-axis volumes only)"""
    base_num = set_get_base_num(v, args)
    num_bases = view_get(v, "numberofBaseVolumes")
    base_type = _num(view_get(v, "baseType"))
    if _valid_index(base_num, num_bases):
        if base_type == 2 or (base_type == 0 and _num(view_get(v, "baseMultiAxis")) > 0):
            _base_set(v, base_num, "tilt", val)
            mlr.gui_set(v, "baseTilt", val)


@setter("basecorticaldepth", "corticaldepth", "curcorticaldepth")
def _set_corticaldepth(v, param, val, args):
    """viewSet(view,'corticaldepth',value,[baseNum]);  (scalar: min=max=value; [a b]: sorted)"""
    n = np.size(val) if val is not None else 0
    extra = () if len(args) == 0 else (args[0],)
    if n == 1:
        x = float(np.asarray(val).ravel()[0])
        view_set(v, "corticalMinDepth", x, *extra)
        view_set(v, "corticalMaxDepth", x, *extra)
    elif n == 2:
        cd = np.sort(np.asarray(val, dtype=float).ravel())
        view_set(v, "corticalMinDepth", float(cd[0]), *extra)
        view_set(v, "corticalMaxDepth", float(cd[1]), *extra)


def _set_cortical_bound(v, val, args, k, gui_param):
    base_num = _num(set_get_base_num(v, args))
    # MATLAB: if (baseNum > 0) -- no upper bound check (an index past the end grows the array)
    if base_num is not None and base_num > 0:
        bins = float(get_pref("corticalDepthBins"))
        r = mround(np.asarray(val, dtype=float) * (bins - 1))
        val = (float(r) if np.ndim(r) == 0 else r) / (bins - 1)
        b = _base_elem(v, base_num)
        b.curCorticalDepth = memo.freeze(_massign(b.get("curCorticalDepth"), k, val))
        if base_num == view_get(v, "curBase"):
            mlr.gui_set(v, gui_param, val)


@setter("basecorticalmindepth", "basemincorticaldepth", "corticalmindepth", "curcorticalmindepth")
def _set_corticalmindepth(v, param, val, args):
    """viewSet(view,'corticalmindepth',value,[baseNum]);  (quantised to corticalDepthBins)"""
    _set_cortical_bound(v, val, args, 1, "corticalMinDepth")


@setter("basecorticalmaxdepth", "basemaxcorticaldepth", "corticalmaxdepth", "curcorticalmaxdepth")
def _set_corticalmaxdepth(v, param, val, args):
    """viewSet(view,'corticalmaxdepth',value,[baseNum]);  (quantised to corticalDepthBins)"""
    _set_cortical_bound(v, val, args, 2, "corticalMaxDepth")


@setter("basecurcoords", "curcoords")
def _set_curcoords(v, param, val, args):
    """view = viewSet(view,'curcoords',value,[baseNum]);"""
    base_num = set_get_base_num(v, args)
    num_bases = view_get(v, "numberofBaseVolumes")
    if _valid_index(base_num, num_bases):
        _base_set(v, base_num, "curCoords", val)
        if base_num == view_get(v, "curBase"):
            mlr.gui_set(v, "curCoords", val)


@setter("basecoordmappath")
def _set_basecoordmappath(v, param, val, args):
    """view = viewSet(view,'basecoordmappath',baseCoordMapPath,[baseNum]);"""
    base_num = set_get_base_num(v, args)
    if not is_empty(base_num):
        b = v.s.baseVolumes[int(base_num) - 1]   # MATLAB: index error if out of range
        if "coordMap" in b:
            # MATLAB: field assignment on [] makes a struct; copy before change otherwise
            cm = b.coordMap.copy(deep=False) if isinstance(b.coordMap, MatStruct) else MatStruct()
            cm.path = val
            b.coordMap = cm


@setter("basecoordmap")
def _set_basecoordmap(v, param, val, args):
    """view = viewSet(view,'basecoordmap',baseCoordMap,[baseNum]);"""
    base_num = set_get_base_num(v, args)
    if not is_empty(base_num):
        b = v.s.baseVolumes[int(base_num) - 1]
        if "coordMap" in b:
            b.coordMap = memo.freeze(val)


@setter("basemin")
def _set_basemin(v, param, val, args):
    """view = viewSet(view,'basemin',number,[baseNum]);  (clip(1))"""
    base_num = set_get_base_num(v, args)
    if not is_empty(base_num):
        b = _base_elem(v, base_num)
        b.clip = memo.freeze(_massign(b.get("clip"), 1, val))


@setter("basemax")
def _set_basemax(v, param, val, args):
    """view = viewSet(view,'basemax',number,[baseNum]);  (clip(2))"""
    base_num = set_get_base_num(v, args)
    if not is_empty(base_num):
        b = _base_elem(v, base_num)
        b.clip = memo.freeze(_massign(b.get("clip"), 2, val))


def _simple_base_setter(field, doc):
    """``baseNum = getBaseNum(view,varargin); if ~isempty(baseNum) & ~isempty(view.baseVolumes),
    view.baseVolumes(baseNum).<field> = val; end``"""
    def f(v, param, val, args):
        base_num = set_get_base_num(v, args)
        if not is_empty(base_num) and not is_empty(v.s.baseVolumes):
            _base_set(v, base_num, field, val)
    f.__doc__ = doc
    f.__name__ = f"_set_base_{field}"
    return f


setter("baserange")(_simple_base_setter(
    "range", "view = viewSet(view,'baserange',[min max],[baseNum]);"))
setter("baseoverlay")(_simple_base_setter(
    "overlay", "view = viewSet(view,'baseOverlay',color,[baseNum]);"))
setter("baseoverlayalpha")(_simple_base_setter(
    "overlayAlpha", "view = viewSet(view,'baseOverlayAlpha',alpha,[baseNum]);"))
setter("basealpha")(_simple_base_setter(
    "alpha", "view = viewSet(view,'baseAlpha',alpha,[baseNum]);"))
setter("basehandle")(_simple_base_setter(
    "h", "view = viewSet(view,'baseHandle',h,[baseNum]);"))
setter("surfaceroihandle")(_simple_base_setter(
    "hROI", "view = viewSet(view,'surfaceROIHandle',h,[baseNum]);"))
setter("basemultidisplay")(_simple_base_setter(
    "multiDisplay", "view = viewSet(view,'baseMultiDisplay',multiDisplay,[baseNum]);"))
setter("basemultidisplaycontours")(_simple_base_setter(
    "multiDisplayContours",
    "view = viewSet(view,'baseMultiDisplayContours',multiDisplayContours,[baseNum]);"))
setter("basedisplayoverlay")(_simple_base_setter(
    "displayOverlay", "view = viewSet(view,'baseDisplayOverlay',displayOverlay,[baseNum]);"))
setter("basevol2mag")(_simple_base_setter(
    "vol2mag", "view = viewSet(view,'baseVol2mag',xform,[baseNum]);"))
setter("basevol2tal")(_simple_base_setter(
    "vol2tal", "view = viewSet(view,'baseVol2tal',xform,[baseNum]);"))
setter("basetalinfo")(_simple_base_setter(
    "talInfo", "view = viewSet(view,'basetalinfo',talinfo,[baseNum]);"))


@setter("base")
def _set_base(v, param, val, args):
    """view = viewSet(view,'base',base,[baseNum]);"""
    base_num = set_get_base_num(v, args)
    if not is_empty(base_num) and not is_empty(v.s.baseVolumes):
        v.s.baseVolumes = _sa_assign(v.s.baseVolumes, base_num, memo.freeze(val))


@setter("basegamma")
def _set_basegamma(v, param, val, args):
    """view = viewSet(view,'baseGamma',gamma,[baseNum]);"""
    cur_base = view_get(v, "curBase")
    base_num = set_get_base_num(v, args)
    if not is_empty(base_num) and not is_empty(v.s.baseVolumes):
        _base_set(v, base_num, "gamma", val)
    if base_num is not None and base_num == cur_base:
        mlr.gui_set(v, "baseGamma", val)


@setter("basemultiaxis")
def _set_basemultiaxis(v, param, val, args):
    """view = viewSet(view,'baseMultiAxis',multiAxis,[baseNum]);  (0 single, 1 multi, 2 3D)"""
    cur_base = view_get(v, "curBase")
    base_num = set_get_base_num(v, args)
    if not is_empty(base_num) and not is_empty(v.s.baseVolumes):
        _base_set(v, base_num, "multiAxis", val)
        mlr.gui_set(v, "rotate", view_get(v, "baseRotate", cur_base))
        mlr.gui_set(v, "baseTilt", view_get(v, "baseTilt", cur_base))


@setter("basexform")
def _set_basexform(v, param, val, args):
    """view = viewSet(view,'baseXform',sform,[baseNum]);  (sform + sform_code 1)"""
    base_num = set_get_base_num(v, args)
    if not is_empty(base_num) and not is_empty(v.s.baseVolumes):
        b = _base_elem(v, base_num)
        hdr = b.hdr.copy()
        hdr = nifti_io.set_sform(hdr, val)
        hdr.sform_code = 1.0
        b.hdr = memo.freeze(hdr)


@setter("basesform")
def _set_basesform(v, param, val, args):
    """view = viewSet(view,'basesform',sform,[baseNum]);  (keeps sform_code; resets pixdim)"""
    _base_sform(v, val, args, True)


def _base_sform(v, val, args, reset_voxel_size):
    base_num = set_get_base_num(v, args)
    if not is_empty(base_num) and not is_empty(v.s.baseVolumes):
        b = _base_elem(v, base_num)
        hdr = b.hdr.copy()
        sform_code = hdr.sform_code
        hdr = nifti_io.set_sform(hdr, val)
        hdr.sform_code = sform_code
        if reset_voxel_size:
            pixdim = _qr_pixdim(val)
            mlr.disp("(viewSet:baseSform) The implied pixel dims are being reset to "
                     f"[{pixdim[0, 0]:0.2f} {pixdim[1, 0]:0.2f} {pixdim[2, 0]:0.2f}]")
            hdr.pixdim = _massign(hdr.get("pixdim"), [2, 3, 4], pixdim)
        b.hdr = memo.freeze(hdr)


@setter("basesformcode")
def _set_basesformcode(v, param, val, args):
    """view = viewSet(view,'baseSformCode',sformCode,[baseNum]);"""
    base_num = set_get_base_num(v, args)
    if not is_empty(base_num) and not is_empty(v.s.baseVolumes):
        b = _base_elem(v, base_num)
        # copy before change: the header may be shared with the struct the base came from
        hdr = b.hdr.copy(deep=False) if isinstance(b.get("hdr"), MatStruct) else MatStruct()
        hdr.sform_code = val
        b.hdr = hdr


@setter("basename")
def _set_basename(v, param, val, args):
    """view = viewSet(view,'basename',nameString,[baseNum]);"""
    base_num = set_get_base_num(v, args)
    if not is_empty(base_num):
        _base_set(v, base_num, "name", val)
        mlr.gui_set(v, "basePopup", view_get(v, "baseNames"))
        _call_callbacks(v, "baseChange")    # (mlrGuiSet 'basePopup' runs them: mlrGuiSet.m:63-70)
