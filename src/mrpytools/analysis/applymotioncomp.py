"""Analysis > Motion Compensation > Apply MotionComp Transforms: GLM_v2's applyMotionCompTransform
(Plugin/GLM_v2/applyMotionCompTransform.m, by Rosa Sanchez and Julien Besle) -- the motion
compensation transforms estimated on some scans applied to other scans, e.g. those of the second
echo of a dual-echo sequence.

The dialog chooses the group of the motion-compensated scans (their transforms are the
``transforms`` saved beside each one's time series, as motionComp and motionCompWithinScan save
them; their ``params`` say how they were made), the group of the scans to correct and the group
to put the results into, then the motion-compensated scans and as many target scans, paired in
order. For each pair the target scan's frames are warped with the transforms -- warpAffine3, or
warpAffineInterp3 when the motion compensation corrected slice timing too -- with the
interpolation method and slice-time convention of that motion compensation, and saved as a new
scan of the destination group (saveNewTSeries: a float32 NIfTI file, viewSet newScan, which
saves mrSession.mat) with the base scan's qform and sform and a .mat file beside it holding
evalstr, params, transforms and tseriesFileName, as MATLAB saves them. A pair is skipped with
MATLAB's warning when the motion-compensated scan has no transforms, when their number is not
the target's number of frames, or when the two scans' sforms differ.

It runs in three stages (notes/05, "An analysis runs in three stages"; core/jobs.py):
prepare reads every pair's transforms, parameters and scan parameters from the view and says
the warnings; compute warps the frames -- in a worker thread in the GUI, with a progress bar that
can cancel it -- into temporary files (one float32 array per scan, frame by frame, so that
memory holds a few frames rather than MATLAB's two double copies of each scan); install creates
the destination group if needed and saves the scans. Script use::

    params = apply_motion_comp_transform(v, just_get_params=True)        # the dialogs
    params = apply_motion_comp_transform(v, MatStruct(motionCorrectedGroupName="MotionComp",
        targetsGroupName="Raw", destinationGroupName="MotionComp",
        motionCorrectedScanList=[1, 2], targetScanList=[3, 4]))         # no dialog

The warps are the ported warpAffine3 and warpAffineInterp3 (analysis/registration.py) with the
same arithmetic, bit for bit (:func:`warp_affine_interp3_frames` reads only the frames the
interpolation needs). Deviations (docs/differences.md, "ROI > Transform and Apply MotionComp
Transforms"): with params given there is no dialog (MATLAB shows its dialogs preset with them:
``ask=True``); Cancel in a scan list ends the command (MATLAB's Cancel button goes back to the
group dialog, its close box cancels); what MATLAB meets half-way -- an invalid slice-time
convention, a base scan missing from the target group, a 'cubic' or 'spline' motion
compensation (not ported, as in analysis/motioncomp.py) -- is found before anything is written;
a motion-compensated scan without motion compensation parameters (made by this command) is
skipped with a warning (MATLAB fails on params.baseScan); the new scan's originalFileName is the
target alone (MATLAB's ``originalFileName{1} = ...`` keeps a multi-scan target's other originals);
'nearest' interpolation with slice-time correction (warpAffineInterp3's interpn) is computed here
with interp3's rule (ties up).
"""

from __future__ import annotations

import os
import tempfile
import weakref
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from ..core.jobs import Job, Task, check_cancelled, old_style_progress, run_task
from ..core.mlr import SessionChangedError, check_session_file, mlr
from ..core.prefs import get_pref
from ..core.view import delete_view, new_view, view_get, view_set
from ..io import matfile
from ..io import nifti
from ..io.matfile import MatStruct, is_empty
from ..io.tseries import read_tseries, save_new_tseries
from ..mlab import cell_items, cell_row, mlength, num2str
from .registration import warp_affine3

__all__ = ["apply_motion_comp_transform", "prepare_apply_motion_comp_transform",
           "compute_apply_motion_comp_transform", "install_apply_motion_comp_transform",
           "apply_motion_comp_transform_dialog", "warp_affine_interp3_frames",
           "ApplyMotionCompJob", "ApplyMotionCompScan", "ApplyMotionCompResult", "TITLE",
           "EVALSTR"]

#: the dialog's title (applyMotionCompTransform.m:54)
TITLE = "applyMotionCompTransform parameters"
#: the evalstr saved beside each new scan (applyMotionCompTransform.m:202)
EVALSTR = ("thisView = newView('Volume'); thisView = applyMotionCompTransform(thisView,params);")
_NAME = "applyMotionCompTransform"
_SLICE_TIME_SHIFT = {"end of TR": 1.0, "middle of TR": 0.5, "beginning of TR": 0.0}


def _mr_msg_box(text):
    """mrMsgBox(msgstr): a message box when the 'verbose' preference is 'Yes', else disp."""
    if get_pref("verbose") == "Yes":
        mlr.ui.info_dialog(text)
    else:
        mlr.disp(text)


def _group_num(group_names, name) -> int:
    """``[~,num] = ismember(name, groupNames)``: 1-based, 0 when not found."""
    return group_names.index(name) + 1 if name in group_names else 0


def _scan_list(x) -> list:
    return [] if is_empty(x) else [int(s) for s in np.ravel(np.asarray(x, dtype=float))]


def _row(scans) -> np.ndarray:
    """A scan list as MATLAB keeps it: a 1 x n double row."""
    return np.array(scans, dtype=float).reshape(1, -1)


def _defined(params, name) -> bool:
    """``~fieldIsNotDefined(params, name)``."""
    return name in params and not is_empty(params[name])


# ==============================================================================================
# the dialogs
# ==============================================================================================
def _select_scans(v, title, preselected, group_num):
    """selectInList(thisView,'scans',title,preselected,groupNum): '<n>:<description> (<tseries
    file>)' for the group's scans, plus 'All' when there are several, ``preselected`` ticked
    (when it holds no 0). The scan numbers chosen, or None (cancelled, nothing chosen, or no
    scan in the group: MATLAB's warning)."""
    n = int(view_get(v, "nScans", group_num) or 0)
    if n == 0:
        mlr.warn("(selectInList) No Scans found!")
        return None
    names = ["%i:%s (%s)" % (i, _text(view_get(v, "description", i, group_num)),
                             _text(view_get(v, "tSeriesFile", i, group_num)))
             for i in range(1, n + 1)]
    if n > 1:
        names.append("All")
    pre = [p for p in preselected if 1 <= p <= n] if all(preselected) else []
    chosen = mlr.ui.select_from_list(title, names, pre)
    chosen = [] if chosen is None else [int(c) for c in np.ravel(chosen)]
    if not chosen:
        return None
    if n > 1 and (n + 1) in chosen:
        return list(range(1, n + 1))
    return sorted(c for c in chosen if 1 <= c <= n)


def _text(x) -> str:
    return "" if is_empty(x) else str(x)


def _params_info(mc_names, targets_names, destination_names):
    """applyMotionCompTransform.m:49-53."""
    return [
        ["motionCorrectedGroupName", list(mc_names), "type=popupmenu",
         "Name of the group of the motion-compensated scans"],
        ["targetsGroupName", list(targets_names), "type=popupmenu",
         "Name of the group of the scans to motion correct (Note: corresponding scans must be "
         "identically ordered in the motionCorrected and target groups)"],
        ["destinationGroupName", list(destination_names), "type=popupmenu",
         "Name of the group to put the new motion-compensated scans into"],
    ]


def _default_params(v, params):
    """applyMotionCompTransform.m:17-39: the fields not given (or empty) get their defaults --
    the first group for the motion-compensated scans and the destination, the current group for
    the targets, every scan of the two groups."""
    group_names = list(view_get(v, "groupNames") or [])
    current = view_get(v, "groupName", view_get(v, "currentGroup"))
    p = MatStruct() if params is None else (
        params.copy(deep=False) if isinstance(params, MatStruct) else MatStruct(dict(params)))
    if not _defined(p, "motionCorrectedGroupName"):
        p.motionCorrectedGroupName = group_names[0]
    if not _defined(p, "targetsGroupName"):
        p.targetsGroupName = current
    if not _defined(p, "destinationGroupName"):
        p.destinationGroupName = group_names[0]
    for scans_field, group_field in (("motionCorrectedScanList", "motionCorrectedGroupName"),
                                     ("targetScanList", "targetsGroupName")):
        if not _defined(p, scans_field):
            g = _group_num(group_names, p[group_field])
            if g == 0:
                raise ValueError(f"(applyMotionCompTransform) There is no group "
                                 f"{p[group_field]!r} ({group_field})")
            p[scans_field] = _row(range(1, int(view_get(v, "nScans", g) or 0) + 1))
    return p, group_names


def _copy_fields(temp, info, params):
    """mrParamsCopyFields(tempParams, params): the dialog's three fields into params (in place,
    new ones at the end) and its paramInfo -- a cell of the three paramsInfo rows -- as
    params.paramInfo (added after the other fields)."""
    if "paramInfo" not in params:
        params.paramInfo = None
    for row in info:
        params[row[0]] = temp[row[0]]
    params.paramInfo = cell_row([cell_row([row[0], cell_row(list(row[1])), *row[2:]])
                                 for row in info])
    return params


def apply_motion_comp_transform_dialog(v, params=None):
    """The dialog loop of applyMotionCompTransform (lines 17-100): the three groups, then the
    motion-compensated scans and the target scans (asked again, after a warning, until there are
    as many targets as motion-compensated scans). Returns the params (MATLAB's fields, with
    paramInfo), or None -- after mrMsgBox('motion compensation cancelled') -- when cancelled."""
    params, group_names = _default_params(v, params)
    mc_names = targets_names = destination_names = list(group_names)
    mc_names = _top(params.motionCorrectedGroupName, mc_names)
    targets_names = _top(params.targetsGroupName, targets_names)
    destination_names = _top(params.destinationGroupName, destination_names)
    info = _params_info(mc_names, targets_names, destination_names)
    temp = mlr.ui.params_dialog(TITLE, info, None)
    if temp is None:
        _mr_msg_box("motion compensation cancelled")
        return None
    mc_num = _group_num(group_names, temp["motionCorrectedGroupName"])
    if params.motionCorrectedGroupName != temp["motionCorrectedGroupName"]:
        params.motionCorrectedScanList = _row(
            range(1, int(view_get(v, "nScans", mc_num) or 0) + 1))
    # (MATLAB: Cancel in a scan list goes back to the group dialog, closing it cancels -- the
    # dialogs here cannot tell the two apart: either ends the command)
    chosen = _select_scans(v, "Select Motion-compensated scans",
                           _scan_list(params.motionCorrectedScanList), mc_num)
    if chosen is None:
        _mr_msg_box("motion compensation cancelled")
        return None
    params.motionCorrectedScanList = _row(chosen)
    targets_num = _group_num(group_names, temp["targetsGroupName"])
    if params.targetsGroupName != temp["targetsGroupName"]:
        params.targetScanList = _row(range(1, int(view_get(v, "nScans", targets_num) or 0) + 1))
    while True:
        chosen = _select_scans(v, "Select target scans", _scan_list(params.targetScanList),
                               targets_num)
        if chosen is None:
            _mr_msg_box("motion compensation cancelled")
            return None
        params.targetScanList = _row(chosen)
        if len(chosen) != mlength(params.motionCorrectedScanList):
            mlr.warn("(applyMotionCompTransform) the number of motion-compensated and target "
                     "scans must be identical")
        else:
            break
    return _copy_fields(temp, info, params)


def _top(item, items):
    from ..core.mrinit import put_on_top_of_list
    return put_on_top_of_list(item, items)


# ==============================================================================================
# the warps
# ==============================================================================================
def warp_affine_interp3_frames(frames, n_frames, shape, frame, A, slice_times=None, bad_val=0.0,
                               method="linear"):
    """``warpAffineInterp3(tseries,frame,A,sliceTimes,badVal,method)`` of a time series of
    ``n_frames`` frames of ``shape`` (ny, nx, nz) that is read a few frames at a time:
    ``frames(first, last)`` returns frames first..last (1-based, inclusive) as an array (ny, nx,
    nz, last-first+1). Only the frames the interpolation reaches are read (two or three: each
    slice is sampled at ``frame - sliceTimes(slice)``).

    'linear' is analysis/registration.py warp_affine_interp3's arithmetic -- the same
    coordinates, weights, corners and order of the sums -- bit for bit, including the first frame
    repeated when frame 1 is interpolated before itself and the last when the last frame is
    interpolated after itself (warpAffineInterp3.m:37-47). 'nearest' (MATLAB's interpn
    'nearest', which registration.py does not port) takes the sample nearest each point -- ties
    up, as interp3's nearest (render/imgproc.py) -- and badVal outside [1, n] on any axis."""
    if method not in ("linear", "nearest"):
        raise NotImplementedError(f"warpAffineInterp3: interpolation method {method!r} is not "
                                  "ported (use 'linear' or 'nearest')")
    ny, nx, nz = (int(s) for s in shape)
    st = (np.zeros(nz) if slice_times is None or np.size(slice_times) == 0
          else np.ravel(np.asarray(slice_times, dtype=float)))
    A = np.asarray(A, dtype=float)
    if A.shape[0] > 3:
        A = A[:3]
    n_orig = int(n_frames)
    nt = n_orig
    first_copy = last_copy = False
    if nt > 1 and frame == 1 and np.any(st > 0):       # replicate the first frame
        first_copy, frame, nt = True, 2, nt + 1
    if nt > 1 and frame == nt and np.any(st < 0):      # replicate the last frame
        last_copy, nt = True, nt + 1
    n_first = n_orig + (1 if first_copy else 0)

    def original(k):
        """The original frame (1-based) of frame k of the series with the copies."""
        if last_copy:
            k = np.minimum(k, n_first)
        if first_copy:
            k = np.maximum(k - 1, 1)
        return k

    yg, xg, zg = np.meshgrid(np.arange(1, ny + 1.0), np.arange(1, nx + 1.0),
                             np.arange(1, nz + 1.0), indexing="ij")
    coords = np.vstack([xg.ravel(order="F"), yg.ravel(order="F"), zg.ravel(order="F"),
                        np.ones(xg.size)])
    w = A @ coords
    tgrid = (frame - st[None, None, :]) * np.ones((ny, nx, nz))
    q = [np.asarray(c, dtype=float).ravel() for c in (w[1], w[0], w[2], tgrid.ravel(order="F"))]
    dims = (ny, nx, nz, nt)
    out = np.full(q[0].shape, bad_val, dtype=float)
    inside = np.ones(q[0].shape, dtype=bool)
    for d, c in enumerate(q):
        inside &= (c >= 1) & (c <= dims[d])
    if not inside.any():
        return out.reshape((ny, nx, nz), order="F")
    if method == "nearest":
        idx = [np.clip(np.floor(c[inside] + 0.5).astype(np.int64), 1, dims[d])
               for d, c in enumerate(q)]
        t = original(idx[3])
        f0 = int(t.min())
        block = np.asarray(frames(f0, int(t.max())))
        out[inside] = block[idx[0] - 1, idx[1] - 1, idx[2] - 1, t - f0]
        return out.reshape((ny, nx, nz), order="F")
    # interpn_linear (registration.py), the time axis read from the block of frames it needs
    lo, wts = [], []
    for d, c in enumerate(q):
        c = c[inside]
        n = dims[d]
        i0 = np.minimum(np.floor(c).astype(np.int64), max(n - 1, 1))
        i0 = np.maximum(i0, 1)
        lo.append(i0)
        wts.append(c - i0)
    needed = original(np.concatenate([lo[3], np.minimum(lo[3] + 1, nt)]))
    f0 = int(needed.min())
    block = np.asarray(frames(f0, int(needed.max())), dtype=float)
    acc = np.zeros(int(inside.sum()))
    for corner in range(16):
        weight = np.ones(acc.shape)
        idx = []
        for d in range(4):
            bit = (corner >> d) & 1
            weight = weight * (wts[d] if bit else 1 - wts[d])
            idx.append(np.minimum(lo[d] + bit, dims[d]) - 1)
        nz_ = weight != 0
        if nz_.any():
            vals = block[idx[0][nz_], idx[1][nz_], idx[2][nz_], original(idx[3][nz_] + 1) - f0]
            acc[nz_] += weight[nz_] * vals
    out[inside] = acc
    return out.reshape((ny, nx, nz), order="F")


class _Frames:
    """The frames of one time series file, read on demand (loadTSeries' reading: cbiReadNifti in
    the defaultPrecision preference, memory-mapped), as (nx, ny, nz, k) arrays."""

    def __init__(self, path, precision, dims, n_frames):
        self.path, self.precision = path, precision
        self.dims, self.n_frames = tuple(int(d) for d in dims), int(n_frames)

    def __call__(self, first, last):
        first, last = int(first), int(last)
        frame = first if first == last else [first, last]
        data = read_tseries(self.path, None, frame, None, None, self.precision,
                            nframes=self.n_frames)
        return np.asarray(data).reshape(self.dims + (last - first + 1,))


# ==============================================================================================
# the three stages
# ==============================================================================================
@dataclass(eq=False, kw_only=True)
class ApplyMotionCompScan:
    """One pair of scans: everything compute and install need, read by prepare."""
    target_scan: int
    motion_corrected_scan: int
    path: str                         # the target's time series file
    dims: tuple                       # (nx, ny, nz)
    total_frames: int
    transforms: list                  # 4x4 arrays, one per frame
    transforms_cell: object           # as viewGet 'transforms' read them (saved in the .mat)
    slice_times: Optional[np.ndarray]  # newSliceTimes; None without slice-time correction
    interp_method: str
    scan_params: MatStruct            # the new scan's params (description, files, qform, sform)


@dataclass(eq=False, kw_only=True)
class ApplyMotionCompJob(Job):
    """prepare's job: the params, the destination group, the precision the time series are read
    in, and one :class:`ApplyMotionCompScan` per pair that is not skipped."""
    params: MatStruct
    destination_group_name: str
    precision: str = "double"
    scans: list = field(default_factory=list)


@dataclass(eq=False)
class ApplyMotionCompResult:
    """compute's result: the job, the temporary folder and one float32 .npy file (x, y, z, t)
    per scan. The folder is deleted by install -- or when the result is dropped (a job cancelled
    after compute had finished)."""
    job: ApplyMotionCompJob
    folder: str
    files: list

    def __post_init__(self):
        self._cleanup = weakref.finalize(self, _remove_folder, self.folder)

    def cleanup(self):
        self._cleanup()


def _remove_folder(folder):
    import shutil
    shutil.rmtree(folder, ignore_errors=True)


def _motion_params(v, scan, group_num):
    """``getfield(viewGet(thisView,'params',scan,group),'params')``: the params of the motion
    compensation that made the scan, or None when its .mat file has none (or not the fields this
    command reads)."""
    side = view_get(v, "params", scan, group_num)
    p = side.get("params") if isinstance(side, MatStruct) else None
    if not isinstance(p, MatStruct):
        return None
    need = ["baseScan", "sliceTimeCorrection", "interpMethod"]
    if not all(k in p and not is_empty(p[k]) for k in need):
        return None
    if np.ravel(p.sliceTimeCorrection)[0] and is_empty(p.get("sliceTimeString")):
        return None
    return p


def _set_first(cell, value):
    """``scanParams.originalFileName{1} = value``: mrPyTools keeps only the new first element (a
    multi-scan target's other originals are not this scan's)."""
    return cell_row([value])


def prepare_apply_motion_comp_transform(v, params):
    """The checks of applyMotionCompTransform's loop (lines 121-133) and what each pair needs,
    read from the view (nothing is changed): the transforms of the motion-compensated scan, the
    target's frames, the motion compensation's params (its base scan's qform and sform in the
    target group, its slice-time convention, its interpolation), the target's file and scan
    params with the new description and files. A skipped pair is a warning (MATLAB's). Raises
    before anything is computed for what MATLAB would fail on half-way. Returns the job, or None
    when every pair was skipped."""
    group_names = list(view_get(v, "groupNames") or [])
    mc_group = _group_num(group_names, params.motionCorrectedGroupName)
    targets_group = _group_num(group_names, params.targetsGroupName)
    for g, what in ((mc_group, "motionCorrectedGroupName"), (targets_group, "targetsGroupName")):
        if g == 0:
            raise ValueError(f"(applyMotionCompTransform) There is no group {params[what]!r} "
                             f"({what})")
    if not isinstance(params.get("destinationGroupName"), str) or \
            not params.destinationGroupName:
        raise ValueError("(applyMotionCompTransform) destinationGroupName must be a group name")
    mc_scans = _scan_list(params.motionCorrectedScanList)
    targets = _scan_list(params.targetScanList)
    if len(mc_scans) != len(targets):
        raise ValueError("(applyMotionCompTransform) the number of motion-compensated and "
                         "target scans must be identical")
    precision = get_pref("defaultPrecision") or "double"
    job = ApplyMotionCompJob(group_name=params.targetsGroupName, params=params,
                             destination_group_name=params.destinationGroupName,
                             precision=precision)
    for mc, target in zip(mc_scans, targets):
        for scan, g, what in ((mc, mc_group, params.motionCorrectedGroupName),
                              (target, targets_group, params.targetsGroupName)):
            if not 1 <= scan <= int(view_get(v, "nScans", g) or 0):
                raise ValueError(f"(applyMotionCompTransform) There is no scan {scan} in group "
                                 f"{what}")
        transforms = view_get(v, "transforms", mc, mc_group)
        total = int(np.ravel(view_get(v, "totalFrames", target, targets_group))[0])
        if is_empty(transforms):
            mlr.warn(f"(applyMotionCompTransform) Scan {num2str(mc)} in group "
                     f"{params.motionCorrectedGroupName} does not contain motion parameter "
                     "estimates, skipping...")
            continue
        if mlength(transforms) != total:
            mlr.warn("(applyMotionCompTransform) Number of frames in motion-corrected and target "
                     "scans do not match, skipping...")
            continue
        s2s = np.asarray(view_get(v, "scan2scan", mc, mc_group, target, targets_group),
                         dtype=float)
        if np.any(np.abs(np.eye(4) - s2s) > 1e-6):
            mlr.warn("applyMotionCompTransform not implemented for scans with different sforms, "
                     "skipping...")
            continue
        motion = _motion_params(v, mc, mc_group)
        if motion is None:
            # (MATLAB fails on motionParams.baseScan: e.g. a scan made by this command, whose
            # params are its own)
            mlr.warn(f"(applyMotionCompTransform) Scan {num2str(mc)} in group "
                     f"{params.motionCorrectedGroupName} has no motion compensation parameters "
                     "(params.baseScan, sliceTimeCorrection, interpMethod), skipping...")
            continue
        base_scan = int(np.ravel(motion.baseScan)[0])
        base_qform = view_get(v, "scanqform", base_scan, params.targetsGroupName)
        base_sform = view_get(v, "scansform", base_scan, params.targetsGroupName)
        if base_qform is None or base_sform is None:
            # (MATLAB fails in cbiSetNiftiQform after warping the scan)
            raise ValueError(f"(applyMotionCompTransform) The base scan {base_scan} of the motion "
                             f"compensation of scan {mc} (group {params.motionCorrectedGroupName})"
                             f" is not a scan of group {params.targetsGroupName}")
        interp = str(motion.interpMethod)
        stc = bool(np.ravel(motion.sliceTimeCorrection)[0])
        if interp not in ("linear", "nearest"):
            raise NotImplementedError(f"(applyMotionCompTransform) the motion compensation of "
                                      f"scan {mc} used interpMethod {interp!r}: only 'nearest' "
                                      "and 'linear' are ported")
        new_slice_times = None
        if stc:
            slice_times = np.ravel(np.asarray(view_get(v, "sliceTimes", target, targets_group),
                                              dtype=float))
            convention = str(motion.sliceTimeString)
            if convention not in _SLICE_TIME_SHIFT:
                raise ValueError("Invalid slice times")          # (mrErrorDlg, line 169)
            new_slice_times = slice_times - _SLICE_TIME_SHIFT[convention] \
                if _SLICE_TIME_SHIFT[convention] else slice_times
        # applyMotionCompTransform.m:189-197: the new scan's params
        sp = view_get(v, "scanParams", target, targets_group)
        sp.description = (f"Full Motion compensation of {params.targetsGroupName} scan "
                          f"{num2str(target)}: {_text(sp.get('description'))}")
        sp.fileName = None
        sp.originalFileName = _set_first(sp.get("originalFileName"),
                                         view_get(v, "tseriesfile", target, targets_group))
        sp.originalGroupName = _set_first(sp.get("originalGroupName"),
                                          view_get(v, "groupName", targets_group))
        nifti.set_qform(sp.niftiHdr, base_qform)
        nifti.set_sform(sp.niftiHdr, base_sform)
        cells = cell_items(transforms)
        job.scans.append(ApplyMotionCompScan(
            target_scan=target, motion_corrected_scan=mc,
            path=str(view_get(v, "tseriesPathStr", target, targets_group)),
            dims=tuple(int(d) for d in np.ravel(view_get(v, "scanDims", target,
                                                         targets_group))[:3]),
            total_frames=total, transforms=[np.asarray(t, dtype=float) for t in cells],
            transforms_cell=transforms, slice_times=new_slice_times, interp_method=interp,
            scan_params=sp))
    return job if job.scans else None


def compute_apply_motion_comp_transform(job, progress, cancelled):
    """applyMotionCompTransform.m:175-186 for every pair: each frame of the target warped by its
    transform -- warpAffine3(tseries(:,:,:,frame),transforms{frame},NaN,0,interpMethod), or with
    slice-time correction warpAffineInterp3(tseries,frame,transforms{frame},newSliceTimes,NaN,
    interpMethod) -- and kept as float32 (saveNewTSeries' single) in a temporary file. Reads the
    time series itself (no view, no mlr). Returns an :class:`ApplyMotionCompResult`."""
    folder = tempfile.mkdtemp(prefix="mrpytools-applymotioncomp-")
    try:
        files = []
        total = sum(s.total_frames for s in job.scans) or 1
        done = 0
        for k, s in enumerate(job.scans):
            text = (f"(applyMotionCompTransform) Warping image volumes for scan "
                    f"{num2str(s.target_scan)}.  Please wait...")
            path = os.path.join(folder, f"scan{k + 1}.npy")
            out = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32,
                                            shape=s.dims + (s.total_frames,), fortran_order=True)
            frames = _Frames(s.path, job.precision, s.dims, s.total_frames)
            for frame in range(1, s.total_frames + 1):
                check_cancelled(cancelled)
                progress(done / total, text)
                transform = s.transforms[frame - 1]
                if s.slice_times is not None:
                    out[..., frame - 1] = warp_affine_interp3_frames(
                        frames, s.total_frames, s.dims, frame, transform, s.slice_times, np.nan,
                        s.interp_method)
                else:
                    out[..., frame - 1] = warp_affine3(frames(frame, frame)[..., 0], transform,
                                                       np.nan, 0, s.interp_method)
                done += 1
            out.flush()
            del out
            files.append(path)
        progress(1.0, "(applyMotionCompTransform) done")
    except BaseException:
        _remove_folder(folder)
        raise
    return ApplyMotionCompResult(job, folder, files)


def _save_sidecar(view_dest, name, params, transforms):
    """applyMotionCompTransform.m:201-205: evalstr, params, transforms and tseriesFileName in
    <tseries name>.mat beside the new scan."""
    tdir = view_get(view_dest, "tseriesdir")
    matfile.savemat(os.path.join(tdir, os.path.splitext(name)[0] + ".mat"),
                    {"evalstr": EVALSTR, "params": params, "transforms": transforms,
                     "tseriesFileName": name})


def install_apply_motion_comp_transform(v, result):
    """applyMotionCompTransform.m:105-113 and 188-213: a new view on the destination group
    (made with viewSet 'newGroup' if it does not exist: mrSession.mat is saved), each warped
    scan saved there (saveNewTSeries: the NIfTI file, viewSet newScan, mrSession.mat saved) with
    its .mat file, the view deleted. Returns the params (MATLAB's second output). If saving
    mrSession.mat is declined after a scan was added (SessionChangedError), that scan keeps its
    .mat file and the error is raised; the scans not saved yet are not."""
    job = result.job
    try:
        view_dest = new_view()
        try:
            dest = view_get(view_dest, "groupNum", job.destination_group_name)
            if is_empty(dest):
                view_set(v, "newGroup", job.destination_group_name)   # (saves mrSession.mat)
                dest = view_get(view_dest, "groupNum", job.destination_group_name)
            view_set(view_dest, "currentGroup", dest)
            for s, path in zip(job.scans, result.files):
                data = np.load(path, mmap_mode="r")
                n_before = int(view_get(view_dest, "nScans") or 0)
                try:
                    _, name = save_new_tseries(view_dest, data, s.scan_params,
                                               s.scan_params.niftiHdr)
                except SessionChangedError:
                    n = int(view_get(view_dest, "nScans") or 0)
                    if n == n_before + 1:     # added, its save declined: it gets its .mat file
                        _save_sidecar(view_dest, view_get(view_dest, "tseriesFile", n),
                                      job.params, s.transforms_cell)
                    raise
                finally:
                    del data
                _save_sidecar(view_dest, name, job.params, s.transforms_cell)
        finally:
            delete_view(view_dest)
    finally:
        result.cleanup()
    return job.params


def apply_motion_comp_transform(v, params=None, *, just_get_params=False, ask=None,
                                progress=None, runner=None):
    """``[thisView, params] = applyMotionCompTransform(thisView, params, ...)``: the dialogs when
    ``params`` is None (or ``ask``; MATLAB always shows them, preset with the params), then the
    three stages -- by ``runner`` in the background when given (the GUI's: the BackgroundJob is
    returned at once), else here. Returns the params, or None when cancelled or every pair was
    skipped (``just_get_params``: the params after the dialogs)."""
    if ask is None:
        ask = params is None
    if ask:
        params = apply_motion_comp_transform_dialog(v, params)
        if params is None:
            return None
    else:
        params, _ = _default_params(v, params)
    if just_get_params:
        return params
    # not in MATLAB: if mrSession.mat was changed by another program, ask now, before anything is
    # computed or written (core/mlr.py), as the motion compensation commands do
    check_session_file("Apply motion compensation transforms")
    job = prepare_apply_motion_comp_transform(v, params)
    if job is None:
        return None
    return run_task(Task(_NAME, v, job, compute_apply_motion_comp_transform,
                         install_apply_motion_comp_transform),
                    runner, old_style_progress(progress) if runner is None else None)
