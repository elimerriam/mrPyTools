"""Concatenate Time Series (``Analysis/ConcatTSeries/concatTSeries.m``).

Concatenates the selected scans of a group into one new scan of the 'Concatenation' group. Each scan
loses its junk frames, can be warped to a base scan, is detrended and highpass filtered (or just
detrended), optionally has a global component projected out (projectOutMeanVector) and is optionally
converted to percent signal (divided by its mean). ``concatInfo`` (scan and volume of every frame, run
transitions, filters, the projections' mean vectors) is saved next to the new time series. The tSense
notch filter is not offered in the dialog -- it is applied when asked for explicitly
(``notchFilterForTSense`` in the params).

projectOutMeanVector (the dialog's checkbox; then two lists, 'Select source roi(s) ...' and 'Select
target roi(s) ...', 'Whole scan' first: analysis/projection.py ``project_out_mean_vector_params``):
after the filtering and before the percent-signal conversion, the mean time series of the source
ROI(s) is projected out of the target ROI(s) of each scan (analysis/projection.py). concatInfo
gets ``projection{n}`` (sourceName, sourceMeanVector: one unit row vector per run, what GLM_v2's
and the event-related designs project out of their regressors, and GLM_v2's effective degrees of
freedom take out of the noise); after the concatenation the analysis 'projectionAnal' -- overlays
r (one run) or r1..rN and mean_r (the correlation of each voxel with the source's mean), its d the
runs' projections, interrogator projectOutMeanVectorPlot (plot/projectionplot.py) -- is saved in
the concatenation group (mrDispOverlay: analysis/dispoverlay.py) and, where the view already has
a projectionAnal loaded in that group, loaded again in its place, as MATLAB does.

Fixed on purpose (``concat_tseries(..., matlab=True)`` reproduces MATLAB; docs/differences.md
"Concatenate: projectOutMeanVector"): a warped scan's projection uses the voxels of the ROIs in
the warp base scan, whose grid the warped data are on (MATLAB: in the scan's own grid); a scan that
is itself a concatenation is projected as one run, as it is filtered (MATLAB splits it by its own
runs and then fails making the overlays, after the time series are written and before concatInfo
is); the ROIs are checked for voxels in every scan before anything is written; a source whose mean
is NaN or has a zero norm in a scan stops the command (analysis/projection.py
``SourceMeanError``; MATLAB writes NaN into every target voxel).

Not in MATLAB (data safety): a concatenation that stops with an error after it has begun writing
-- the projection's error, a full disk, a MemoryError on a large run -- is taken out again (the
new scan out of the group in memory and, when it was saved there, out of mrSession.mat; the files
it wrote deleted, never one that was there before); MATLAB leaves a scan with some of its runs and
no concatInfo, which event-related and GLM analyses would take for one run (``matlab=True``
leaves it too). The group the command made for it, empty again, goes too, with the folders it
made if they are empty (the user's decision of 2026-11-30; MATLAB keeps it); after a declined
save only out of memory. ``params.projectOutMeanVector`` without ``projectOutMeanVectorParams`` (a script)
is refused before anything is written (MATLAB fails on the missing field after making the
group)."""

from __future__ import annotations

import copy
import os

import numpy as np

from ..core.mlr import SessionChangedError, check_session_file, mlr, save_session
from ..core.mrinit import put_on_top_of_list
from ..core.prefs import get_pref
from ..core.selectinlist import scan_entry, select_in_list
from ..core.view import delete_view, new_view, view_get, view_set
from ..io import matfile
from ..io import nifti
from ..io.matfile import MatStruct, MatStructArray, as_list, is_empty
from ..io.mlrimage import read_nifti_header
from ..io.tseries import append_tseries, load_tseries, save_new_tseries
from ..mlab import cell_row, hot
from .projection import check_rois, project_out_mean_vector, project_out_mean_vector_params
from .reconcile import default_reconcile_params
from .registration import warp_affine3, warp_series_method
from .signalproc import apply_hipass, event_related_detrend, hipass_filter

__all__ = ["concat_tseries", "concat_params_info", "concat_reconcile_params", "FILTER_TYPES",
           "PROJECTION_ANALYSIS"]

FILTER_TYPES = ["Detrend and highpass", "Detrend only", "None"]
_ALL_INTERP = ["nearest", "linear", "spline", "cubic"]
#: the analysis concatTSeries saves the projections in (mrDispOverlay's saveName and analName)
PROJECTION_ANALYSIS = "projectionAnal"
_PROJECT_HELP = ("Project out a mean vector defined from one roi out of the data. This is used if you "
                 "want to remove a global component that is estimated as the mean over some roi from "
                 "your data. If you select this you will be asked to choose one roi for defining the "
                 "mean vector of what you want to project out and another roi from which you want to "
                 "project out.")


def _scan_names(v, group_num, n):
    """concatTSeries.m:113-115's popup of the warp's base scan: sprintf('%i:%s (%s)', i,
    description, tSeriesFile) as MATLAB writes it (core/selectinlist.py scan_entry: a description
    [] gives '1:run01.nii (', not '1:None (run01.nii)')."""
    return [scan_entry(i, view_get(v, "description", i, group_num),
                       view_get(v, "tSeriesFile", i, group_num)) for i in range(1, n + 1)]


def _need_to_warp(v):
    n = int(view_get(v, "nScans") or 0)
    return any(not np.array_equal(np.asarray(view_get(v, "scan2scan", 1, None, i)), np.eye(4)) for i in range(2, n + 1))


def concat_params_info(v):
    """``(paramsInfo, defaults, needToWarp)`` of concatTSeries' dialog."""
    need = _need_to_warp(v)
    interp = [m for m in _ALL_INTERP]
    pref = get_pref("interpMethod")
    if pref in interp:
        interp = put_on_top_of_list(pref, interp)
    groups = view_get(v, "groupNames") or []
    gname = view_get(v, "groupName")
    info = [["groupName", put_on_top_of_list(gname, groups), "type=popupmenu", "Name of group from which to make concatenation"],
            ["newGroupName", "Concatenation", "Name of group to which concatenation will be saved. If group does not "
                                              "already exist, it will be created."],
            ["description", "Concatenation of [x...x]", "Description that will be set to have the scannumbers that are selected"],
            ["filterType", list(FILTER_TYPES), "type=popupmenu", "Which filter to use. Highpass filtering will use the cutoff below."],
            ["filterCutoff", 0.01, "minmax=[0 inf]", "Highpass filter cutoff in Hz"],
            ["percentSignal", 1, "type=checkbox", "Convert to percent signal change. This is done by simply dividing by the "
                                                  "mean, so that you get a timecourse where the mean is 1."]]
    defaults = {"groupName": gname, "newGroupName": "Concatenation", "description": "Concatenation of [x...x]",
                "filterType": FILTER_TYPES[0], "filterCutoff": 0.01, "percentSignal": 1}
    if need:
        info.append(["warp", 1, "type=checkbox", "Warp images based on alignment. This can be used to concatenate "
                                                 "together scans taken on different days."])
        info.append(["warpInterpMethod", interp, "type=popupmenu", "Interpolation method for warp", "contingent=warp"])
        defaults.update(warp=1, warpInterpMethod=interp[0])
    info.append(["projectOutMeanVector", 0, "type=checkbox", _PROJECT_HELP])     # concatTSeries.m:74
    defaults["projectOutMeanVector"] = 0
    return info, defaults, need


def concat_reconcile_params(group_name, params):
    """concatTSeriesReconcileParams / mrParamsReconcile: match the scan list to the group's scans via the
    time series file names (``tseriesFile`` is added the first time)."""
    return default_reconcile_params(group_name, params)[0]


#: the dialog's title: concatTSeries.m:85 calls mrParamsDialog(paramsInfo) without one, so its
#: window is mrParamsDialog's default 'Set parameters' (mrParamsDialog.m:122-123)
DIALOG_TITLE = "Set parameters"


def _ask_params(v, scan_list, default_params):
    info, defaults, need = concat_params_info(v)
    p = dict(defaults) if default_params else mlr.params_dialog(DIALOG_TITLE, info, defaults, modal=True)
    if p is None:
        return None
    params = MatStruct()
    for k, val in p.items():
        params[k] = val
    group_name = params.groupName
    if group_name != view_get(v, "groupName"):
        view_set(v, "groupName", group_name)
    n = int(view_get(v, "nScans"))
    gnum = view_get(v, "groupNum", group_name)
    if scan_list is not None:
        params.scanList = np.asarray(scan_list, dtype=float).reshape(1, -1)
    elif default_params:
        params.scanList = np.arange(1, n + 1, dtype=float).reshape(1, -1)
    else:
        # concatTSeries.m:99: selectInList(view,'scans','Select Scans',1:viewGet(view,'nScans'))
        # -- the group's scans and 'All', every scan ticked; Cancel, the close button and OK with
        # nothing chosen are all empty (isempty: return)
        chosen = select_in_list(v, "scans", "Select Scans", list(range(1, n + 1)))
        if not chosen:
            return None
        params.scanList = np.asarray(chosen, dtype=float).reshape(1, -1)
    if not need:
        params.warp = 0
        params.warpInterpMethod = _ALL_INTERP[0]
    if params.warp:
        if default_params:
            params.warpBaseScan = float(np.ravel(params.scanList)[0])
        else:
            names = _scan_names(v, gnum, n)
            # concatTSeries.m:115: mrParamsDialog without a title too ('Set parameters')
            w = mlr.params_dialog(DIALOG_TITLE, [["warpBaseScan", names, "type=popupmenu",
                                                      "The scan that will be used as the base scan to warp all the other scans to"]],
                                  {"warpBaseScan": names[0]}, modal=True)
            if w is None:
                return None
            params.warpBaseScan = float(names.index(w["warpBaseScan"]) + 1)
    # concatTSeries.m:123-127: the ROIs of the projection (the two lists; defaultParams: the
    # whole scan for both, set whether or not the projection is asked for, as MATLAB's)
    if _flag(params, "projectOutMeanVector") or default_params:
        pomv = project_out_mean_vector_params(v, default_params)
        if pomv is None:
            return None
        params.projectOutMeanVectorParams = pomv
    return concat_reconcile_params(params.groupName, params)


def _flag(params, name) -> bool:
    """A checkbox of the params: false when missing or empty (MATLAB's ``if []``)."""
    if name not in params or is_empty(params[name]):
        return False
    return bool(np.all(np.asarray(params[name], dtype=float) != 0))


def concat_tseries(v, params=None, *, just_get_params=False, default_params=False, scan_list=None, progress=None,
                   matlab=False):
    """``[view params] = concatTSeries(view, params, 'justGetParams', 'defaultParams', 'scanList')``.
    Returns the params (None if cancelled). ``matlab=True``: the projection of a warped scan or of a
    scan that is a concatenation as MATLAB computes it, and a concatenation that fails half-way
    left as far as it got (module docstring)."""
    progress = progress or mlr.progress
    if params is None:
        params = _ask_params(v, scan_list, default_params)
    else:
        params = concat_reconcile_params(params.groupName, params)
    if params is None:
        return None
    if just_get_params:
        return params
    if _flag(params, "projectOutMeanVector"):
        _projection_params(params)          # (not in MATLAB: a missing field, before anything)
    # not in MATLAB: if mrSession.mat was changed by another program, ask now, before anything is
    # computed or written, rather than when the new scan is saved (core/mlr.py)
    check_session_file("Concatenate time series")
    view_base = new_view()
    try:
        group_num = view_get(view_base, "groupNum", params.groupName)
        if not group_num:
            raise RuntimeError(f"concatTSeries: {params.groupName} does not exist.")
        view_set(view_base, "currentGroup", group_num)
        # not in MATLAB: an ROI of the projection without a voxel in a scan stops the command
        # before anything is written (a group, a time series), not half-way through the scans
        _check_projection_rois(v, params, int(group_num), matlab)
        view_concat = new_view()
        try:
            concat_num = view_get(view_concat, "groupNum", params.newGroupName)
            new_group = None
            if is_empty(concat_num):
                # (what newGroup is about to make -- the group, and its folders where missing --,
                # for the rollback of a concatenation that fails: _forget_new_scan)
                gdir = os.path.join(mlr.home_dir, str(params.newGroupName))
                new_group = (str(params.newGroupName), gdir, not os.path.isdir(gdir),
                             not os.path.isdir(os.path.join(gdir, "TSeries")))
                try:
                    view_set(v, "newGroup", params.newGroupName)
                except BaseException:
                    # newGroup adds the group before it makes the folders and saves: a failure
                    # there (a folder it cannot make, a declined save) takes it out again
                    num = view_get(view_concat, "groupNum", params.newGroupName)
                    if not matlab and not is_empty(num):
                        _, problems = _forget_new_group(view_concat, int(num), new_group)
                        if problems:
                            mlr.warn("(concatTSeries) " + "; ".join(problems))
                    raise
                concat_num = view_get(view_concat, "groupNum", params.newGroupName)
            view_set(view_concat, "currentGroup", concat_num)
            _concat(v, view_base, view_concat, params, group_num, progress, matlab,
                    new_group=new_group)
        finally:
            delete_view(view_concat)
    finally:
        delete_view(view_base)
    return params


def _projection_params(params):
    """params.projectOutMeanVectorParams as concatTSeries passes it to projectOutMeanVector
    (concatTSeries.m:327): a struct with sourceROI and targetROI (projectOutMeanVectorParams'),
    or what projectOutMeanVector takes for its source with the whole scan as target -- [] (None):
    the whole scan, as MATLAB. Not in MATLAB's words: a missing field -- a script that set only
    the checkbox; MATLAB fails on it (``Reference to non-existent field``) after it has made the
    new group -- and a struct without sourceROI or targetROI (MATLAB: 'Passed in params structure
    is not valid', then an error) raise a ValueError naming the field, before anything is
    written."""
    if "projectOutMeanVectorParams" not in params:
        raise ValueError(
            "(concatTSeries) params.projectOutMeanVector is set but params has no field "
            "projectOutMeanVectorParams: the source and target ROIs of the projection, e.g. "
            "MatStruct(sourceROI=cell_row(['lV1']), targetROI=None) -- None for the whole scan; "
            "projectOutMeanVectorParams' defaults, the whole scan for both: "
            "project_out_mean_vector_params(v, default_params=True). Nothing was written")
    pomv = params.projectOutMeanVectorParams
    if isinstance(pomv, (MatStruct, dict)):
        missing = [f for f in ("sourceROI", "targetROI") if f not in pomv]
        if missing:
            raise ValueError(
                f"(concatTSeries) params.projectOutMeanVectorParams has no field "
                f"{' and no field '.join(missing)} (it needs sourceROI and targetROI: None for "
                "the whole scan, or a cell of ROI names). Nothing was written")
    return pomv


def _scan_list(params) -> list:
    return [int(s) for s in np.ravel(np.asarray(params.scanList, dtype=float))]


def _check_projection_rois(v, params, group_num, matlab):
    """Every scan's source and target ROIs have voxels where the projection will take them
    (the warp base scan for a warped concatenation; ``matlab``: each scan's own grid)."""
    if not _flag(params, "projectOutMeanVector"):
        return
    pomv = _projection_params(params)
    if not isinstance(pomv, (MatStruct, dict)):
        # projectOutMeanVector(view, pomv, [], data): pomv is the source, the whole scan the target
        pomv = MatStruct(sourceROI=pomv, targetROI=None)
    scans = _scan_list(params)
    if _flag(params, "warp") and not matlab:
        scans = [int(np.ravel(params.warpBaseScan)[0])]
    for s in dict.fromkeys(scans):
        check_rois(v, pomv, s, group_num)


def _concat(v, view_base, view_concat, params, group_num, progress, matlab=False, *,
            new_group=None):
    # the concatenation group as it is before the new scan: newScan and updateScan replace its
    # scanParams/auxParams (they do not modify them), so these can be put back; and the files its
    # TSeries folder holds now, which a rollback never deletes
    concat_group = int(view_get(view_concat, "currentGroup"))
    g0 = mlr.groups[concat_group - 1]
    tdir = view_get(view_concat, "tseriesdir")
    existed = set(os.listdir(tdir)) if os.path.isdir(tdir) else set()
    before = (g0.get("scanParams"), g0.get("auxParams"), int(view_get(view_concat, "nScans")),
              existed, str(g0.name))
    stamp = mlr.session_stamp
    try:
        done = _concat_scans(v, view_base, view_concat, params, group_num, progress, matlab)
    except SessionChangedError:
        _forget_new_scan(view_concat, concat_group, before, new_group=new_group)
        raise
    except BaseException:
        # not in MATLAB, which leaves the scan as far as it got (matlab=True leaves it too)
        if not matlab:
            _forget_new_scan(view_concat, concat_group, before, error=True,
                             resave=mlr.session_stamp is not stamp, new_group=new_group)
        raise
    if done is not None:
        # projectionAnal once the concatenation is complete (its concatInfo saved): a failure
        # here leaves the concatenation as it is
        _projection_analysis(v, view_concat, *done)


def _forget_new_scan(view_concat, concat_group, before, *, error=False, resave=False,
                     new_group=None):
    """Not in MATLAB. The concatenation stopped after it had begun writing -- saving
    mrSession.mat was declined (another program changed it; core/mlr.py), or (``error``) any
    other exception: the projection's, a full disk, a MemoryError on a large run --: the new
    scan, in memory without its concatInfo and possibly with only some of the runs, which a later
    save would keep and event-related or GLM analyses would take for one run, is taken out of the
    group again (the analyses of the views on the group reconciled, their current scan moved
    back); the files this command wrote (the time series, the concatInfo file) are deleted --
    never a file the TSeries folder held before the command --; ``resave``: mrSession.mat had
    been saved with the new scan, so it is saved again without it.

    ``new_group`` (the user's decision of 2026-11-30 -- MATLAB, and the port before, kept it):
    the group this command made for the concatenation, ``(name, folder, made the folder, made
    its TSeries folder)``, holding no scan again, is taken out too (core/viewset_session.py
    remove_group: the views on it move to another group). After an error mrSession.mat, which
    newGroup saved with the group, is saved again without it, and then the folders this command
    made are removed if they are empty (os.rmdir: never a file, never a folder that was there);
    after a declined save the group leaves memory only -- the session file is the other
    program's now -- and its folders stay."""
    scan_params, aux_params, n_before, existed, gname = before
    n_groups = len(mlr.groups) if mlr.groups is not None else 0
    g = mlr.groups[concat_group - 1] if concat_group <= n_groups else None
    problems = []
    if g is None or str(g.get("name")) != gname:
        # (not reachable while busy windows refuse Delete Group: never touch another group)
        mlr.warn(f"(concatTSeries) the group {gname} changed during the command: its unfinished "
                 "scan was not taken out; delete it with Edit > Scan > Delete Scan")
        return
    added = [str(sp.get("fileName")) for sp in as_list(g.get("scanParams"))[n_before:]]
    g.scanParams = scan_params
    g.auxParams = aux_params
    if added:
        from ..core.viewset_analysis import reconcile_analyses
        try:
            reconcile_analyses(view_concat)
        except Exception as e:  # noqa: BLE001 (the command's own error is the one raised)
            problems.append(f"the analyses of the views on the group were not reconciled ({e})")
    tdir = view_get(view_concat, "tseriesdir")
    deleted = []
    for name in added:
        path = os.path.join(tdir, name)
        _, hdr, img = nifti.nifti_paths(path)
        for f in dict.fromkeys((hdr, img, os.path.splitext(path)[0] + ".mat")):
            if os.path.basename(f) in existed or not os.path.lexists(f):
                continue
            try:
                os.remove(f)
                deleted.append(os.path.basename(f))
            except OSError as e:
                problems.append(f"{f} was not deleted ({e})")
    for w in mlr.live_views():
        if view_get(w, "currentGroup") == concat_group:
            if view_get(w, "curScan") > n_before:
                view_set(w, "curScan", n_before)
            mlr.gui_set(w, "nScans", n_before)
    scan_in_file = resave                       # (the unfinished scan was saved in mrSession.mat)
    group_gone = None
    if new_group is not None and n_before == 0 and is_empty(g.get("scanParams")) \
            and gname == new_group[0]:
        group_gone, problems_group = _forget_new_group(view_concat, concat_group, new_group,
                                                       remove_folders=False)
        problems += problems_group
        if error and group_gone is not None:
            resave = True                       # (newGroup saved the group)
    saved = False
    if resave:
        try:
            save_session()
            saved = True
        except Exception as e:  # noqa: BLE001
            listed = [x for x, there in (("the unfinished scan", scan_in_file and added),
                                         (f"the group {group_gone}", group_gone is not None))
                      if there]
            if isinstance(e, SessionChangedError):
                text = "mrSession.mat was changed by another program and not saved again"
            else:
                text = f"mrSession.mat was not saved again ({e})"
            if listed:
                text += f": it lists {' and '.join(listed)} until the session is saved"
            problems.append(text)
    if saved and group_gone is not None:
        problems += _remove_made_folders(new_group)
    if added or problems or group_gone is not None:
        files = f" ({', '.join(deleted)} deleted)" if deleted else ""
        done = []
        if added:
            done.append(f"its unfinished scan was taken out again{files}" if error else
                        f"the unfinished concatenation was taken out again{files}")
        if group_gone is not None:
            done.append(f"the group {group_gone} it had made was "
                        + ("removed again" if error else "taken out again"))
        if error:
            msg = "(concatTSeries) Concatenate stopped with an error" + (
                ", so " + " and ".join(done) if done else "")
            if saved:
                msg += "; mrSession.mat saved without " + ("them" if len(done) == 2 else "it")
        else:
            msg = "(concatTSeries) mrSession.mat could not be saved" + (
                ", so " + " and ".join(done) if done else "")
        mlr.warn(msg + "".join(f"; {p}" for p in problems))


def _forget_new_group(view_concat, concat_group, new_group, *, remove_folders=True):
    """The group this command made, holding no scan, out of MLR.groups (not saved here;
    remove_group without MATLAB's round trip of every view through the last group) and --
    ``remove_folders`` -- the folders this command made removed if they are empty. Returns
    ``(the group's name or None, problems)``."""
    from ..core.viewset_session import remove_group
    name = new_group[0]
    try:
        remove_group(view_concat, concat_group, save=False, matlab_fill=False)
    except Exception as e:  # noqa: BLE001 (the command's own error is the one raised)
        return None, [f"the group {name} it had made was not taken out again ({e})"]
    return name, (_remove_made_folders(new_group) if remove_folders else [])


def _remove_made_folders(new_group) -> list:
    """The folders of ``new_group`` that this command made, removed where they are empty (the
    TSeries folder, then the group's): os.rmdir, so never a file and never a folder that was
    there before. Returns the problems, for the warning."""
    _name, gdir, made_dir, made_tseries = new_group
    problems = []
    for d, made in ((os.path.join(gdir, "TSeries"), made_tseries), (gdir, made_dir)):
        if made and os.path.isdir(d) and not os.path.islink(d):
            try:
                os.rmdir(d)                         # only an empty folder
            except OSError as e:
                problems.append(f"the folder {d} was left ({e.strerror})")
    return problems


def _concat_scans(v, view_base, view_concat, params, group_num, progress, matlab=False):
    """The scans concatenated and concatInfo saved. Returns (save_scan, overlays, projections)
    for projectionAnal, or None without the projection."""
    scans = [int(s) for s in np.ravel(params.scanList)]
    warp = bool(params.get("warp"))
    base_scan = int(np.ravel(params.warpBaseScan)[0]) if warp else scans[0]
    project = _flag(params, "projectOutMeanVector")
    pomv = _projection_params(params) if project else None
    projection_concat = []
    tr = view_get(view_base, "framePeriod", base_scan)
    voxel = np.ravel(view_get(view_base, "scanvoxelsize", base_scan))
    dims = [int(x) for x in np.ravel(view_get(view_base, "scandims", base_scan))[:3]]
    sform = view_get(view_base, "scanSform", base_scan)
    vol2mag = view_get(view_base, "scanVol2mag", base_scan)
    vol2tal = view_get(view_base, "scanVol2tal", base_scan)
    for s in scans:
        if view_get(view_base, "framePeriod", s) != tr:
            mlr.warn(f"concatTSeries: These scans have different TR. ({view_get(view_base, 'framePeriod', s):0.4f} vs {tr:0.4f})")
        vs = np.ravel(view_get(view_base, "scanvoxelsize", s))
        if not np.array_equal(np.round(vs * 1e5) / 1e5, np.round(voxel * 1e5) / 1e5):
            mlr.disp(f"(concatTSeries) Scans have different voxel sizes {s}:{vs}~={voxel}")
        if [int(x) for x in np.ravel(view_get(view_base, "scandims", s))[:3]] != dims:
            if warp:
                mlr.disp("(concatTSeries) Scans have different dimensions.")
            else:
                raise RuntimeError("(concatTSeries) Must choose warp in order to concat scans with different sizes.")
        if not warp and not np.array_equal(np.asarray(view_get(view_base, "scanSform", s)), np.asarray(sform)):
            mlr.warn(f"(concatTSeries) Sform for scan {params.groupName}:{s} does not match {params.groupName}:{base_scan}. "
                     "Usually you should select warp so that the scans are warped to the base scan.")
        if not warp and (not np.array_equal(view_get(view_base, "scanVol2mag", s), vol2mag)
                         or not np.array_equal(view_get(view_base, "scanVol2tal", s), vol2tal)):
            mlr.warn(f"(concatTSeries) The scanVol2mag/scanVol2tal for scan {params.groupName}:{s} does not match "
                     f"{params.groupName}:{base_scan}. Usually you should select warp.")
    mlr.disp(f"(concatTSeries) FramePeriod for scan is: {tr:0.2f}")

    info = MatStruct()
    which_scan, which_volume, run_trans = [], [], []
    filenames, paths, junks, hipass = [], [], [], []
    total_junked = []
    hdr0 = None
    save_scan = None
    swap_xy = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
    notch_param = int(params.get("notchFilterForTSense") or 0)
    for iscan, scan in enumerate(scans, start=1):
        view_set(view_base, "curScan", scan)
        mlr.disp(f"\n(concatTSeries) Loading scan {scan} from {view_get(view_base, 'groupName')}\n")
        sdims = [int(x) for x in np.ravel(view_get(view_base, "scandims", scan))[:3]]
        ts = np.asarray(load_tseries(view_base, scan)).reshape(*sdims, -1)
        junk = int(view_get(view_base, "junkframes", scan))
        nfr = int(view_get(view_base, "nFrames", scan))
        ts = ts[:, :, :, junk:junk + nfr]
        tj = np.ravel(view_get(view_base, "totalJunkedFrames", scan))
        if tj.size and tj.sum() != 0:
            mlr.disp(f"(concatTSeries) This scan has multiple total junked frames [{tj}] -- it looks like an average "
                     f"or a concat. Using a junk frame count of {np.median(tj):g}")
        total_junked.append(junk + (float(np.median(tj)) if tj.size else 0.0))
        data = ts
        warped = False
        if warp:
            s2s = np.asarray(view_get(view_base, "scan2scan", base_scan, group_num, scan, group_num), dtype=float)
            if not np.array_equal(s2s, np.eye(4)):
                M = swap_xy @ s2s @ swap_xy
                mlr.disp(f"Transforming {params.groupName}:{scan} to match {params.groupName}:{base_scan}")
                # Fortran order, as the scans are read: each frame one block, and the whole the
                # voxels x frames matrix projectOutMeanVector reshapes it into without a copy
                data = np.empty(dims + [nfr], order="F")
                # decided once per scan (registration.warp_series_method): 'spline' with a NaN or
                # Inf in any frame is 'linear' for every frame, said once
                interp_scan = warp_series_method(ts, params.warpInterpMethod)
                for f in range(nfr):
                    data[:, :, :, f] = warp_affine3(ts[:, :, :, f], M, np.nan, 0, interp_scan, dims)
                warped = True
        del ts                                 # (the series as read: once warped, not needed)
        ftype = str(params.filterType).lower()
        flt = None
        d_dims = dims + [nfr]
        if ftype == "detrend and highpass":
            flt = hipass_filter(nfr, tr, float(params.filterCutoff), notch=notch_param)
            for k in range(d_dims[2]):
                sl = data[:, :, k, :].reshape(-1, nfr, order="F")
                data[:, :, k, :] = apply_hipass(sl, flt).reshape(d_dims[0], d_dims[1], nfr, order="F")
            progress("Filtering", 1.0)
        elif ftype == "detrend only":
            flat = data.reshape(-1, nfr, order="F")
            data = event_related_detrend(flat.T).T.reshape(d_dims, order="F")
        elif ftype != "none":
            mlr.disp(f"(concatTSeries) Unknown filterType; {params.filterType}, not applying any filtering")
        if project:
            # concatTSeries.m:325-336: the projection, after the filtering, before the percent
            # signal. MATLAB passes its view, set to this scan (concatTSeries.m:230, 235), so the
            # ROIs' voxels, the frames and concatInfo are this scan's; fixed: a warped scan's data
            # are in the warp base scan's grid, so its voxels are the base scan's, and a scan
            # that is itself a concatenation is one run here, as it was filtered as one. A source
            # mean with a NaN or a zero norm raises (SourceMeanError) before this run is written
            name = (f"scan {params.groupName}:{scan}"
                    + (f" warped onto scan {base_scan}" if warped else "")
                    + f" (run {iscan} of the new concatenation)")
            if matlab:
                roi, data = project_out_mean_vector(v, pomv, None, data, scan=scan, group=group_num,
                                                    data_name=name, matlab=True)
            else:
                roi, data = project_out_mean_vector(v, pomv, None, data,
                                                    scan=base_scan if warp else scan,
                                                    group=group_num, concat_info=None, n_frames=nfr,
                                                    data_name=name)
            dp = MatStruct()
            dp.sourceName = roi.sourceName
            dp.sourceMeanVector = roi.sourceMeanVector
            dp.r = roi.r
            dp.reconProjectionMagnitude = roi.reconProjectionMagnitude
            dp.linearCoords = roi.linearCoords
            projection_concat.append(dp)
            del roi
        if params.percentSignal:
            mean = data.mean(axis=3)
            mean[mean == 0] = np.nan
            with np.errstate(invalid="ignore", divide="ignore"):
                if data.flags.writeable:
                    np.divide(data, mean[:, :, :, None], out=data)      # (in place: a run less)
                else:
                    data = data / mean[:, :, :, None]
        path, filename = os.path.split(view_get(view_base, "tseriesPath", scan))
        filename = os.path.splitext(filename)[0]
        base_group = view_get(view_base, "groupName")
        if iscan == 1:
            sp = MatStruct()
            sp.fileName = None
            sp.junkFrames = 0.0
            sp.nFrames = float(nfr)
            sp.description = params.description
            sp.originalFileName = cell_row([filename])
            sp.originalGroupName = cell_row([base_group])
            sp.totalJunkedFrames = np.array([total_junked], dtype=float)
            sp.vol2mag = vol2mag
            sp.vol2tal = vol2tal
            hdr0 = read_nifti_header(view_get(view_base, "tseriesPath", base_scan))
            hdr0.datatype = 16.0
            if warp:
                hdr0.sform44 = view_get(view_base, "scanSform", base_scan, group_num)
                hdr0.sform_code = view_get(view_base, "scanSformCode", base_scan, group_num)
            _, tname = save_new_tseries(view_concat, data, sp, hdr0)
            save_scan = int(view_get(view_concat, "nScans"))
        else:
            old = copy.deepcopy(view_get(view_concat, "scanParams", save_scan))
            old.originalFileName = cell_row(list(np.ravel(old.originalFileName)) + [filename])
            old.originalGroupName = cell_row(list(np.ravel(old.originalGroupName)) + [base_group])
            old.totalJunkedFrames = np.array([total_junked], dtype=float)
            append_tseries(view_concat, data, save_scan, old)
        filenames.append(filename)
        paths.append(path)
        junks.append(float(junk))
        which_scan += [iscan] * nfr
        which_volume += list(range(1, nfr + 1))
        if flt is not None:
            hipass.append(flt.reshape(1, -1))
        total = len(which_volume)
        run_trans.append([total - nfr + 1, total])
        progress("Concatenating tSeries", iscan / len(scans))
    n = len(scans)
    info.n = float(n)
    info.whichScan = np.array([which_scan], dtype=float)
    info.whichVolume = np.array([which_volume], dtype=float)
    info.nifti = MatStructArray([hdr0.copy() for _ in range(n)], hdr0.fieldnames, (1, n))
    info.filename = cell_row(filenames)
    info.path = cell_row(paths)
    info.junkFrames = np.array([junks])
    if hipass:
        info.hipassfilter = cell_row(hipass)
    info.filterType = params.filterType
    if projection_concat:
        # concatTSeries.m:422-426: the source's name and mean vector of each run (one unit row)
        info.projection = cell_row([MatStruct(sourceName=dp.sourceName,
                                              sourceMeanVector=dp.sourceMeanVector)
                                    for dp in projection_concat])
    info.runTransition = np.array(run_trans, dtype=float)
    # the projection's overlays first: MATLAB fails there (a scan that is itself a
    # concatenation, matlab=True) before it saves concatInfo
    overlays = _projection_overlays(view_concat, save_scan, projection_concat) if project else None
    tdir = view_get(view_concat, "tseriesdir")
    matfile.savemat(os.path.join(tdir, os.path.splitext(tname)[0] + ".mat"),
                    {"evalstr": "view = newView; view = concatTSeries(view,params);", "params": params,
                     "concatInfo": info})
    return (save_scan, overlays, projection_concat) if project else None


def _projection_overlays(view_concat, save_scan, projection_concat):
    """concatTSeries.m:441-461: an overlay per run of the concatenation -- each target voxel's r,
    0 elsewhere -- named r1..rN, and their mean, mean_r; for a single run one overlay, r. The
    runs' projections lose their r (it is in the overlays). Returns (maps, names). A run whose r
    has a column per run of its own (MATLAB's projection of a scan that is a concatenation)
    fails as MATLAB's ``overlay{i}(linearCoords) = r``."""
    dims = [int(x) for x in np.ravel(view_get(view_concat, "scanDims", save_scan))[:3]]
    n = len(projection_concat)
    mean_overlay = np.zeros(dims)
    maps, names = [], []
    for i, dp in enumerate(projection_concat, start=1):
        o = np.zeros(dims)
        r = np.asarray(dp.r, dtype=float)
        if not is_empty(dp.linearCoords):
            lin = np.ravel(np.asarray(dp.linearCoords, dtype=float)).astype(np.int64)
            if r.size != lin.size:
                raise ValueError("(concatTSeries) Unable to perform assignment because the left and "
                                 "right sides have a different number of elements (run "
                                 f"{i}: {lin.size} voxels, {r.size} values of r)")
            o[np.unravel_index(lin - 1, dims, order="F")] = np.ravel(r, order="F")
        maps.append(o)
        mean_overlay = mean_overlay + o / n
        names.append(f"r{i}")
        dp.rmfield("r")
    if n > 1:
        maps.append(mean_overlay)
        names.append("mean_r")
    else:
        names[0] = "r"
    return maps, names


def _projection_analysis(v, view_concat, save_scan, overlays, projection_concat):
    """concatTSeries.m:463-476: projectionAnal saved in the concatenation group (mrDispOverlay
    in the concatenation's own view), then, if the view has a projectionAnal loaded in that
    group, that one deleted and the saved one loaded in its place."""
    from ..io.session import load_analysis_file
    from .dispoverlay import mr_disp_overlay
    maps, names = overlays
    cmap = np.vstack([np.flipud(np.fliplr(hot(128))), hot(128)])
    concat_group = int(view_get(view_concat, "curGroup"))
    # (MATLAB passes 'colormapType','normal' and later 'colormapType=setRangeToMaxAroundZero':
    # evalargs keeps the last)
    mr_disp_overlay(maps, save_scan, concat_group, view_concat, overlayNames=names,
                    saveName=PROJECTION_ANALYSIS, analName=PROJECTION_ANALYSIS, range=[-1, 1],
                    clip=[0.1, -0.1], cmap=cmap, colormapType="setRangeToMaxAroundZero",
                    d=cell_row(projection_concat), interrogator="projectOutMeanVectorPlot")
    cur = view_get(v, "curGroup")
    view_set(v, "curGroup", concat_group)
    loaded = view_get(v, "analysisNames") or []
    if PROJECTION_ANALYSIS in loaded:
        mlr.disp("(concatTSeries) Projection anal is loaded in projection group. Reloading with "
                 "current analysis")
        view_set(v, "deleteAnalysis", [i + 1 for i, a in enumerate(loaded)
                                       if a == PROJECTION_ANALYSIS])
        # loadAnalysis(view, 'projectionAnal/projectionAnal.mat'), relative to the group's folder
        path = os.path.join(view_get(v, "dataDir"), PROJECTION_ANALYSIS,
                            PROJECTION_ANALYSIS + ".mat")
        try:
            view_set(v, "newAnalysis", load_analysis_file(path))
        except FileNotFoundError:
            mlr.warn(f"Analysis {path} not found.")
    if not is_empty(cur):
        view_set(v, "curGroup", cur)
