"""Concatenate Time Series (``Analysis/ConcatTSeries/concatTSeries.m``).

Concatenates the selected scans of a group into one new scan of the 'Concatenation' group. Each scan
loses its junk frames, can be warped to a base scan, is detrended and highpass filtered (or just
detrended) and optionally converted to percent signal (divided by its mean). ``concatInfo`` (scan and
volume of every frame, run transitions, filters) is saved next to the new time series. Not ported:
'project out mean vector' (needs ROI selection) -- the tSense notch filter is supported when asked
for explicitly (``notchFilterForTSense`` in the params)."""

from __future__ import annotations

import copy
import os

import numpy as np

from ..core.mlr import SessionChangedError, check_session_file, mlr
from ..core.mrinit import put_on_top_of_list
from ..core.prefs import get_pref
from ..core.view import delete_view, new_view, view_get, view_set
from ..io import matfile
from ..io import nifti
from ..io.matfile import MatStruct, MatStructArray, as_list, is_empty
from ..io.mlrimage import read_nifti_header
from ..io.tseries import append_tseries, load_tseries, save_new_tseries
from ..mlab import cell_row
from ..roi.commands import select_in_list
from .reconcile import default_reconcile_params
from .registration import warp_affine3
from .signalproc import apply_hipass, event_related_detrend, hipass_filter

__all__ = ["concat_tseries", "concat_params_info", "concat_reconcile_params", "FILTER_TYPES"]

FILTER_TYPES = ["Detrend and highpass", "Detrend only", "None"]
_ALL_INTERP = ["nearest", "linear", "spline", "cubic"]


def _scan_names(v, group_num, n):
    return [f"{i}:{view_get(v, 'description', i, group_num)} ({view_get(v, 'tSeriesFile', i, group_num)})"
            for i in range(1, n + 1)]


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
    return info, defaults, need


def concat_reconcile_params(group_name, params):
    """concatTSeriesReconcileParams / mrParamsReconcile: match the scan list to the group's scans via the
    time series file names (``tseriesFile`` is added the first time)."""
    return default_reconcile_params(group_name, params)[0]


def _ask_params(v, scan_list, default_params):
    info, defaults, need = concat_params_info(v)
    p = dict(defaults) if default_params else mlr.params_dialog("Concatenate time series", info, defaults, modal=True)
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
        chosen = select_in_list("Select Scans", _scan_names(v, gnum, n), list(range(1, n + 1)))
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
            w = mlr.params_dialog("Warp base scan", [["warpBaseScan", names, "type=popupmenu",
                                                      "The scan that will be used as the base scan to warp all the other scans to"]],
                                  {"warpBaseScan": names[0]}, modal=True)
            if w is None:
                return None
            params.warpBaseScan = float(names.index(w["warpBaseScan"]) + 1)
    params.projectOutMeanVector = 0
    return concat_reconcile_params(params.groupName, params)


def concat_tseries(v, params=None, *, just_get_params=False, default_params=False, scan_list=None, progress=None):
    """``[view params] = concatTSeries(view, params, 'justGetParams', 'defaultParams', 'scanList')``.
    Returns the params (None if cancelled)."""
    progress = progress or mlr.progress
    if params is None:
        params = _ask_params(v, scan_list, default_params)
    else:
        params = concat_reconcile_params(params.groupName, params)
    if params is None:
        return None
    if just_get_params:
        return params
    if "projectOutMeanVector" in params and params.projectOutMeanVector:
        raise NotImplementedError("(concatTSeries) 'project out mean vector' is not ported")
    # not in MATLAB: if mrSession.mat was changed by another program, ask now, before anything is
    # computed or written, rather than when the new scan is saved (core/mlr.py)
    check_session_file("Concatenate time series")
    view_base = new_view()
    try:
        group_num = view_get(view_base, "groupNum", params.groupName)
        if not group_num:
            raise RuntimeError(f"concatTSeries: {params.groupName} does not exist.")
        view_set(view_base, "currentGroup", group_num)
        view_concat = new_view()
        try:
            concat_num = view_get(view_concat, "groupNum", params.newGroupName)
            if is_empty(concat_num):
                view_set(v, "newGroup", params.newGroupName)
                concat_num = view_get(view_concat, "groupNum", params.newGroupName)
            view_set(view_concat, "currentGroup", concat_num)
            _concat(v, view_base, view_concat, params, group_num, progress)
        finally:
            delete_view(view_concat)
    finally:
        delete_view(view_base)
    return params


def _concat(v, view_base, view_concat, params, group_num, progress):
    # the concatenation group as it is before the new scan: newScan and updateScan replace its
    # scanParams/auxParams (they do not modify them), so these can be put back
    concat_group = int(view_get(view_concat, "currentGroup"))
    g0 = mlr.groups[concat_group - 1]
    before = (g0.get("scanParams"), g0.get("auxParams"), int(view_get(view_concat, "nScans")))
    try:
        _concat_scans(v, view_base, view_concat, params, group_num, progress)
    except SessionChangedError:
        _forget_new_scan(view_concat, concat_group, before)
        raise


def _forget_new_scan(view_concat, concat_group, before):
    """Not in MATLAB. Saving mrSession.mat was declined while the scans were being concatenated
    (another program changed it; core/mlr.py): the new scan -- in memory without its concatInfo,
    possibly with only some of the runs, which a later save would keep and event-related or GLM
    analyses would take for one run -- is taken out of memory again and its file deleted."""
    scan_params, aux_params, n_before = before
    g = mlr.groups[concat_group - 1]
    added = [str(sp.get("fileName")) for sp in as_list(g.get("scanParams"))[n_before:]]
    g.scanParams = scan_params
    g.auxParams = aux_params
    tdir = view_get(view_concat, "tseriesdir")
    for name in added:
        _, hdr, img = nifti.nifti_paths(os.path.join(tdir, name))
        for f in {hdr, img}:
            try:
                os.remove(f)
            except OSError:
                pass
    for w in mlr.live_views():
        if view_get(w, "currentGroup") == concat_group:
            if view_get(w, "curScan") > n_before:
                view_set(w, "curScan", n_before)
            mlr.gui_set(w, "nScans", n_before)
    if added:
        mlr.warn("(concatTSeries) mrSession.mat could not be saved, so the unfinished "
                 f"concatenation was taken out again ({', '.join(added)} deleted)")


def _concat_scans(v, view_base, view_concat, params, group_num, progress):
    scans = [int(s) for s in np.ravel(params.scanList)]
    warp = bool(params.get("warp"))
    base_scan = int(np.ravel(params.warpBaseScan)[0]) if warp else scans[0]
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
        if warp:
            s2s = np.asarray(view_get(view_base, "scan2scan", base_scan, group_num, scan, group_num), dtype=float)
            if not np.array_equal(s2s, np.eye(4)):
                M = swap_xy @ s2s @ swap_xy
                mlr.disp(f"Transforming {params.groupName}:{scan} to match {params.groupName}:{base_scan}")
                data = np.empty(dims + [nfr])
                for f in range(nfr):
                    data[:, :, :, f] = warp_affine3(ts[:, :, :, f], M, np.nan, 0, params.warpInterpMethod, dims)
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
        if params.percentSignal:
            mean = data.mean(axis=3)
            mean[mean == 0] = np.nan
            with np.errstate(invalid="ignore", divide="ignore"):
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
    info.runTransition = np.array(run_trans, dtype=float)
    tdir = view_get(view_concat, "tseriesdir")
    matfile.savemat(os.path.join(tdir, os.path.splitext(tname)[0] + ".mat"),
                    {"evalstr": "view = newView; view = concatTSeries(view,params);", "params": params,
                     "concatInfo": info})
