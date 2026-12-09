"""Average Time Series (``Analysis/AverageTSeries/averageTSeries.m`` + reconcile + dialog).

Averages the selected scans of a group (after dropping junk frames, optionally circularly shifting
and/or reversing each scan in time, and warping scans to the base scan's space when their
transforms differ) into a new scan of the 'Averages' group."""

from __future__ import annotations

import numpy as np

from ..core.mlr import SessionChangedError, check_session_file, mlr
from ..core.view import delete_view, new_view, to_cell, view_get, view_set
from ..io import matfile
from ..io.matfile import MatStruct, is_empty
from ..io.mlrimage import read_nifti_header
from ..io.tseries import load_tseries, save_new_tseries
from ..mlab import as_row, cell_row
from .registration import warp_affine3, warp_series_method

__all__ = ["average_tseries", "average_reconcile_params", "num2str_row", "INTERP_METHODS",
           "added_scan_file", "warp_methods", "average_dialog", "bad_shifts", "shifts_message"]

#: the entries of averageTSeriesGUI's (and motionCompGUImrParams') interpolation popup
INTERP_METHODS = ["nearest", "linear", "cubic", "spline"]


def warp_methods():
    """The interpolation methods of :data:`INTERP_METHODS` that ``warp_affine3`` can do now (a
    method it does not port raises ``NotImplementedError``: probed on a small volume), in the
    popup's order -- so that a dialog never offers a method the run would refuse."""
    probe, eye = np.zeros((4, 4, 4)), np.eye(4)
    out = []
    for m in INTERP_METHODS:
        try:
            warp_affine3(probe, eye, np.nan, 0, m)
        except NotImplementedError:
            continue
        except Exception:  # noqa: BLE001  (any other trouble is not 'not ported')
            pass
        out.append(m)
    return out


def num2str_row(values) -> str:
    """MATLAB ``num2str`` of an integer row: columns separated by two spaces ("1  2  10")."""
    vals = [int(x) for x in np.ravel(values)]
    if not vals:
        return ""
    w = max(len(str(abs(x))) + (1 if x < 0 else 0) for x in vals) + 2
    return "".join(f"{x:{w}d}" for x in vals).strip()


def _tseries_files(group_num):
    n = int(view_get(None, "nscans", group_num))
    return [view_get(None, "tseriesFile", s, group_num) for s in range(1, n + 1)], n


def average_reconcile_params(group_name, params=None, scan_list=None):
    """``newparams = averageTSeriesReconcileParams(groupName, params, 'scanList', ...)``."""
    group_num = view_get(None, "groupNum", group_name)
    files, n = _tseries_files(group_num)
    p = MatStruct()
    if params is None:
        scans = list(range(1, n + 1)) if scan_list is None else [int(s) for s in scan_list]
        p.scanList = as_row(scans)
        p.shiftList = np.zeros((1, len(scans)))
        p.reverseList = np.zeros((1, len(scans)))
        p.tseriesfiles = cell_row([files[s - 1] for s in scans])
        p.baseScan = 1.0
        p.groupName = group_name
        p.aveGroupName = "Averages"
        p.interpMethod = "nearest"
        p.description = f"Average from {group_name} of scans: {num2str_row(scans)}"
        p.fileName = None
        return p
    tsf = params.tseriesfiles
    tsf = files if (isinstance(tsf, str) and tsf == "any") else [str(x) for x in np.ravel(tsf, order="F")]
    scans, match = [], []
    for s in np.ravel(params.scanList).astype(int):
        if 1 <= s <= n and files[s - 1] in tsf:
            scans.append(int(s))
            match.append(tsf.index(files[s - 1]))
    shift, rev = np.ravel(params.shiftList), np.ravel(params.reverseList)
    p.scanList = as_row(scans)
    p.shiftList = as_row([shift[m] for m in match])
    p.reverseList = as_row([rev[m] for m in match])
    p.tseriesfiles = cell_row([tsf[m] for m in match])
    p.baseScan = float(np.ravel(params.baseScan)[0])
    p.groupName = group_name
    p.aveGroupName = params.aveGroupName
    p.interpMethod = params.interpMethod
    desc = params.get("description")
    if is_empty(desc) or desc == f"Average from {group_name} of scans: {num2str_row(range(1, n + 1))}":
        p.description = f"Average from {group_name} of scans: {num2str_row(scans)}"
    else:
        p.description = desc
    p.fileName = None
    return p


def _parse_ints(text, what):
    from .averagegui import TYPESET_MINUS
    text = str(text).replace(TYPESET_MINUS, "-")       # (a pasted typeset minus, as _str2double)
    try:
        return [float(t) for t in text.replace(",", " ").replace("[", " ").replace("]", " ").split()]
    except ValueError:
        raise ValueError(f"{what}: numbers expected")


def bad_shifts(shift_list) -> list:
    """The entries of ``shift_list`` that are no whole number of frames (fractions, NaN, Inf):
    circshift refuses them in MATLAB, and a shift by part of a frame does not exist -- the port
    refuses them before anything is made (docs/differences.md)."""
    return [float(x) for x in np.ravel(np.asarray(shift_list, dtype=float))
            if not (np.isfinite(x) and float(x) == np.round(x))]


def shifts_message(bad) -> str:
    """The refusal of :func:`bad_shifts`' entries."""
    return ("(averageTSeries) shiftList: %s %s no whole number of frames (a scan is shifted by "
            "whole frames, as MATLAB's circshift requires)"
            % (", ".join("%g" % b for b in bad), "is" if len(bad) == 1 else "are"))


def average_dialog(group_name, params):
    """The parameter dialog (``averageTSeriesGUI``): returns reconciled params or None.

    With a window (``mlr.ui.average_gui``, gui/dialogs.py QtUI) MATLAB's own figure: its
    controls and per-scan settings, analysis/averagegui.py. Without one -- scripts, tests --
    the generic dialog below (typed lists), which without a GUI answers its defaults."""
    gui = getattr(mlr.ui, "average_gui", None)
    if gui is not None:
        from .averagegui import AverageGuiModel
        model = AverageGuiModel(group_name, params)
        if not gui(model):
            model.cancel()
        return model.params()
    group_num = view_get(None, "groupNum", group_name)
    n = int(view_get(None, "nscans", group_num))
    names = list(view_get(None, "groupNames") or [])
    descs = "; ".join(f"{s}: {view_get(None, 'description', s, group_num)}" for s in range(1, n + 1))
    info = [["scanList", num2str_row(params.scanList), "type=string", f"Scans to average. {descs}"],
            ["shiftList", num2str_row(params.shiftList), "type=string",
             "Circular shift (in volumes) of each scan, one number per scan of the list"],
            ["reverseList", num2str_row(params.reverseList), "type=string",
             "1 to reverse a scan in time, 0 not to, one number per scan of the list"],
            ["baseScan", float(np.ravel(params.baseScan)[0]), "round=1", f"minmax=[1 {n}]",
             "Scan that the others are warped to"],
            ["aveGroupName", params.aveGroupName, "type=string",
             "Group the average is put into (created if needed). Existing groups: " + ", ".join(names)],
            ["interpMethod", [params.interpMethod] + [m for m in warp_methods() if m != params.interpMethod],
             "type=popupmenu", "Interpolation used when scans are warped to the base scan"],
            ["description", params.description, "type=string", "Description of the new scan"]]
    defaults = {k: e[1] if not isinstance(e[1], list) else e[1][0] for k, e in ((e[0], e) for e in info)}
    out = mlr.params_dialog("Average time series", info, defaults, modal=True)
    if out is None:
        return None
    scans = _parse_ints(out["scanList"], "scanList")
    shift = _parse_ints(out["shiftList"], "shiftList")
    rev = _parse_ints(out["reverseList"], "reverseList")
    if not (len(scans) == len(shift) == len(rev)):
        mlr.warn("(averageTSeries) scanList, shiftList and reverseList must have the same number of entries")
        return None
    bad = [s for s in scans if s != int(s) or not 1 <= int(s) <= n]
    if bad:
        mlr.warn("(averageTSeries) scanList: %s not a scan of group %s (1 to %i)"
                 % (", ".join("%g" % s for s in bad), group_name, n))
        return None
    if bad_shifts(shift):
        mlr.warn(shifts_message(bad_shifts(shift)))
        return None
    q = MatStruct()
    q.scanList, q.shiftList, q.reverseList = as_row(scans), as_row(shift), as_row(rev)
    # (the listed scans' files, as averageTSeriesGUI's OK sets them -- params.tseriesfiles =
    # handles.tseriesfiles(scanList) --: the reconcile matches each scan to its entry of these
    # lists. 'any' would match it to its entry among all the group's scans, which MATLAB's
    # shiftList / reverseList then need one value per scan of the group for: the listed lists
    # indexed by scan number ran past their end -- averaging scans 3 and 4 raised IndexError)
    q.tseriesfiles = cell_row([view_get(None, "tseriesFile", int(s), group_num) for s in scans])
    q.baseScan = float(out["baseScan"])
    q.groupName = group_name
    q.aveGroupName = out["aveGroupName"].strip() or "Averages"
    q.interpMethod = out["interpMethod"]
    q.description = out["description"]
    q.fileName = None
    return average_reconcile_params(group_name, q)


def average_tseries(v, params=None, *, just_get_params=False, default_params=False, scan_list=None, progress=None):
    """``[view params] = averageTSeries(view, params, ...)``. Returns the params (None if cancelled)."""
    progress = progress or mlr.progress
    group_name = view_get(v, "groupName")
    if default_params:
        params = average_reconcile_params(group_name, None, scan_list)
    if params is None:
        params = average_dialog(group_name, average_reconcile_params(group_name, None, scan_list))
    else:
        params = average_reconcile_params(params.groupName, params)
    if params is None:
        mlr.disp("averageTSeries cancelled")
        return None
    if just_get_params:
        return params
    if np.size(params.scanList) == 0:
        # (MATLAB fails at scanList(1) -- the window's OK with no scan included)
        mlr.warn("(averageTSeries) No scans selected to average")
        return None
    # not in MATLAB, whose circshift refuses a shift that is no whole number: np.roll took int()
    # of it (-4.6 shifted by -4, without a word) -- refused here, before a group is made or
    # anything computed (docs/differences.md)
    if bad_shifts(params.shiftList):
        raise ValueError(shifts_message(bad_shifts(params.shiftList)))
    # not in MATLAB: if mrSession.mat was changed by another program, ask now, before anything is
    # computed or written, rather than when the new scan is saved (core/mlr.py)
    check_session_file("Average time series")
    scan_list = [int(s) for s in np.ravel(params.scanList)]
    shift_list, reverse_list = np.ravel(params.shiftList), np.ravel(params.reverseList)
    base_scan = int(np.ravel(params.baseScan)[0])
    group_name, ave_group_name = params.groupName, params.aveGroupName
    interp = params.interpMethod

    view_base = new_view(view_get(v, "viewType"))
    try:
        group_num = view_get(view_base, "groupNum", group_name)
        if not group_num:
            raise RuntimeError(f"averageTSeries: {group_name} does not exist.")
        view_set(view_base, "currentGroup", group_num)
        view_ave = new_view(view_get(v, "viewType"))
        try:
            ave_group_num = view_get(view_ave, "groupNum", ave_group_name)
            if is_empty(ave_group_num):
                view_set(v, "newGroup", ave_group_name)
                ave_group_num = view_get(view_ave, "groupNum", ave_group_name)
            view_set(view_ave, "currentGroup", ave_group_num)
            return _average(v, view_base, view_ave, params, scan_list, shift_list, reverse_list, base_scan,
                            group_num, group_name, interp, progress)
        finally:
            delete_view(view_ave)
    finally:
        delete_view(view_base)


def _average(v, view_base, view_ave, params, scan_list, shift_list, reverse_list, base_scan, group_num, group_name,
             interp, progress):
    n_frames = int(view_get(view_base, "nFrames", scan_list[0]))
    frame_period = view_get(view_base, "framePeriod", scan_list[0])
    voxel_size = view_get(view_base, "scanvoxelsize", base_scan)
    scan_dims = [int(x) for x in np.ravel(view_get(view_base, "scandims", base_scan))[:3]]
    vol2mag = view_get(view_base, "scanVol2mag", base_scan)
    vol2tal = view_get(view_base, "scanVol2tal", base_scan)
    for s in scan_list:
        if int(view_get(view_base, "nFrames", s)) != n_frames:
            raise RuntimeError("(averageTSeries) Can not average these scans because they have different numFrames.")
        if view_get(view_base, "framePeriod", s) != frame_period:
            mlr.warn("These scans  have different frame periods.")
        if [int(x) for x in np.ravel(view_get(view_base, "scandims", s))[:3]] != scan_dims:
            mlr.disp(f"(averageTSeries) Scan {s} has a different size from the base scan")
    ave = np.zeros(scan_dims + [n_frames])
    count = None                       # scans with data per voxel/frame, once a NaN turns up
    swap_xy = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
    orig_files, orig_groups = [], []
    junk = 0
    for i, scan in enumerate(scan_list):
        ts = np.asarray(load_tseries(view_base, scan)).reshape(*[int(x) for x in np.ravel(view_get(view_base, "scandims", scan))[:3]], -1)
        junk = int(view_get(view_base, "junkframes", scan))
        ts = ts[:, :, :, junk:junk + n_frames]
        ts = np.roll(ts, int(shift_list[i]), axis=3)                       # circshift(tseries,[0 0 0 shift])
        if reverse_list[i]:
            ts = ts[:, :, :, ::-1]
        scan2scan = np.asarray(view_get(v, "scan2scan", base_scan, group_num, scan, group_num), dtype=float)
        if not np.array_equal(scan2scan, np.eye(4)):
            M = swap_xy @ scan2scan @ swap_xy
            mlr.disp(f"Transforming {group_name}:{scan} to match {group_name}:{base_scan} with transformation: "
                     + str(np.round(M, 2).tolist()))
            warped = np.empty(scan_dims + [n_frames])
            # a scan is decided once: 'spline' with a NaN or Inf in any frame is 'linear' for every
            # frame (registration.warp_series_method), said once -- never part spline, part linear
            interp_scan = warp_series_method(ts, interp)
            for f in range(n_frames):
                warped[:, :, :, f] = warp_affine3(ts[:, :, :, f], M, np.nan, 0, interp_scan, scan_dims)
                progress(f"Warping image volumes for scan {scan}", (f + 1) / n_frames)
            ts = warped
        # Deviation (docs/differences.md, "Fixed on purpose"): averageTSeries.m adds the scans with
        # nansum but divides by length(scanList), so where k of N scans are NaN (outside a warped
        # or motion-compensated scan's field of view) the average is (N-k)/N of the true mean,
        # and 0 where all are. Divide by the number of scans with data instead (NaN where none);
        # without NaNs this is exactly MATLAB's arithmetic.
        nan = np.isnan(ts)
        if nan.any():
            if count is None:                                  # every earlier scan had data
                count = np.full(ave.shape, i, dtype=np.uint16)
            ave += np.where(nan, 0.0, ts)
            count += ~nan
        else:
            ave += ts
            if count is not None:
                count += 1
        progress("Computing average tSeries", (i + 1) / len(scan_list))
        orig_files.append(view_get(view_base, "tSeriesFile", scan))
        orig_groups.append(view_get(view_base, "groupName", view_get(view_base, "curGroup")))
    if count is None:
        ave /= len(scan_list)
    else:
        with np.errstate(invalid="ignore", divide="ignore"):
            ave /= count

    sp = MatStruct()
    sp.originalFileName = cell_row(orig_files)
    sp.originalGroupName = cell_row(orig_groups)
    sp.fileName = None
    sp.junkFrames = 0.0
    sp.totalJunkedFrames = float(junk)
    sp.nFrames = float(n_frames)
    sp.description = params.description
    sp.vol2mag = vol2mag
    sp.vol2tal = vol2tal
    hdr = read_nifti_header(view_get(v, "tseriesPath", base_scan))
    n_before = int(view_get(view_ave, "nScans"))
    try:
        _, filename = save_new_tseries(view_ave, ave, sp, hdr)
    except SessionChangedError:
        # saving mrSession.mat was declined after viewSet newScan had added the scan: it stays in
        # memory (a later save keeps it), so it gets its sidecar all the same
        filename = added_scan_file(view_ave, n_before)
        if filename:
            _save_sidecar(view_ave, filename, params)
        raise
    _save_sidecar(view_ave, filename, params)
    progress("Computing average tSeries", 1.0)
    return params


def _save_sidecar(view_ave, filename, params):
    import os
    tdir = view_get(view_ave, "tseriesdir")
    matfile.savemat(os.path.join(tdir, os.path.splitext(filename)[0] + ".mat"),
                    {"evalstr": "view = newView('Volume'); view = averageTSeries(view,params);",
                     "params": params, "tseriesFileName": filename})


def added_scan_file(view, n_before):
    """The file name of the scan viewSet newScan added to ``view``'s current group (which had
    ``n_before`` scans), or None if none was added -- for a command whose save of mrSession.mat
    was declined after the scan was added (saveNewTSeries adds it, then saves)."""
    n = int(view_get(view, "nScans") or 0)
    return view_get(view, "tseriesFile", n) if n == n_before + 1 else None
