"""Motion compensation (``Analysis/motionComp``): ``motionComp`` (within + between scans),
``motionCompWithinScan``, ``motionCompBetweenScans`` and ``sliceTimeCorrect``, plus the parameter
reconciliation, preprocessing, mask and dialog helpers.

Differences from MATLAB (see docs/differences.md): the crop region is picked on the image by
plot/cropregion.py (selectCropRegion's steps in one window); the dialog's per-scan rows and that
button are analysis/motioncompgui.py. The warp
interpolation methods are all four of MATLAB's ('nearest', 'linear', 'cubic', 'spline'). Means
over frames ignore NaN as MATLAB's nanmean does (mlab.nanmean: the same values as numpy's
nanmean, bit for bit, without its 'Mean of empty slice' warning for a voxel that is NaN in every
frame -- the edges of warped frames)."""

from __future__ import annotations

import os

import numpy as np

from ..core.mlr import SessionChangedError, check_session_file, mlr
from ..core.prefs import get_pref, set_pref
from ..core.view import delete_view, new_view, view_get, view_set
from ..io import matfile
from ..io import nifti
from ..io.matfile import MatStruct, is_empty
from ..io.tseries import load_tseries, read_tseries, save_new_tseries
from ..mlab import cell_row, nanmean
from .average import added_scan_file
from ..render.interpn import LazyLast, interpn as interpn_smooth, series_fallback, warn_spline_nan
from .registration import (est_fil_int_grad, est_motion_interp3, est_motion_iter3, interpn_linear,
                           warp_affine3, warp_affine_interp3, warp_series_method)

__all__ = ["motion_comp", "motion_comp_within_scan", "motion_comp_between_scans", "slice_time_correct",
           "motion_comp_reconcile_params", "motion_comp_preprocessing", "motion_comp_get_mask",
           "BASE_FRAMES", "SLICE_TIME_STRINGS", "INTERP_METHODS"]

BASE_FRAMES = ["first", "last", "mean"]
SLICE_TIME_STRINGS = ["beginning of TR", "middle of TR", "end of TR"]
INTERP_METHODS = ["nearest", "linear", "cubic", "spline"]
SWAP_XY = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])


def _strs(x):
    return [str(s) for s in np.ravel(x, order="F")] if not isinstance(x, str) else [x]


# ----------------------------------------------------------------------------------------------
# parameters
# ----------------------------------------------------------------------------------------------
_DEFAULTS = [("baseFrame", "first"), ("sliceTimeCorrection", 1.0), ("sliceTimeString", "middle of TR"),
             ("robust", 0.0), ("gradIntensityCorrection", 0.0), ("driftCorrection", 1.0), ("niters", 10.0),
             ("interpMethod", "linear"), ("tSmooth", 0.0)]


def motion_comp_reconcile_params(group_name, params=None):
    """``newparams = motionCompReconcileParams(groupName, params)``."""
    group_num = view_get(None, "groupNum", group_name)
    n = int(view_get(None, "nscans", group_num))
    files = [view_get(None, "tseriesFile", s, group_num) for s in range(1, n + 1)]
    descs = [f"motion comp of {group_name} scan {s}: {view_get(None, 'description', s, group_num)}"
             for s in range(1, n + 1)]
    p = MatStruct()
    if params is None:
        saved = get_pref("motionCompDefaultParams")
        for name, default in _DEFAULTS:
            val = saved.get(name) if isinstance(saved, MatStruct) else None
            p[name] = default if is_empty(val) else val
        p.groupName = group_name
        p.baseScan = 1.0
        p.crop = None
        p.motionCompGroupName = "MotionComp"
        p.targetScans = np.arange(1, n + 1, dtype=float).reshape(1, -1)
        p.tseriesfiles = cell_row(files)
        p.descriptions = cell_row(descs)
    else:
        for name in ("groupName", "baseScan", "baseFrame", "sliceTimeCorrection", "sliceTimeString", "robust",
                     "gradIntensityCorrection", "driftCorrection", "crop", "niters", "motionCompGroupName",
                     "interpMethod"):
            p[name] = params.get(name)
        p.tSmooth = params.tSmooth if "tSmooth" in params else 0.0
        for opt in ("useMask", "maskROI"):
            if opt in params:
                p[opt] = params[opt]
        tsf = params.tseriesfiles
        if isinstance(tsf, str) and tsf == "any":
            tsf, pdesc = files, descs
        else:
            tsf, pdesc = _strs(tsf), _strs(params.descriptions)
        targets, match = [], []
        for s in np.ravel(params.targetScans).astype(int):
            if 1 <= s <= n and files[s - 1] in tsf:
                targets.append(float(s))
                match.append(tsf.index(files[s - 1]))
        p.targetScans = np.array(targets).reshape(1, -1)
        p.tseriesfiles = cell_row([tsf[m] for m in match])
        p.descriptions = cell_row([pdesc[m] for m in match])
    return _ordered(p)


def _ordered(p):
    out = MatStruct()
    for k in sorted(p.fieldnames, key=str.lower):
        out[k] = p[k]
    return out


def _top(item, options):
    return [item] + [o for o in options if o != item]


def motion_comp_dialog(v, group_name, params, *, title="Set motionComp parameters", default_params=False,
                       scan_list=None):
    """``motionCompGUImrParams``: returns reconciled params, or None if cancelled.

    The rows are MATLAB's, in its order. The scans to include are its ``group=scanNum`` rows
    (include, scanNum, tseriesfiles, descriptions: the dialog shows those of the scan in scanNum)
    and the crop region is the 'Set crop region' button (enabled with gradIntensityCorrection)
    that picks it on the base scan's first frame -- both kept by a
    :class:`~mrpytools.analysis.motioncompgui.MotionCompDialogState` through the rows' callbacks.
    Without a GUI the dialog answers its defaults (``mlr.params_dialog``)."""
    from .average import warp_methods
    from .motioncompgui import MotionCompDialogState
    group_num = view_get(None, "groupNum", group_name)
    if is_empty(group_num):
        raise ValueError(f"group {group_name} not found.")
    n = int(view_get(None, "nscans", group_num))
    params = motion_comp_reconcile_params(group_name, params)
    state = MotionCompDialogState(group_name, group_num, n, params, scan_list=scan_list)
    names = list(view_get(None, "groupNames") or [])
    if "MotionComp" not in names:
        names.append("MotionComp")
    make_new = "Make a new group"
    names = [make_new] + names
    mc_name = params.motionCompGroupName
    if mc_name not in names:
        names.append(mc_name)
    info = [["motionCompGroupName", _top(mc_name, names), "type=popupmenu",
             "Group name to put the motion compensated scans into"],
            ["interpMethod", _top(params.interpMethod, warp_methods()), "type=popupmenu",
             "Interpolation method used to warp the images"],
            ["baseScan", float(np.ravel(params.baseScan)[0]), "incdec=[-1 1]", f"minmax=[1 {n}]", "round=1",
             "Specifies the scan that everything else will be aligned to"],
            ["baseFrame", _top(params.baseFrame, BASE_FRAMES), "type=popupmenu",
             "Specifies which frame (or mean) to align to. First frame can be a bad choice because of "
             "different T2 contrast"],
            ["niters", float(params.niters), "incdec=[-1 1]", "minmax=[0 inf]", "round=1",
             "How many iterations to estimate the optimal transform (use more for high-res images)"],
            ["sliceTimeCorrection", bool(params.sliceTimeCorrection), "type=checkbox",
             "Apply slice time correction along with motion compensation. Not appropriate for 3D scans."],
            ["sliceTimeString", _top(params.sliceTimeString, SLICE_TIME_STRINGS), "type=popupmenu",
             "Which point in time the slices should be aligned to. May lose first and last frames"],
            ["driftCorrection", bool(params.driftCorrection), "type=checkbox",
             "Correct for fluctuations in mean intensity over time before estimating motion (only used to "
             "estimate, the final time series is made from the original)"],
            ["tSmooth", float(params.tSmooth), "incdec=[-1 1]", "minmax=[0 10]", "round=1",
             "Half width of a boxcar window for temporal smoothing before estimating motion"],
            ["gradIntensityCorrection", bool(params.gradIntensityCorrection), "type=checkbox",
             "Compensate for the intensity gradient before motion estimation (uses the crop region)"],
            ["crop", 0, "type=pushbutton", "buttonString=Set crop region", "callback",
             state.set_crop_region, "passParams=1", "contingent=gradIntensityCorrection",
             "Crop the images. This affects the gradIntensityCorrection. Important for high-res images. "
             "The selected crop region is used to sample the intensities and should be drawn in a small "
             "region of the brain. This does not mean that only the crop region will be used for motion "
             "comp (the whole volume will be used). If you want to crop so that only some small region of "
             "the volume is used for motion comp you should use the mask option which will be visible if "
             "you have an ROI loaded."],
            ["robust", bool(params.robust), "type=checkbox", "contingent=gradIntensityCorrection",
             "Robust contrast estimator, should be used if images are noisy with lots of outliers. This "
             "applies to gradIntensityCorrection"]] + state.scan_rows()
    roi_names = list(view_get(v, "roiNames") or []) if v is not None else []
    if roi_names:
        info.append(["useMask", bool(params.get("useMask", 0)), "type=checkbox",
                     "Only use the part of the image inside an ROI for motion estimation"])
        info.append(["maskROI", _top(params.get("maskROI", roi_names[0]), roi_names), "type=popupmenu",
                     "The ROI used as the mask", "contingent=useMask"])
    defaults = {e[0]: (e[1][0] if isinstance(e[1], list) else e[1]) for e in info}
    try:
        if default_params:
            out = defaults
        else:
            out = mlr.params_dialog(title, info, defaults, modal=True)
        if out is None:
            return None
        state.finish(out)
    finally:
        state.close()                       # (a crop picker still open)
    q = MatStruct()
    q.groupName = group_name
    mc = out["motionCompGroupName"]
    if mc == make_new:
        nm = mlr.params_dialog("Name for new group", [["groupName", "", "type=string", "Name for new group"]],
                               {"groupName": ""}, modal=True)
        if nm is None or not str(nm["groupName"]).strip():
            mlr.disp("(motionComp) Invalid groupName")
            return None
        mc = "".join(c if c.isalnum() or c in "_-" else "_" for c in str(nm["groupName"]).strip())
    q.motionCompGroupName = mc
    q.interpMethod = out["interpMethod"]
    q.baseScan = float(out["baseScan"])
    q.baseFrame = out["baseFrame"]
    q.niters = float(out["niters"])
    q.sliceTimeCorrection = float(bool(out["sliceTimeCorrection"]))
    q.sliceTimeString = out["sliceTimeString"]
    q.driftCorrection = float(bool(out["driftCorrection"]))
    q.tSmooth = float(out["tSmooth"])
    q.gradIntensityCorrection = float(bool(out["gradIntensityCorrection"]))
    q.crop = state.crop
    q.robust = float(bool(out["robust"]))
    if "useMask" in out:
        q.useMask = float(bool(out["useMask"]))
        q.maskROI = out.get("maskROI")
    targets = state.target_scans
    q.targetScans = np.array(targets, dtype=float).reshape(1, -1)
    q.tseriesfiles = cell_row([state.tseriesfiles[s - 1] for s in targets])
    q.descriptions = cell_row([state.descriptions[s - 1] for s in targets])
    set_pref("motionCompDefaultParams", q)
    return _ordered(q)


# ----------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------
def motion_comp_get_mask(v, params, scan_num, group_num):
    """``mask = motionCompGetMask(view, params, scanNum, groupNum)``: ones, or 1 inside the mask ROI."""
    from ..core.roi_coords import get_roi_coordinates
    from ..roi.ops import load_roi
    scan_dims = [int(x) for x in np.ravel(view_get(v, "scanDims", scan_num, group_num))[:3]]
    roi_num = None
    if params.get("useMask") and not is_empty(params.get("maskROI")):
        roi_num = view_get(v, "roiNum", params.maskROI)
        if is_empty(roi_num):
            load_roi(v, params.maskROI)
            roi_num = view_get(v, "roiNum", params.maskROI)
        if is_empty(roi_num):
            mlr.disp(f"(motionComp) Could not load mask {params.maskROI}")
    if is_empty(roi_num):
        return np.ones(scan_dims)
    coords, _ = get_roi_coordinates(v, roi_num, scan_num, group_num)
    mask = np.zeros(scan_dims)
    if coords is not None and np.size(coords):
        c = np.asarray(coords)[:3].astype(int) - 1
        ok = np.all((c >= 0) & (c < np.array(scan_dims)[:, None]), axis=0)
        mask[c[0, ok], c[1, ok], c[2, ok]] = 1
    return mask


def motion_comp_preprocessing(tseries, params, junk_frames, n_frames, total_frames, slice_times, mask=None):
    """``[correctedTseries, crop, sliceTimes, baseVol, baseF] = motionCompPreprocessing(...)``.
    ``tseries`` is (d1, d2, d3, t) (a 3-D array is one frame). ``baseF`` is 1-based (0 for 'mean')."""
    ts = np.array(tseries, dtype=float)
    if ts.ndim == 3:
        ts = ts[..., None]
    junk_frames, n_frames, total_frames = int(junk_frames), int(n_frames), int(total_frames)
    base_frame = params.baseFrame
    stc = bool(params.sliceTimeCorrection)
    shape = ts.shape[:3]
    crop = params.crop
    if is_empty(crop):
        crop = np.array([[2, 2, 2], np.array(shape) - 2], dtype=float)
    else:
        crop = np.array(crop, dtype=float).reshape(2, 3)
        crop[0] = np.maximum(crop[0], 2)
        crop[1] = np.minimum(crop[1], np.array(shape) - 2)
    c0, c1 = crop[0].astype(int) - 1, crop[1].astype(int)
    csl = (slice(c0[0], c1[0]), slice(c0[1], c1[1]), slice(c0[2], c1[2]))
    if stc:
        st = np.ravel(np.asarray(slice_times, dtype=float))
        s = params.sliceTimeString
        if s == "end of TR":
            st = st - 1
        elif s == "middle of TR":
            st = st - 0.5
        elif s != "beginning of TR":
            raise ValueError("Invalid slice times")
    else:
        st = None
    if params.driftCorrection:
        for f in range(total_frames):
            m = ts[csl + (f,)].mean()
            ts[..., f] = ts[..., f] / m
    if params.gradIntensityCorrection:
        mean_vol = ts[..., junk_frames:junk_frames + n_frames].mean(axis=3)
        inten, noise = est_fil_int_grad(mean_vol, False)
        noise_crop = noise[csl]
        sigma2 = noise_crop[~np.isnan(noise_crop)].mean()
        denom = inten ** 2 + sigma2
        for f in range(total_frames):
            ts[..., f] = ts[..., f] * inten / denom
    t_smooth = int(params.get("tSmooth", 0) or 0)
    if t_smooth:
        tmp = ts.copy()
        for f in range(total_frames):
            lo, hi = max(f - t_smooth, 0), min(f + t_smooth, total_frames - 1)
            ts[..., f] = nanmean(tmp[..., lo:hi + 1], axis=3)
    if base_frame == "first":
        base_f = junk_frames + 1
        if stc and params.sliceTimeString != "end of TR":
            base_f = max(2, base_f)
        base_vol = ts[..., base_f - 1]
    elif base_frame == "last":
        if stc and params.sliceTimeString != "beginning of TR":
            base_f = ts.shape[3] - 1
        else:
            base_f = ts.shape[3]
        base_vol = ts[..., base_f - 1]
    elif base_frame == "mean":
        base_f = 0
        base_vol = nanmean(ts[..., junk_frames:junk_frames + n_frames], axis=3)
    else:
        raise ValueError("Invalid base frame")
    if mask is not None and np.any(np.asarray(mask) != 1):
        mlr.disp("(motionCompPreprocessing) Applying mask")
        if np.shape(mask) == shape:
            base_vol = mask * base_vol
            ts = ts * np.asarray(mask)[..., None]
        else:
            mlr.disp(f"(motionCompPreprocessing) Mask size {np.shape(mask)} does not match tSeries size {shape}")
    return ts, crop, st, base_vol, base_f


def _volume_params(params):
    """Params for preprocessing a single mean volume (between scans). MATLAB passes the params through with
    slice-time correction still on, which makes ``baseF = max(2, 1)`` index past the single frame (an error);
    a mean volume has no slice timing to correct, so it is switched off here."""
    q = params.copy()
    q.sliceTimeCorrection = 0.0
    return q


def _check_interp(params):
    if params.interpMethod not in INTERP_METHODS:
        raise ValueError(f"(motionComp) Invalid interpMethod {params.interpMethod!r}: use one of "
                         f"{', '.join(INTERP_METHODS)}")


def _load4(view, scan):
    dims = [int(x) for x in np.ravel(view_get(view, "scanDims", scan))[:3]]
    return np.asarray(load_tseries(view, scan), dtype=float).reshape(*dims, -1)


def _lazy_series(view, scan, total, cache_frames=6):
    """The scan's series plus its last frame once more, as a :class:`LazyLast` of ``total + 1``
    frames (ny, nx, nz as _load4 gives them) read one at a time from the file -- loadTSeries'
    reading and precision, made double -- with the last few frames kept for the next query."""
    dims = [int(x) for x in np.ravel(view_get(view, "scanDims", scan))[:3]]
    path = view_get(view, "tseriesPathStr", scan)
    precision = get_pref("defaultPrecision")
    cache: dict = {}

    def frame(j):
        j = min(j, total - 1)                              # the repeated last frame
        if j not in cache:
            if len(cache) >= cache_frames:
                del cache[next(iter(cache))]
            data = read_tseries(path, None, j + 1, None, None, precision, nframes=total)
            cache[j] = np.asarray(data, dtype=float).reshape(*dims)
        return cache[j]
    return LazyLast(frame, tuple(dims) + (total + 1,), np.float64)


def _get_params(v, params, fn_label, just_get_params, default_params, scan_list):
    group_name = view_get(v, "groupName")
    if default_params:
        params = motion_comp_dialog(v, group_name, params, default_params=True, scan_list=scan_list)
    elif params is None:
        params = motion_comp_dialog(v, group_name, None, scan_list=scan_list)
    else:
        params = motion_comp_reconcile_params(params.groupName, params)
    if params is None:
        mlr.disp(f"{fn_label}: motion compensation cancelled")
    return params


class _Setup:
    """The two views and group bookkeeping shared by the four drivers."""

    def __init__(self, v, params):
        self.v, self.params = v, params
        self.group_name = params.groupName
        self.view_base = new_view(view_get(v, "viewType"))
        self.view_mc = None
        try:
            self.group_num = view_get(self.view_base, "groupNum", self.group_name)
            if not self.group_num:
                raise RuntimeError(f"motionComp: {self.group_name} does not exist.")
            view_set(self.view_base, "currentGroup", self.group_num)
            self.view_mc = new_view(view_get(v, "viewType"))
            mc_name = params.motionCompGroupName
            mc_num = view_get(self.view_mc, "groupNum", mc_name)
            if is_empty(mc_num) or mc_num == 0:
                view_set(v, "newGroup", mc_name)    # (saves mrSession.mat: may raise)
                mc_num = view_get(self.view_mc, "groupNum", mc_name)
            view_set(self.view_mc, "currentGroup", mc_num)
            self.targets = [int(s) for s in np.ravel(params.targetScans)]
            self.descs = _strs(params.descriptions)
        except BaseException:
            self.close()        # the caller's try/finally is not entered: no views may be left
            raise

    def close(self):
        for view in (self.view_base, self.view_mc):
            if view is not None:
                delete_view(view)

    def save(self, warped, scan, prefix, evalfn, extra, hdr_from_base=None, junk_zero=False, n_frames=None, desc=None):
        vb = self.view_base
        sp = view_get(vb, "scanParams", scan)
        sp.description = f"{prefix} {desc}"
        sp.fileName = None
        sp.originalFileName = cell_row([view_get(vb, "tseriesfile", scan)])
        sp.originalGroupName = cell_row([self.group_name])
        if junk_zero:
            sp.junkFrames = 0.0
            sp.nFrames = float(n_frames)
        if hdr_from_base is not None:
            bscan = hdr_from_base
            nifti.set_qform(sp.niftiHdr, view_get(vb, "scanqform", bscan, self.group_name))
            nifti.set_sform(sp.niftiHdr, view_get(vb, "scansform", bscan, self.group_name))
        n_before = int(view_get(self.view_mc, "nScans"))
        try:
            _, name = save_new_tseries(self.view_mc, warped, sp, sp.niftiHdr)
        except SessionChangedError:
            # saving mrSession.mat was declined after viewSet newScan had added the scan: it
            # stays in memory (a later save keeps it), so it gets its sidecar all the same
            name = added_scan_file(self.view_mc, n_before)
            if name:
                self._save_sidecar(name, evalfn, extra)
            raise
        self._save_sidecar(name, evalfn, extra)
        return name

    def _save_sidecar(self, name, evalfn, extra):
        tdir = view_get(self.view_mc, "tseriesdir")
        data = {"evalstr": f"view = newView('Volume'); view = {evalfn}(view,params);",
                "params": self.params, "tseriesFileName": name}
        data.update(extra)
        matfile.savemat(os.path.join(tdir, os.path.splitext(name)[0] + ".mat"), data)


def _transforms_cell(ts):
    return cell_row(list(ts))


def _estimate_within(tseries_tmp, base_vol, base_f, junk, total, params, st, crop, robust, niters,
                     progress, label, warp_source, interp, record):
    """The frame loop of motionCompWithinScan / the base scan of motionComp. Returns (warped, transforms)."""
    stc = bool(params.sliceTimeCorrection)
    warped = np.zeros(warp_source.shape)
    transforms = []
    # a 'spline' of a series holding a NaN or an Inf anywhere is 'linear' for every frame, said
    # once (render/interpn.py, the rule for a series); the LazyLast remembers its frames' check
    series = LazyLast.of(warp_source)
    interp = warp_series_method(series, interp, in_time=stc)
    M = np.eye(4)
    for frame in range(1, total + 1):
        progress(label, frame / total)
        if frame == base_f:
            M = np.eye(4)
        else:
            Minit = np.eye(4) if frame <= junk else M
            if stc:
                if params.baseFrame == "mean":
                    M = est_motion_interp3(base_vol, tseries_tmp, 1, frame, niters, Minit, st, True, robust, False, crop)
                else:
                    M = est_motion_interp3(tseries_tmp, tseries_tmp, base_f, frame, niters, Minit, st, True, robust,
                                           False, crop)
            else:
                M = est_motion_iter3(base_vol, tseries_tmp[..., frame - 1], niters, Minit, True, robust, False, crop)
        transforms.append(M)
        if stc:
            warped[..., frame - 1] = warp_affine_interp3(series, frame, M, st, np.nan, interp)
        else:
            warped[..., frame - 1] = warp_affine3(warp_source[..., frame - 1], M, np.nan, 0, interp)
    return warped, transforms


# ----------------------------------------------------------------------------------------------
# drivers
# ----------------------------------------------------------------------------------------------
def motion_comp_within_scan(v, params=None, *, just_get_params=False, default_params=False, scan_list=None,
                            progress=None):
    """``[view params] = motionCompWithinScan(view, params, ...)``: returns the params (None if cancelled)."""
    progress = progress or mlr.progress
    if int(view_get(v, "nScans")) == 0:
        mlr.warn("(motionCompWithinScans) No scans in group")
        return None
    params = _get_params(v, params, "motionCompWithinScan", just_get_params, default_params, scan_list)
    if params is None or just_get_params:
        return params
    _check_interp(params)
    # not in MATLAB: if mrSession.mat was changed by another program, ask now, before anything is
    # computed or written, rather than when the first new scan is saved (core/mlr.py)
    check_session_file("Within-scan motion compensation")
    S = _Setup(v, params)
    try:
        stc = bool(params.sliceTimeCorrection)
        targets = [s for s in S.targets if int(np.ravel(view_get(S.view_base, "datasize", s))[2]) >= 8]
        for s in set(S.targets) - set(targets):
            mlr.warn(f"Ignoring scan {s}. Motion compensation requires at least 8 slices")
        if not targets:
            raise RuntimeError("(motionComWithinScan) No target scans with 8 or more slices")
        for i, scan in enumerate(targets):
            tseries = _load4(S.view_base, scan)
            junk = int(view_get(S.view_base, "junkframes", scan))
            nfr = int(view_get(S.view_base, "nFrames", scan))
            total = int(view_get(S.view_base, "totalFrames", scan))
            mask = motion_comp_get_mask(v, params, scan, S.group_num)
            st = view_get(S.view_base, "sliceTimes", scan) if stc else None
            tmp, crop, st, base_vol, base_f = motion_comp_preprocessing(tseries, params, junk, nfr, total, st, mask)
            warped, transforms = _estimate_within(
                tmp, base_vol, base_f, junk, total, params, st, crop, bool(params.robust), int(params.niters),
                progress, f"(motionComp) Computing motion compensation for scan {scan}", tseries,
                params.interpMethod, None)
            desc = S.descs[S.targets.index(scan)]
            S.save(warped, scan, "Within", "motionCompWithinScan", {"transforms": _transforms_cell(transforms)},
                   desc=desc)
        return params
    finally:
        S.close()


def motion_comp_between_scans(v, params=None, *, just_get_params=False, default_params=False, scan_list=None,
                              progress=None):
    """``[view params] = motionCompBetweenScans(view, params, ...)``."""
    progress = progress or mlr.progress
    if int(view_get(v, "nScans")) == 0:
        mlr.warn("(motionCompBetweenScans) No scans in group")
        return None
    params = _get_params(v, params, "motionCompBetweenScans", just_get_params, default_params, scan_list)
    if params is None or just_get_params:
        return params
    _check_interp(params)
    # not in MATLAB: if mrSession.mat was changed by another program, ask now, before anything is
    # computed or written, rather than when the first new scan is saved (core/mlr.py)
    check_session_file("Between-scan motion compensation")
    S = _Setup(v, params)
    try:
        base_scan = int(np.ravel(params.baseScan)[0])
        base_size = [int(x) for x in np.ravel(view_get(S.view_base, "datasize", base_scan))[:3]]
        if base_size[2] < 8:
            raise RuntimeError("Motion compensation requires at least 8 slices")
        targets = []
        for s in S.targets:
            if [int(x) for x in np.ravel(view_get(S.view_base, "datasize", s))[:3]] != base_size:
                mlr.warn(f"Ignoring scan {s}. Motion compensation requires the datasize to match the base scan")
            else:
                targets.append(s)
        robust, niters = bool(params.robust), int(params.niters)
        interp = params.interpMethod
        ts = _load4(S.view_base, base_scan)
        junk = int(view_get(S.view_base, "junkframes", base_scan))
        nfr = int(view_get(S.view_base, "nFrames", base_scan))
        base_mean = nanmean(ts[..., junk:junk + nfr], axis=3)
        mask = motion_comp_get_mask(v, params, base_scan, S.group_num)
        base_mean, crop, *_ = motion_comp_preprocessing(base_mean, _volume_params(params), 0, 1, 1, None, mask)
        base_mean = base_mean[..., 0]
        for i, scan in enumerate(targets):
            progress("Computing between scan motion compensation", (i + 1) / len(targets))
            tseries = _load4(S.view_base, scan)
            scan2scan = np.asarray(view_get(S.view_base, "scan2scan", base_scan, S.group_num, scan, S.group_num),
                                   dtype=float)
            Minit = SWAP_XY @ scan2scan @ SWAP_XY
            junk = int(view_get(S.view_base, "junkframes", scan))
            nfr = int(view_get(S.view_base, "nFrames", scan))
            total = int(view_get(S.view_base, "totalFrames", scan))
            if scan == base_scan:
                transform, warped = np.eye(4), tseries
            else:
                warped = np.zeros(tseries.shape)
                mask = motion_comp_get_mask(v, params, scan, S.group_num)
                tmean = nanmean(tseries[..., junk:junk + nfr], axis=3)
                tmean = motion_comp_preprocessing(tmean, _volume_params(params), 0, 1, 1, None, mask)[0][..., 0]
                mlr.disp(f"Computing motion estimates for scan {scan} ...")
                transform = est_motion_iter3(base_mean, tmean, niters, Minit, True, robust, False, crop)
                # (the rule for a series: 'spline' of a scan with a NaN or an Inf -> 'linear', once)
                interp_scan = warp_series_method(tseries, interp)
                for f in range(total):
                    warped[..., f] = warp_affine3(tseries[..., f], transform, np.nan, 0, interp_scan)
            S.save(warped, scan, "Between", "motionCompBetweenScans", {"transform": transform},
                   hdr_from_base=base_scan, junk_zero=True, n_frames=nfr, desc=S.descs[S.targets.index(scan)])
        return params
    finally:
        S.close()


def motion_comp(v, params=None, *, just_get_params=False, default_params=False, scan_list=None, progress=None):
    """``[view params] = motionComp(view, params, ...)``: within-scan compensation of the base scan, then every
    target scan is registered frame by frame to the base scan's mean image."""
    progress = progress or mlr.progress
    if int(view_get(v, "nScans")) == 0:
        mlr.warn("(motionComp) No scans in group")
        return None
    params = _get_params(v, params, "motionComp", just_get_params, default_params, scan_list)
    if params is None or just_get_params:
        return params
    _check_interp(params)
    # not in MATLAB: if mrSession.mat was changed by another program, ask now, before anything is
    # computed or written, rather than when the first new scan is saved (core/mlr.py)
    check_session_file("Motion compensation")
    S = _Setup(v, params)
    try:
        stc = bool(params.sliceTimeCorrection)
        base_scan = int(np.ravel(params.baseScan)[0])
        robust, niters, interp = bool(params.robust), int(params.niters), params.interpMethod
        base_size = [int(x) for x in np.ravel(view_get(S.view_base, "datasize", base_scan))[:3]]
        if base_size[2] < 8:
            raise RuntimeError("Motion compensation requires at least 8 slices")
        targets = []
        for s in S.targets:
            if [int(x) for x in np.ravel(view_get(S.view_base, "datasize", s))[:3]] != base_size:
                mlr.warn(f"(motionComp) Ignoring scan {s}. Motion compensation requires the datasize to match "
                         "the base scan")
            else:
                targets.append(s)
        # within-scan compensation of the base scan -> its mean
        tseries = _load4(S.view_base, base_scan)
        junk = int(view_get(S.view_base, "junkframes", base_scan))
        nfr = int(view_get(S.view_base, "nFrames", base_scan))
        total = int(view_get(S.view_base, "totalFrames", base_scan))
        st = view_get(S.view_base, "sliceTimes", base_scan) if stc else None
        mask = motion_comp_get_mask(v, params, base_scan, S.group_num)
        tmp, crop, new_st, base_vol, base_f = motion_comp_preprocessing(tseries, params, junk, nfr, total, st, mask)
        warped, _ = _estimate_within(
            tmp, base_vol, base_f, junk, total, params, new_st, crop, robust, niters,
            progress, f"(motionComp) Computing within scan motion compensation for base scan {base_scan}",
            tmp, interp, None)
        base_mean = nanmean(warped[..., junk:junk + nfr], axis=3)
        del tseries, tmp, warped
        for i, scan in enumerate(targets):
            tseries = _load4(S.view_base, scan)
            junk = int(view_get(S.view_base, "junkframes", scan))
            nfr = int(view_get(S.view_base, "nFrames", scan))
            total = int(view_get(S.view_base, "totalFrames", scan))
            scan2scan = np.asarray(view_get(S.view_base, "scan2scan", base_scan, S.group_num, scan, S.group_num),
                                   dtype=float)
            mask = motion_comp_get_mask(v, params, scan, S.group_num)
            st = view_get(S.view_base, "sliceTimes", scan) if stc else None
            tmp, crop, new_st, *_ = motion_comp_preprocessing(tseries, params, junk, nfr, total, st, mask)
            M = scan2scan
            transforms = []
            for frame in range(1, total + 1):
                progress(f"(motionComp) Computing motion estimates for scan {scan}", frame / total)
                Minit = scan2scan if frame <= junk else M
                if stc:
                    M = est_motion_interp3(base_mean, tmp, 1, frame, niters, Minit, new_st, True, robust, False, crop)
                else:
                    M = est_motion_iter3(base_mean, tmp[..., frame - 1], niters, Minit, True, robust, False, crop)
                transforms.append(M)
            del tmp
            out = np.zeros(tseries.shape)
            # (the rule for a series: 'spline' of a scan with a NaN or an Inf -> 'linear', once;
            # the LazyLast remembers its frames' check for every warpAffineInterp3 below)
            series = LazyLast.of(tseries)
            interp_scan = warp_series_method(series, interp, in_time=stc)
            for frame in range(1, total + 1):
                progress(f"(motionComp) Warping image volumes for scan {scan}", frame / total)
                if stc:
                    out[..., frame - 1] = warp_affine_interp3(series, frame, transforms[frame - 1], new_st,
                                                              np.nan, interp_scan)
                else:
                    out[..., frame - 1] = warp_affine3(tseries[..., frame - 1], transforms[frame - 1], np.nan, 0,
                                                       interp_scan)
            S.save(out, scan, "Full", "motionComp", {"transforms": _transforms_cell(transforms)},
                   hdr_from_base=base_scan, desc=S.descs[S.targets.index(scan)])
        return params
    finally:
        S.close()


def slice_time_correct(v, params=None, *, default_params=False, scan_list=None, progress=None):
    """``view = sliceTimeCorrect(view, params)``: only the slice-time interpolation, no motion estimate."""
    progress = progress or mlr.progress
    if int(view_get(v, "nScans")) == 0:
        mlr.warn("(sliceTimeCorrect) No scans in group")
        return None
    params = _get_params(v, params, "sliceTimeCorrect", False, default_params, scan_list)
    if params is None:
        return None
    if not params.sliceTimeCorrection:
        mlr.disp("Slice time correction cancelled")
        return None
    _check_interp(params)
    # not in MATLAB: if mrSession.mat was changed by another program, ask now, before anything is
    # computed or written, rather than when the first new scan is saved (core/mlr.py)
    check_session_file("Slice time correction")
    S = _Setup(v, params)
    try:
        for scan in S.targets:
            total = int(view_get(S.view_base, "totalFrames", scan))
            # the series is never held whole: ``ts`` reads one frame at a time from the file (as
            # floats, in the defaultPrecision loadTSeries uses) and repeats the last frame once
            # (MATLAB's ts(:,:,:,end+1) = ts(:,:,:,end)), the warped series is float32 -- what
            # save_new_tseries writes -- so no conversion copy is made either
            ts = _lazy_series(S.view_base, scan, total)
            st = np.ravel(np.asarray(view_get(S.view_base, "sliceTimes", scan), dtype=float))
            sts = params.sliceTimeString
            st = st if sts == "end of TR" else (st - 0.5 if sts == "middle of TR" else st - 1)
            if sts not in SLICE_TIME_STRINGS:
                raise ValueError("Invalid slice times")
            ny, nx, nz, _ = ts.shape
            yg, xg, zg = np.meshgrid(np.arange(1.0, ny + 1), np.arange(1.0, nx + 1), np.arange(1.0, nz + 1),
                                     indexing="ij")
            warped = np.zeros((ny, nx, nz, total), dtype=np.float32)
            # the rule for a series (render/interpn.py): a 'spline' of a scan whose frames hold a
            # NaN or an Inf anywhere is 'linear' for every frame, said once -- each frame read once
            # here, and ``ts`` remembers it for the spline's interpolations below
            method = params.interpMethod
            what = series_fallback(method, ts)
            if what:
                warn_spline_nan("interpn", "frame", None, what)
                method = "linear"
            for f in range(total):
                progress(f"Computing slice time correction for scan {scan}", (f + 1) / total)
                tgrid = (f + 1) - st[None, None, :] + 0 * yg
                if params.interpMethod == "nearest":
                    tgrid = np.floor(tgrid + 0.5)
                query = [yg.ravel(order="F"), xg.ravel(order="F"), zg.ravel(order="F"), tgrid.ravel(order="F")]
                if method in ("cubic", "spline"):
                    # interpn(tseries, ygrid, xgrid, zgrid, tgrid, method, NaN): all four dimensions
                    res = interpn_smooth(ts, query, method, np.nan)
                else:
                    res = interpn_linear(ts, query, np.nan)
                warped[..., f] = res.reshape((ny, nx, nz), order="F")
            S.save(warped, scan, "Within", "sliceTimeCorrect", {}, desc=S.descs[S.targets.index(scan)])
        return params
    finally:
        S.close()
