"""The four analysis drivers as they were before restructuring step 4 (commit 7bf60e1), verbatim.

Restructuring step 4 (notes/07) split cor_anal, event_related, event_related_glm and
time_series_stats into prepare / compute / install stages. These frozen copies of the single-call
drivers are the reference tests/test_jobs.py compares the split versions against, bit for bit, on
the same machine (so BLAS differences between machines cannot matter). Only the imports changed;
the helpers they call (load_scan, load_tseries, get_r2, make_scm, make_glm, get_glm_contrast,
compute_coranal, ...) are the current ones, called with the arguments the old drivers used --
step 4 only added optional keyword arguments to them. Delete this file once the split is trusted.
"""

import copy

import numpy as np

from mrpytools.analysis.coranal import _item, _set_data, _skeleton
from mrpytools.analysis.eventrelated import (_as_stimvol_list, _scan_param, _set_cell,
                                             check_eventrelated_params, event_related_gui,
                                             get_num_slices_at_a_time, get_r2, load_scan,
                                             make_scm)
from mrpytools.analysis.glm import (_parse_contrast, _stim_var, event_related_glm_gui,
                                    get_glm_contrast, hrf_diff_gamma, make_glm, num2str_row)
from mrpytools.analysis.reconcile import (coranal_merge_params, coranal_reconcile_params,
                                          default_reconcile_params)
from mrpytools.analysis.signalproc import compute_coranal
from mrpytools.analysis.tsstats import (OVERLAY_NAMES, _find_range, _overlay,
                                        compute_series_stats)
from mrpytools.core.mlr import mlr
from mrpytools.core.mlrutil import datestr_now, hot, hsv, jet
from mrpytools.core.view import to_cell, view_get, view_set
from mrpytools.io.matfile import MatStruct, is_empty
from mrpytools.io.tseries import load_tseries
from mrpytools.roi.commands import select_in_list


# ---------------------------------------------------------------------- analysis/coranal.py
def compute_correlation_analysis(v, params, co, amp, ph, progress=None):
    progress = progress or mlr.progress
    recompute = np.ravel(np.asarray(params.recompute, dtype=float), order="F")
    for scan in [i + 1 for i, r in enumerate(recompute) if r]:
        dims = [int(x) for x in np.ravel(view_get(v, "dims", scan))[:3]]
        nx, ny, nz = dims
        out = {k: np.full(dims, np.nan) for k in ("co", "amp", "ph")}
        ncycles = float(np.ravel(params.ncycles)[scan - 1])
        if ncycles == 0:
            mlr.warn(f"(corAnal:computeCorrelationAnalysis) !!! Scan {scan} has ncycles set to 0 - this needs to be "
                     "set to how many cycles of the stimulus you had per scan. Skipping this scan !!!")
        else:
            junk = int(view_get(v, "junkframes", scan))
            nframes = int(view_get(v, "nframes", scan))
            detrend = _item(params.detrend, scan)
            norm = _item(params.spatialnorm, scan)
            trig = _item(params.trigonometricFunction, scan)
            for z in range(1, nz + 1):
                ts = np.asarray(load_tseries(v, scan, z)).reshape(nx, ny, -1)
                if ts.shape[2] < junk + nframes:
                    raise RuntimeError(f"(corAnal) Number of junkframes ({junk}) plus nframes ({nframes}) should not "
                                       f"be larger than number of volumes in scan {scan} ({ts.shape[2]})")
                mat = ts.reshape(nx * ny, -1, order="F").T[junk:junk + nframes]           # time x voxels, x fastest
                c, a, p, _ = compute_coranal(mat, ncycles, detrend, norm, trig)
                out["co"][:, :, z - 1] = np.asarray(c, dtype=float).reshape(nx, ny, order="F")
                out["amp"][:, :, z - 1] = a.reshape(nx, ny, order="F")
                out["ph"][:, :, z - 1] = p.reshape(nx, ny, order="F")
                progress(f"Computing Correlation Analysis for scan {scan}", z / nz)
        for o, k in ((co, "co"), (amp, "amp"), (ph, "ph")):
            _set_data(o, scan, out[k])
    return co, amp, ph


def cor_anal(v, params=None, *, just_get_params=False, default_params=False, save=True, progress=None):
    group_name = view_get(v, "groupName")
    old = view_get(v, "corAnal")
    co, amp, ph = (view_get(v, n) for n in ("co", "amp", "ph"))
    oldparams = old.params if not is_empty(old) and not is_empty(old.get("params")) else None
    if default_params:
        params = coranal_reconcile_params(group_name, None)[0]
    if params is None:
        seed = coranal_reconcile_params(group_name, oldparams)[0] if oldparams is not None else \
            coranal_reconcile_params(group_name, None)[0]
        params = mlr.coranal_dialog(group_name, seed) if mlr.coranal_dialog else seed
        if params is None:
            mlr.disp("corAnal cancelled")
            return None
    else:
        params = coranal_reconcile_params(params.groupName, params)[0]
    if just_get_params:
        return params

    group_name = params.groupName
    group_num = view_get(v, "groupNum", group_name)
    if group_num != view_get(v, "currentGroup"):
        mlr.warn(f"Changing view to group: {group_name}")
        view_set(v, "currentGroup", group_num)
    n_scans = int(view_get(v, "nScans", group_num))

    co = copy.deepcopy(co) if not is_empty(co) else _skeleton("co", n_scans)
    amp = copy.deepcopy(amp) if not is_empty(amp) else _skeleton("amp", n_scans)
    ph = copy.deepcopy(ph) if not is_empty(ph) else _skeleton("ph", n_scans)

    co, amp, ph = compute_correlation_analysis(v, params, co, amp, ph, progress)

    if oldparams is not None:
        params = coranal_merge_params(group_name, oldparams, params)[0]
    for o in (co, amp, ph):
        o.params = params
    co.range = np.array([[0.0, 1.0]])
    ph.range = np.array([[0.0, 2 * np.pi]])
    lo, hi = np.inf, 0.0
    for d in (amp.data.ravel(order="F") if isinstance(amp.data, np.ndarray) else []):
        if d is not None and np.size(d) and not np.all(np.isnan(d)):
            lo, hi = min(lo, float(np.nanmin(d))), max(hi, float(np.nanmax(d)))
    amp.range = np.array([[lo, hi]]) if lo <= hi else np.array([[0.0, 1.0]])
    if "colormap" not in co or is_empty(co.get("colormap")):
        co.colormap = jet(256)
    if "colormap" not in amp or is_empty(amp.get("colormap")):
        amp.colormap = hot(256)
    if "colormap" not in ph or is_empty(ph.get("colormap")):
        ph.colormap = hsv(256)
    date = datestr_now()
    for o in (co, amp, ph):
        o.date = date
        o.interrogator = "corAnalPlot"
        o.groupName = group_name

    analysis = copy.deepcopy(old) if not is_empty(old) else MatStruct()
    analysis.name = "corAnal"
    analysis.type = "corAnal"
    analysis.groupName = group_name
    analysis.function = "corAnal"
    analysis.reconcileFunction = "corAnalReconcileParams"
    analysis.mergeFunction = "corAnalMergeParams"
    analysis.guiFunction = "corAnalGUI"
    analysis.overlayInterpFunction = "corAnalInterp"
    analysis.params = params
    analysis.date = date
    view_set(v, "newAnalysis", analysis)
    for o in (co, amp, ph):                        # the order matters: corAnalInterp assumes ph follows amp
        view_set(v, "newOverlay", o)
    mlr.refresh_display(view_get(v, "viewNum"))
    if save:
        from mrpytools.edit.filesave import save_analysis
        save_analysis(v, analysis.name, confirm=False)
    return params


# ------------------------------------------------------------------ analysis/eventrelated.py
def event_related(v, params=None, *, just_get_params=False, default_params=False, scan_list=None,
                  save=True, progress=None, stimvol=None, verbose=True):
    progress = progress or mlr.progress
    if params is None:
        group_name = view_get(v, "groupName")
        if mlr.eventrelated_dialog is not None:
            params = mlr.eventrelated_dialog(group_name, scan_list, default_params)
        else:
            params = event_related_gui(v, group_name, scan_list, use_default=default_params)
        if params is None:
            mlr.disp("eventRelated cancelled")
            return None
    params = check_eventrelated_params(params)
    if just_get_params:
        return params
    if "applyFiltering" not in params:
        params.applyFiltering = 0.0
    if not is_empty(params.get("inplaceConcat")) and bool(np.ravel(params.inplaceConcat)[0]):
        raise NotImplementedError("(eventRelated) inplaceConcat is handled by eventRelatedMultiple, "
                                  "which is not ported")

    group_name = params.groupName
    view_set(v, "groupName", group_name)
    n_scans = int(view_get(v, "nScans"))

    date_string = datestr_now()
    r2 = MatStruct()
    r2.name = "r2"
    r2.groupName = group_name
    r2.function = "eventRelated"
    r2.reconcileFunction = "defaultReconcileParams"
    r2.data = to_cell([None] * n_scans)
    r2.date = date_string
    r2.params = to_cell([None] * n_scans)
    r2.range = np.array([[0.0, 1.0]])
    r2.clip = np.array([[0.0, 1.0]])
    r2.colormap = hot(312)[-256:, :]
    r2.alpha = 1.0
    r2.colormapType = "setRangeToMax"
    r2.interrogator = "eventRelatedPlot"
    r2.mergeFunction = "defaultMergeParams"

    er_d = [None] * n_scans
    d = None
    for scan in [int(s) for s in np.ravel(np.asarray(params.scanNum, dtype=float))]:
        sp = _scan_param(params, scan)
        n_slices = int(view_get(v, "nSlices", scan))
        n_volumes = int(view_get(v, "nFrames", scan))
        dims = [int(x) for x in np.ravel(view_get(v, "dims", scan))[:3]]
        n_at_a_time, _, n_rows, precision = get_num_slices_at_a_time(n_volumes, dims)
        if n_rows != dims[0]:
            raise NotImplementedError("(eventRelated) maxBlocksize is too small to hold one slice; "
                                      "the row-by-row path is not ported. Raise the maxBlocksize "
                                      "preference.")
        ehdr = ehdrste = thisr2 = None
        this_stimvol = stimvol[scan] if isinstance(stimvol, dict) else stimvol
        if not is_empty(sp.get("preprocess")):
            raise NotImplementedError("(eventRelated) eventRelatedPreProcess is not ported; "
                                      "leave the preprocess field empty")
        if this_stimvol is None:
            from mrpytools.analysis.stimvol import get_stimvol
            sv = get_stimvol(load_scan(v, scan, None, 0), sp.stimvolVarInfo, v=v, scan=scan)
            this_stimvol, stim_names = sv.stimvol, sv.stimNames
        else:
            stim_names = to_cell([f"{i + 1}"
                                  for i in range(len(_as_stimvol_list(this_stimvol)))])
        if is_empty(this_stimvol):
            mlr.warn("No stim volumes found")
            return None
        first = 1
        while first <= n_slices:
            last = min(n_slices, first + n_at_a_time - 1)
            d = load_scan(v, scan, None, [first, last], precision)
            d.stimvol = this_stimvol
            d.stimNames = stim_names
            d = make_scm(d, int(np.ceil(float(sp.hdrlen) / d.tr)), bool(np.ravel(params.applyFiltering)[0]))
            d = get_r2(d, verbose=verbose)
            ehdr = d.ehdr if ehdr is None else np.concatenate((ehdr, d.ehdr), axis=2)
            ehdrste = d.ehdrste if ehdrste is None else np.concatenate((ehdrste, d.ehdrste), axis=2)
            thisr2 = d.r2 if thisr2 is None else np.concatenate((thisr2, d.r2), axis=2)
            progress(f"Event related analysis of scan {scan}", last / n_slices)
            first = last + 1

        d.ehdr = np.asarray(ehdr, dtype=np.float32)
        d.ehdrste = np.asarray(ehdrste, dtype=np.float32)
        d.r2 = np.asarray(thisr2, dtype=np.float32)
        dim = np.asarray(d.dim, dtype=float).reshape(1, -1)
        dim[0, :3] = d.r2.shape
        d.dim = dim

        _set_cell(r2, "data", scan, d.r2)
        _set_cell(r2, "params", scan, sp)
        keep = MatStruct()
        for f in ("ver", "filename", "filepath", "dim", "ehdr", "ehdrste", "nhdr", "hdrlen", "tr",
                  "stimvol", "stimNames", "scm", "expname", "fullpath"):
            keep[f] = d.get(f)
        er_d[scan - 1] = keep

    analysis = MatStruct()
    analysis.name = params.saveName
    analysis.type = "erAnal"
    analysis.groupName = group_name
    analysis.function = "eventRelated"
    analysis.reconcileFunction = "defaultReconcileParams"
    analysis.mergeFunction = "defaultMergeParams"
    analysis.guiFunction = "eventRelatedGUI"
    analysis.params = params
    analysis.overlays = r2
    analysis.curOverlay = 1.0
    analysis.date = date_string
    analysis.d = to_cell(er_d)
    view_set(v, "newAnalysis", analysis)
    mlr.refresh_display(view_get(v, "viewNum"))
    if save:
        from mrpytools.edit.filesave import save_analysis
        save_analysis(v, analysis.name, confirm=False)

    out = er_d[int(np.ravel(params.scanNum)[-1]) - 1]
    if out is not None:
        out = out.copy(deep=False)
        out.r2 = d.r2
    return out


# --------------------------------------------------------------------------- analysis/glm.py
def event_related_glm(v, params=None, *, just_get_params=False, default_params=False,
                      scan_list=None, save=True, progress=None, verbose=True, stimvol=None):
    progress = progress or mlr.progress
    if params is None:
        group_name = view_get(v, "groupName")
        if mlr.glm_dialog is not None:
            params = mlr.glm_dialog(group_name, scan_list, default_params)
        else:
            params = event_related_glm_gui(v, group_name, scan_list, use_default=default_params)
        if params is None:
            mlr.disp("eventRelatedGlm cancelled")
            return None
    if just_get_params:
        return params

    group_name = params.groupName
    view_set(v, "groupName", group_name)
    n_scans = int(view_get(v, "nScans"))
    scans = [int(s) for s in np.ravel(np.asarray(params.scanNum, dtype=float))]
    contrast = _parse_contrast(params, v, scans[0],
                               stimvol[scans[0]] if isinstance(stimvol, dict) else stimvol)

    date_string = datestr_now()
    r2 = MatStruct()
    r2.name = "r2" if contrast is None else "r2c"
    r2.groupName = group_name
    r2.function = "eventRelatedGlm"
    r2.reconcileFunction = "defaultReconcileParams"
    r2.data = to_cell([None] * n_scans)
    r2.date = date_string
    r2.params = to_cell([None] * n_scans)
    r2.range = np.array([[0.0, 1.0]])
    r2.clip = np.array([[0.0, 1.0]])
    r2.colormap = hot(312)[-256:, :]
    r2.alpha = 1.0
    r2.interrogator = "glmContrastPlot"
    r2.mergeFunction = "defaultMergeParams"

    amps = []
    if contrast is not None:
        for i in range(contrast.shape[0]):
            amp = MatStruct()
            for f in r2.fieldnames:
                amp[f] = r2[f]
            amp.name = "c " + num2str_row(contrast[i])
            amp.range = np.array([[-0.25, 0.25]])
            amp.clip = np.array([[-0.25, 0.25]])
            amp.colormap = hot(256)
            amp.data = to_cell([None] * n_scans)
            amp.params = to_cell([None] * n_scans)
            amps.append(amp)

    r2.colormapType = "setRangeToMax"

    er_d = [None] * n_scans
    d = None
    for scan in scans:
        sp = _scan_param(params, scan)
        n_slices = int(view_get(v, "nSlices", scan))
        n_volumes = int(view_get(v, "nFrames", scan))
        dims = [int(x) for x in np.ravel(view_get(v, "dims", scan))[:3]]
        n_at_a_time, _, n_rows, precision = get_num_slices_at_a_time(n_volumes, dims)
        if n_rows != dims[0]:
            raise NotImplementedError("(eventRelatedGlm) maxBlocksize is too small to hold one "
                                      "slice; the row-by-row path is not ported.")
        if not is_empty(sp.get("preprocess")):
            raise NotImplementedError("(eventRelatedGlm) eventRelatedPreProcess is not ported; "
                                      "leave the preprocess field empty")
        supersampling = float(np.ravel(params.trSupersampling)[0]) \
            if "trSupersampling" in params else 1.0

        from mrpytools.analysis.stimvol import get_stimvol
        base = load_scan(v, scan, None, 0)
        base.supersampling = supersampling
        this_stimvol = stimvol[scan] if isinstance(stimvol, dict) else stimvol
        if this_stimvol is None:
            base = get_stimvol(base, _stim_var(sp))
        else:
            base.stimvol = this_stimvol
            base.stimNames = to_cell([str(i + 1) for i in range(len(this_stimvol))])
        if is_empty(base.stimvol):
            mlr.warn("No stim volumes found")
            return None
        hrf = hrf_diff_gamma(base.tr / supersampling, params.hrfParams)

        ehdr = ehdrste = thisr2 = None
        first = 1
        while first <= n_slices:
            last = min(n_slices, first + n_at_a_time - 1)
            d = load_scan(v, scan, None, [first, last], precision)
            d.supersampling = supersampling
            d.impulse = 0.0
            d.stimvol, d.stimNames = base.stimvol, base.stimNames
            d = make_glm(d, hrf)
            if contrast is None:
                d = get_r2(d, verbose=verbose)
            else:
                if d.scm.shape[1] != contrast.shape[1] * hrf.shape[1]:
                    raise ValueError(f"contrast incompatible with scan {scan}")
                nhr = hrf.shape[1]
                c = np.zeros((contrast.shape[0] * nhr, contrast.shape[1] * nhr))
                for h in range(nhr):
                    c[h::nhr, h::nhr] = contrast
                d = get_glm_contrast(d, c)
            ehdr = d.ehdr if ehdr is None else np.concatenate((ehdr, d.ehdr), axis=2)
            ehdrste = d.ehdrste if ehdrste is None else np.concatenate((ehdrste, d.ehdrste), axis=2)
            thisr2 = d.r2 if thisr2 is None else np.concatenate((thisr2, d.r2), axis=2)
            progress(f"GLM analysis of scan {scan}", last / n_slices)
            first = last + 1

        d.ehdr = np.asarray(ehdr, dtype=np.float32)
        d.ehdrste = np.asarray(ehdrste, dtype=np.float32)
        d.r2 = np.asarray(thisr2, dtype=np.float32)
        dim = np.asarray(d.dim, dtype=float).reshape(1, -1)
        dim[0, :3] = d.r2.shape
        d.dim = dim

        _set_cell(r2, "data", scan, d.r2)
        _set_cell(r2, "params", scan, sp)

        stim_names = list(base.stimNames.ravel(order="F")) if hasattr(base.stimNames, "ravel") \
            else list(base.stimNames)
        if contrast is not None:
            temp = np.asarray(d.simulatedhrf)[:, 0]
            sc = float(temp.max() - temp.min())
            names = []
            for j in range(contrast.shape[0]):
                amp_data = np.asarray(d.ehdr)[:, :, :, j, 0] * sc
                _set_cell(amps[j], "data", scan, amp_data)
                clip = np.ravel(amps[j].clip).astype(float)
                if np.isfinite(amp_data).any():
                    amps[j].clip = np.array([[min(float(np.nanmin(amp_data)), clip[0]),
                                              max(clip[1], float(np.nanmax(amp_data)))]])
                _set_cell(amps[j], "params", scan, sp)
                nz = np.flatnonzero(contrast[j])
                if nz.size == 1:
                    names.append(str(stim_names[nz[0]]) if len(stim_names) > nz[0]
                                 else f"C_{nz[0] + 1}")
                else:
                    names.append("c " + num2str_row(contrast[j]))
                amps[j].name = names[j]
            stim_names = names

        keep = MatStruct()
        t = float(d.tr) * (0.5 + np.arange(np.asarray(d.simulatedhrf).shape[0]))
        keep.hrf = np.asarray(d.simulatedhrf)[t <= float(np.ravel(sp.hdrlen)[0]), :]
        keep.actualhrf = hrf
        keep.trsupersampling = supersampling
        for f in ("ver", "filename", "filepath", "dim", "ehdr", "ehdrste", "nhdr", "hdrlen",
                  "tr", "scm", "expname", "fullpath"):
            keep[f] = d.get(f)
        keep.stimNames = to_cell([str(n) for n in stim_names])
        keep.stimvol = to_cell([np.unique(np.ceil(np.asarray(s, dtype=float) / supersampling))
                                for s in base.stimvol])
        er_d[scan - 1] = keep

    analysis = MatStruct()
    analysis.name = params.saveName
    analysis.type = "glmAnal" if contrast is None else "glmcAnal"
    analysis.groupName = group_name
    analysis.function = "eventRelatedGlm"
    analysis.reconcileFunction = "defaultReconcileParams"
    analysis.mergeFunction = "defaultMergeParams"
    analysis.guiFunction = "eventRelatedGlmGUI"
    analysis.params = params
    analysis.date = date_string
    analysis.d = to_cell(er_d)
    view_set(v, "newAnalysis", analysis)
    view_set(v, "newOverlay", r2)
    for amp in amps:
        view_set(v, "newOverlay", amp)
    mlr.refresh_display(view_get(v, "viewNum"))
    if save:
        from mrpytools.edit.filesave import save_analysis
        save_analysis(v, analysis.name, confirm=False)
    out = er_d[scans[-1] - 1]
    if out is not None:
        out = out.copy(deep=False)
        out.r2 = d.r2
    return out


# ------------------------------------------------------------------------ analysis/tsstats.py
def time_series_stats(v, params=None, *, scan_list=None, default_params=False, save=True, progress=None):
    progress = progress or mlr.progress
    group_name = view_get(v, "groupName")
    if params is None:
        params = MatStruct()
        params.groupName = group_name
        gnum = view_get(v, "groupNum", group_name)
        n = int(view_get(v, "nScans", gnum))
        nvols = [int(view_get(v, "nVolumes", i)) for i in range(1, n + 1)]
        for i, k in enumerate(nvols, 1):
            if k <= 2:
                mlr.disp(f"(timeSeriesStats) Scan {group_name}:{i} has {k} volumes - need at least 2 volumes to run tSeriesStats")
        valid = [i for i, k in enumerate(nvols, 1) if k > 2]
        if not valid:
            mlr.disp("(timeSeriesStats) Could not find any scans to process")
            return None
        if scan_list is not None:
            chosen = list(scan_list)
        elif default_params:
            chosen = valid
        else:
            names = [f"{i}:{view_get(v, 'description', i, gnum)} ({view_get(v, 'tSeriesFile', i, gnum)})" for i in range(1, n + 1)]
            chosen = select_in_list("Select scans for timeSeriesStats", names, valid)
            if not chosen:
                return None
        params.scanList = np.asarray(chosen, dtype=float).reshape(1, -1)
    params = default_reconcile_params(params.groupName, params)[0]
    group_name = params.groupName
    group_num = view_get(v, "groupNum", group_name)
    if group_num != view_get(v, "currentGroup"):
        mlr.warn(f"Changing view to group: {group_name}")
        view_set(v, "currentGroup", group_num)
    n_scans = int(view_get(v, "nScans"))
    ovs = {nm: _overlay(nm, group_name, params, n_scans) for nm in OVERLAY_NAMES}
    for scan in [int(s) for s in np.ravel(params.scanList)]:
        dims = [int(x) for x in np.ravel(view_get(v, "dims", scan))[:3]]
        nx, ny, nz = dims
        out = {nm: np.full(dims, np.nan) for nm in OVERLAY_NAMES}
        junk, nfr = int(view_get(v, "junkframes", scan)), int(view_get(v, "nframes", scan))
        for z in range(1, nz + 1):
            ts = np.asarray(load_tseries(v, scan, z)).reshape(nx, ny, -1)
            mat = ts.reshape(nx * ny, -1, order="F").T[junk:junk + nfr]
            stats = compute_series_stats(mat)
            for nm, s in zip(OVERLAY_NAMES[:5], stats):
                out[nm][:, :, z - 1] = s.reshape(nx, ny, order="F")
            with np.errstate(divide="ignore", invalid="ignore"):
                out["meanDividedByStd"][:, :, z - 1] = (stats[0] / stats[2]).reshape(nx, ny, order="F")
            progress(f"Computing time-series statistics for Scan {scan}", z / nz)
        for nm in OVERLAY_NAMES:
            d = ovs[nm].data.copy()
            d[0, scan - 1] = out[nm]
            ovs[nm].data = d
    for nm in OVERLAY_NAMES:
        ovs[nm].range = _find_range(list(ovs[nm].data.ravel(order="F")))
    a = MatStruct()
    a.name = "timeSeriesStats"
    a.type = "timeSeriesStats"
    a.groupName = group_name
    a.function = "timeSeriesStats"
    a.guiFunction = "timeSeriesStatsGUI"
    a.params = params
    view_set(v, "newAnalysis", a)
    for nm in OVERLAY_NAMES:
        view_set(v, "newOverlay", ovs[nm])
    mlr.refresh_display(view_get(v, "viewNum"))
    if save:
        from mrpytools.edit.filesave import save_analysis
        save_analysis(v, a.name, confirm=False)
    return params
