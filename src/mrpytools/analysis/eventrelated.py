"""Event-related (deconvolution) analysis.

Ports ``Analysis/EventRelated/``: ``stimconv.m``, ``makescm.m``, ``getr2.m``, ``loadScan.m``,
``getNumSlicesAtATime.m`` and the ``eventRelated.m`` driver.

The analysis estimates, for every voxel, one hemodynamic response per stimulus type by least
squares: a stimulus convolution matrix (one column per condition x lag) is fitted to the
percent-signal-change time series, giving ``ehdr`` (the estimates), ``ehdrste`` (their standard
errors) and ``r2`` (variance accounted for), which becomes the analysis' single overlay.

Like MATLAB the time series is read a block of slices at a time so that a long concatenation
never has to fit in memory as doubles.
"""

from __future__ import annotations

import os

import numpy as np

from ..core.mlr import mlr
from ..core.mlrutil import datestr_now, hot
from ..core.prefs import get_pref
from ..core.view import to_cell, view_get, view_set
from ..io.matfile import MatStruct, is_empty
from ..mlab import as_cell_items, iscell, mround
from ..io.tseries import load_tseries

__all__ = ["stimconv", "make_scm", "get_r2", "load_scan", "event_related", "event_related_gui",
           "event_related_scan_params", "check_eventrelated_params", "get_num_slices_at_a_time",
           "default_eventrelated_params", "gethdr"]


# ----------------------------------------------------------------------------- stimconv.m
def stimconv(sig, n) -> np.ndarray:
    """``cmatrix = stimconv(sig,n)``: column *i* is ``sig`` delayed by *i* volumes (i = 0..n-1)."""
    sig = np.asarray(sig, dtype=float).ravel()
    length, n = sig.size, int(n)
    m = np.zeros((length, n))
    for i in range(n):
        m[i:, i] = sig[:length - i]
    return m


# ------------------------------------------------------------------------------- makescm.m
def make_scm(d, hdrlen=None, apply_filtering: bool = False, stimvol=None):
    """``d = makescm(d,<hdrlen>,<applyFiltering>)``: build the stimulus convolution matrix.

    Uses ``d.stimvol`` (1-based volume numbers per condition) and, when present,
    ``d.concatInfo.runTransition`` so that responses never spill over a run boundary.
    ``apply_filtering`` puts the columns through the same hipass filter / mean-vector projection
    that concatTSeries applied to the data, then removes each column's mean.
    Sets ``nhdr``, ``scm``, ``hdrlen`` and ``volumes``.
    """
    if stimvol is not None:
        d.stimvol = stimvol
    if hdrlen is None:
        hdrlen = int(d.hdrlen) if "hdrlen" in d and not is_empty(d.get("hdrlen")) else 25
    hdrlen = int(hdrlen)

    n_frames = d.get("nFrames") if "nFrames" in d else None
    if not is_empty(n_frames) and hdrlen > int(np.ravel(n_frames)[0]):
        raise ValueError(f"(makescm) Your hdrlen in volumes ({hdrlen}) is greater than the length of your "
                         f"scan ({int(np.ravel(n_frames)[0])}), perhaps framePeriod is set incorrectly?")

    stimvol = _as_stimvol_list(d.stimvol)
    concat = d.get("concatInfo") if "concatInfo" in d else None
    has_concat = "concatInfo" in d
    if is_empty(concat):
        run_transition = np.array([[1, int(np.ravel(d.dim)[-1])]], dtype=float)
    else:
        run_transition = np.atleast_2d(np.asarray(concat.runTransition, dtype=float))

    n_stim = len(stimvol)
    allscm = np.zeros((int(run_transition[-1, 1]), n_stim * hdrlen))
    for runnum in range(run_transition.shape[0]):
        first, last = int(run_transition[runnum, 0]), int(run_transition[runnum, 1])
        run_len = last - first + 1
        for stimnum, vols in enumerate(stimvol):
            stimarray = np.zeros(run_len)
            v = np.asarray(vols, dtype=float).ravel()
            v = v[(v >= first) & (v <= last)]
            stimarray[(v - first).astype(int)] = 1.0
            m = stimconv(stimarray, hdrlen)
            if apply_filtering and has_concat:
                if not is_empty(concat):
                    filt = _cell_item(concat.get("hipassfilter"), runnum)
                    if not is_empty(filt):
                        f = np.asarray(filt, dtype=float).ravel()
                        m = np.real(np.fft.ifft(np.fft.fft(m, axis=0) * f[:, None], axis=0))
                    proj = _cell_item(concat.get("projection"), runnum)
                    if not is_empty(proj):
                        smv = np.asarray(proj.sourceMeanVector, dtype=float).reshape(1, -1)
                        m = m - smv.T @ (smv @ m)
                m = m - m.mean(axis=0, keepdims=True)
            allscm[first - 1:last, stimnum * hdrlen:(stimnum + 1) * hdrlen] = m

    d.nhdr = float(n_stim)
    d.scm = allscm
    d.hdrlen = float(hdrlen)
    d.volumes = np.arange(1, int(np.ravel(d.dim)[-1]) + 1, dtype=float)
    return d


def _as_stimvol_list(stimvol) -> list[np.ndarray]:
    """A MATLAB cell array / list of stim volume vectors as a list of 1-D arrays."""
    if isinstance(stimvol, (list, tuple)):
        return [np.asarray(s, dtype=float).ravel() for s in stimvol]
    a = np.asarray(stimvol, dtype=object) if getattr(stimvol, "dtype", None) == object else None
    if a is not None:
        return [np.asarray(s, dtype=float).ravel() for s in a.ravel(order="F")]
    return [np.asarray(stimvol, dtype=float).ravel()]


def _cell_item(c, i):
    """``c{i+1}`` of a MATLAB cell array, or None."""
    if is_empty(c):
        return None
    if isinstance(c, (list, tuple)):
        return c[i] if i < len(c) else None
    if isinstance(c, np.ndarray) and c.dtype == object:
        flat = c.ravel(order="F")
        return flat[i] if i < flat.size else None
    return c


# ------------------------------------------------------------------- getNumSlicesAtATime.m
def get_num_slices_at_a_time(num_volumes, dims, precision="double"):
    """``[numSlicesAtATime rawNumSlices numRowsAtATime precision] = getNumSlicesAtATime(...)``.

    Always evaluates the fourth output (MATLAB only drops to single precision when the caller
    asks for it, and eventRelated does).
    """
    bytes_per_num = 4 if precision == "single" else 8
    dims = [int(x) for x in np.ravel(dims)]
    max_blocksize = get_pref("maxBlocksize")
    max_blocksize = 250000000 if is_empty(max_blocksize) else float(np.ravel(max_blocksize)[0])
    raw = max_blocksize / (bytes_per_num * num_volumes * dims[0] * dims[1])
    n_slices = max(1, int(np.floor(raw)))
    n_rows = max(int(mround(dims[0] * raw)), 2) if raw < 1 else dims[0]      # MATLAB round
    if n_rows == 2 and precision == "double":
        n_slices, raw, n_rows, _ = get_num_slices_at_a_time(num_volumes, dims, "single")
        mlr.disp(f"(getNumSlicesAtATime) Maximum blocksize of {int(max_blocksize)} for dimensions: "
                 f"[{dims[0]} {dims[1]} {dims[2]} {num_volumes}] reached. Switching to single precision.")
        return n_slices, raw, n_rows, "single"
    return n_slices, raw, n_rows, precision


# -------------------------------------------------------------------------------- getr2.m
def get_r2(d, verbose: bool = True, max_bytes: int = 400_000_000):
    """``d = getr2(d)``: least-squares hemodynamic response estimates for every voxel.

    Fits ``d.scm`` to each voxel's percent-signal-change time series and sets ``ehdr``
    (nx, ny, nz, nhdr, hdrlen), ``ehdrste`` (the same, scaled standard errors) and ``r2``.
    Voxels are done in chunks so the residual never exceeds roughly ``max_bytes``.
    """
    scm = np.asarray(d.scm, dtype=float)
    n_vol, n_cols = scm.shape
    cov = scm.T @ scm
    if np.linalg.matrix_rank(cov) == cov.shape[0]:
        inv_cov = np.linalg.inv(cov)
        precalc = inv_cov @ scm.T
        diag_inv_cov = np.diag(inv_cov).copy()
    else:
        if verbose:
            mlr.disp(f"(getr2) Design covariance matrix ({cov.shape[0]}x{cov.shape[1]}) is rank "
                     f"{np.linalg.matrix_rank(cov)}. Using pseudo-inverse to invert.")
        precalc = np.linalg.pinv(scm)
        diag_inv_cov = np.diag(np.linalg.pinv(cov)).copy()

    data = np.asarray(d.data)
    nx, ny, nz = (int(x) for x in data.shape[:3])
    volumes = np.asarray(d.volumes, dtype=int) - 1 if "volumes" in d else np.arange(data.shape[3])
    n_hdr, hdrlen = int(d.nhdr), int(d.hdrlen)
    n_vox = nx * ny * nz

    ehdr = np.empty((n_cols, n_vox))
    ehdrste = np.empty((n_cols, n_vox))
    r2 = np.empty(n_vox)
    chunk = max(1, int(max_bytes // (8 * n_vol * 3)))
    flat = data.reshape(n_vox, data.shape[3])
    with np.errstate(invalid="ignore", divide="ignore"):
        for start in range(0, n_vox, chunk):
            stop = min(n_vox, start + chunk)
            x = np.array(flat[start:stop][:, volumes].T, dtype=float, order="C")   # (n_vol, chunk)
            colmeans = x.mean(axis=0)
            x -= colmeans
            x *= 100.0
            x /= colmeans
            sst = np.einsum("ij,ij->j", x, x)
            e = precalc @ x
            x -= scm @ e                                                           # x is now the residual
            ssr = np.einsum("ij,ij->j", x, x)
            s2 = ssr / (n_vol - n_cols)
            ehdr[:, start:stop] = e
            ehdrste[:, start:stop] = np.sqrt(diag_inv_cov[:, None] * s2[None, :])
            r2[start:stop] = 1.0 - ssr / sst
            if verbose:
                mlr.progress("(getr2) Calculating r2", stop / n_vox)

    d.ehdr = np.moveaxis(ehdr.reshape(n_hdr, hdrlen, n_vox), 2, 0).reshape(nx, ny, nz, n_hdr, hdrlen)
    d.ehdrste = np.moveaxis(ehdrste.reshape(n_hdr, hdrlen, n_vox), 2, 0).reshape(nx, ny, nz, n_hdr, hdrlen)
    d.r2 = r2.reshape(nx, ny, nz)
    return d


# ------------------------------------------------------------------------------ loadScan.m
def load_scan(v, scan=None, group=None, slice_num=None, precision="double", x=None, y=None):
    """``d = loadScan(view,<scanNum>,<groupNum>,<sliceNum>,<precision>,<x>,<y>)``.

    ``slice_num`` is None for all slices, a ``[first, last]`` pair, or 0 to skip the data.
    Junk frames are removed. ``d.dicom`` is not set (viewGet 'dicom' is not ported).
    """
    if scan is None:
        scan = view_get(v, "curScan")
    if group is None:
        group = view_get(v, "curGroup")
    d = MatStruct()
    d.ver = 4.5
    d.scanNum = float(scan)
    d.groupNum = float(group)
    d.description = view_get(v, "description", scan, group)
    d.tr = float(view_get(v, "framePeriod", scan, group))
    d.voxelSize = view_get(v, "scanvoxelsize", scan, group)
    d.xform = view_get(v, "scanSform", scan, group)
    d.nFrames = float(view_get(v, "nFrames", scan, group))
    dim = np.ravel(np.asarray(view_get(v, "scanDims", scan, group), dtype=float))[:3]
    d.dim = np.append(dim, d.nFrames).reshape(1, -1)
    d.filename = view_get(v, "tseriesFile", scan, group)
    d.filepath = view_get(v, "tseriesPathStr", scan, group)
    d.expname = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(d.filepath))))
    d.fullpath = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(d.filepath))))
    d.volTrigRatio = view_get(v, "auxParam", "volTrigRatio", scan, group)

    junk = int(view_get(v, "junkframes", scan, group))
    if not (np.size(slice_num) == 1 and np.ravel(slice_num)[0] == 0):
        data = np.asarray(load_tseries(v, scan, slice_num, None, x, y, precision, group))
        d.dim = np.asarray(data.shape, dtype=float).reshape(1, -1)
        data = data[:, :, :, junk:junk + int(d.nFrames)]
        d.data = data
        d.dim[0, 3] = data.shape[3]
    else:
        d.data = None

    total_junk = view_get(v, "totalJunkedFrames", scan, group)
    if is_empty(total_junk):
        d.junkFrames = float(junk)
    else:
        tj = np.asarray(total_junk, dtype=float).copy().reshape(1, -1)
        tj[0, 0] += junk
        d.junkFrames = tj
    d.stimfile = view_get(v, "stimFile", scan, group)
    n_stimfiles = 0 if is_empty(d.stimfile) else len(d.stimfile)
    if np.size(d.junkFrames) != n_stimfiles and np.all(np.ravel(np.asarray(d.junkFrames)) == 0):
        mlr.disp("(loadScan) Setting total junk frames for all scans to 0")
        d.junkFrames = np.zeros((1, n_stimfiles))
    d.concatInfo = view_get(v, "concatInfo", scan, group)
    return d


# -------------------------------------------------------------------------------- gethdr.m
def gethdr(d, x, y=None, s=None):
    """``[hdr time hdrste] = gethdr(d,x,y,s)``: one voxel's estimates out of ``d.ehdr``.

    ``x`` may be a 3-element coordinate. Returns ``(hdr, time, hdrste)`` with ``hdr`` nhdr x hdrlen
    and ``time`` the mid-bin times in seconds (MATLAB's ``time = tr*(0:hdrlen-1) + tr/2``).
    For a GLM (``d.hrf`` present) the betas are turned into response curves, ``hdr*d.hrf'``,
    with ``hdrste = sqrt(hdrste.^2*(d.hrf.^2)')``, and hdrlen is the HRF's length.
    """
    if y is None and s is None:
        x, y, s = (int(c) for c in np.ravel(x)[:3])
    ehdr = np.asarray(d.ehdr)[int(x) - 1, int(y) - 1, int(s) - 1]
    ste = None
    if "ehdrste" in d and not is_empty(d.get("ehdrste")):
        ste = np.asarray(d.ehdrste)[int(x) - 1, int(y) - 1, int(s) - 1]
    hrf = d.get("hrf") if "hrf" in d else None
    if hrf is not None and not is_empty(hrf):
        h = np.asarray(hrf, dtype=float)
        h = h.reshape(-1, 1) if h.ndim == 1 else h                     # hrflen x ncomponents
        # nhdr x ncomponents (a saved file drops a trailing singleton component dimension)
        ehdr = np.asarray(ehdr, dtype=float).reshape(-1, h.shape[1]) @ h.T
        if ste is not None:
            ste = np.sqrt((np.asarray(ste, dtype=float).reshape(-1, h.shape[1]) ** 2) @ (h ** 2).T)
    tr = float(d.tr)
    time = tr * np.arange(np.asarray(ehdr).shape[-1]) + tr / 2.0
    return ehdr, time, ste


# ------------------------------------------------------------------------- eventRelated.m
def default_eventrelated_params(v, group_name=None, scan_list=None, hdrlen=25.0,
                                apply_filtering=True, save_name="erAnal"):
    """The params structure ``eventRelatedGUI`` would return with its defaults."""
    group_name = group_name or view_get(v, "groupName")
    group_num = view_get(v, "groupNum", group_name)
    n_scans = int(view_get(v, "nScans", group_num))
    scans = list(scan_list) if scan_list else list(range(1, n_scans + 1))
    scan_params = [None] * n_scans
    for s in scans:
        sp = MatStruct()
        sp.scan = f"{s}: {view_get(v, 'description', s, group_num)}"
        sp.description = f"Event related analysis of {group_name}: {s}"
        sp.hdrlen = float(hdrlen)
        sp.preprocess = ""
        sp.scanNum = float(s)
        sp.stimvolVarInfo = MatStruct(taskNum=1.0, segmentNum=1.0, varname="")
        scan_params[s - 1] = sp
    p = MatStruct()
    p.groupName = group_name
    p.saveName = save_name
    p.applyFiltering = 1.0 if apply_filtering else 0.0
    p.inplaceConcat = False
    p.scanNum = np.asarray(scans, dtype=float).reshape(1, -1)
    p.scanParams = to_cell(scan_params)
    return p


def _scan_param(params, scan):
    sp = params.scanParams
    if isinstance(sp, np.ndarray) and sp.dtype == object:
        return sp.ravel(order="F")[scan - 1]
    if isinstance(sp, (list, tuple)):
        return sp[scan - 1]
    return sp


# ------------------------------------------- eventRelatedGUI.m / getEventRelatedVarname.m
def event_related_scan_params(v, group_num, scan_nums, use_default=False, hdrlen=25.0,
                              segment_range=False):
    """``scanParams = getEventRelatedVarname(view,groupNum,scanNums,useDefault)``.

    One dialog per scan asking for the response length and which stimulus variable to analyse
    (the variable names are read out of the scan's mgl stimfiles). Returns a list as long as the
    group, with a :class:`MatStruct` for each analysed scan and None elsewhere, or None if
    cancelled. The per-scan ``taskNum``/``phaseNum``/``segmentNum``/``varname`` answers are
    collected into ``stimvolVarInfo``, which is what getStimvol wants.

    ``segment_range`` picks eventRelatedGlmGUI's variant, which always asks for a
    ``segmentBegin``/``segmentEnd`` pair (the stimulus then lasts from one segment to the other)
    instead of eventRelatedGUI's single ``segmentNum``.
    """
    from .stimvol import get_task_varnames
    group_name = view_get(v, "groupName", group_num)
    n_scans = int(view_get(v, "nScans", group_num))
    scan_params = [None] * n_scans
    scan_nums = [int(s) for s in np.ravel(np.asarray(scan_nums, dtype=float))]

    for i, scan in enumerate(scan_nums):
        info = [["scan", f"{scan}: {view_get(v, 'description', scan, group_num)}", "type=statictext",
                 "Description of scan to set parameters for (not editable)"],
                ["description", f"Event related analysis of {group_name}: {scan}",
                 "Description of the analysis"],
                ["hdrlen", float(hdrlen), "Length of response in seconds to calculate"],
                ["preprocess", "", "String of extra commands for preprocessing. Normally you will "
                 "not need to set anything here."]]
        stimfile = view_get(v, "stimFile", scan, group_num)
        if is_empty(stimfile):
            mlr.warn(f"No associated stimfile with scan {scan} in group {group_name}")
            return None
        sf = stimfile[0]
        if "mgl" in str(sf.filetype):
            tasks = _task_phases(sf.task)
            if "traces" in sf.myscreen and "segmentTrace" not in tasks[0][0]:
                raise NotImplementedError("(eventRelatedGUI) old-style stimtrace stimfiles are not "
                                          "ported (getStimvolFromTraces)")
            varnames, varnames_str = get_task_varnames(sf.task)
            if not varnames:
                raise ValueError("(eventRelatedGUI) No varnames found in stimfile")
            if len(tasks) > 1:
                info.append(["taskNum", list(range(1, len(tasks) + 1)), "type=popupmenu",
                             "The task you want to use"])
            max_phase = max(len(t) for t in tasks)
            max_seg = max((len(np.ravel(p.segmin)) for t in tasks for p in t), default=1)
            if max_phase > 1:
                info.append(["phaseNum", list(range(1, max_phase + 1)), "type=popupmenu",
                             "The phase of the task you want to use"])
            if segment_range:
                info.append(["segmentBegin", 1.0, "incdec=[-1 1]", f"minmax=[0 {max_seg}]",
                             "The segment of the trial from which your stimulus started"])
                info.append(["segmentEnd", float(max_seg), "incdec=[-1 1]", f"minmax=[0 {max_seg}]",
                             "The segment of the trial at which your stimulus ended"])
            elif max_seg > 1:
                info.append(["segmentNum", 1.0, "incdec=[-1 1]",
                             "The segment of the task you want to use"])
            info.append(["varname", varnames[0],
                         f"Analysis variables: {varnames_str}. Combine them with '_x_' for every "
                         "combination (e.g. location_x_orientation) or ',' for one set each"])
        if i == 0 and len(scan_nums) > 1:
            info.append(["sameForAll", 1, "type=checkbox",
                         "Use the same variable name for all analyses"])

        from ..core.paramsinfo import defaults_of, parse_params_info
        defaults = defaults_of(parse_params_info(info))
        answer = defaults if use_default else mlr.params_dialog(
            "Event Related Parameters", info, defaults, modal=True)
        if answer is None:
            return None
        sp = MatStruct()
        sp.scan = info[0][1]
        for k, val in dict(answer).items():
            sp[k] = val
        for k in ("taskNum", "phaseNum", "segmentNum", "segmentBegin", "segmentEnd", "hdrlen"):
            if k in sp and not isinstance(sp[k], float):      # popupmenus give strings
                sp[k] = float(np.ravel(np.asarray(sp[k], dtype=float))[0])
        sp.scanNum = float(scan)
        same_for_all = bool(sp.get("sameForAll")) if "sameForAll" in sp else False
        if "sameForAll" in sp:
            delattr(sp, "sameForAll")
        scan_params[scan - 1] = _with_stimvol_var_info(sp)
        if same_for_all:
            for other in scan_nums[1:]:
                copy_sp = scan_params[scan - 1].copy()
                copy_sp.scanNum = float(other)
                copy_sp.description = f"Event related analysis of {group_name}: {other}"
                scan_params[other - 1] = copy_sp
            break
    return scan_params


def _with_stimvol_var_info(sp):
    """checkEventRelatedParams: move the stimulus-selection fields into ``stimvolVarInfo``."""
    info = MatStruct()
    for f in ("phaseNum", "taskNum", "segmentNum", "segmentBegin", "segmentEnd", "varname",
              "stimtrace"):
        if f in sp:
            info[f] = sp[f]
            delattr(sp, f)
    sp.stimvolVarInfo = info
    return sp


def check_eventrelated_params(params):
    """``params = checkEventRelatedParams(params)`` (eventRelated.m): bring old params up to date.

    Old scanParams kept ``varname``/``taskNum``/``phaseNum``/``segmentNum``/``stimtrace`` as
    top-level fields; the current form collects them in ``stimvolVarInfo``. Called on every
    ``event_related`` run, so a params structure read back out of a saved analysis works.
    """
    if params is None or is_empty(params):
        mlr.disp("(eventRelated:checkEventRelatedParams) Empty params")
        return params
    for scan in [int(s) for s in np.ravel(np.asarray(params.scanNum, dtype=float))]:
        sp = _scan_param(params, scan)
        if sp is None or is_empty(sp):
            continue
        if "stimvolVarInfo" not in sp:
            _with_stimvol_var_info(sp)
            if is_empty(sp.stimvolVarInfo):
                # none of the usual fields were set - this should not happen
                mlr.disp("(eventRelated:checkEventRelatedParams) No mgl stimfile information "
                         "available.")
    return params


def _task_phases(task) -> list[list]:
    """``cellArray(task,2)``: the task as a list (tasks) of lists (phases)."""
    items = as_cell_items(task)
    if items and iscell(items[0]):
        return [as_cell_items(t) for t in items]
    return [items]


def event_related_gui(v, group_name=None, scan_list=None, use_default=False):
    """``params = eventRelatedGUI('groupName',...)``: group/saveName/filtering, scans, per-scan vars.

    Returns the params structure :func:`event_related` expects, or None if the user cancelled.
    """
    from ..roi.commands import select_in_list
    group_names = list(view_get(v, "groupNames"))
    if group_name and group_name in group_names:
        group_names.insert(0, group_names.pop(group_names.index(group_name)))
    info = [["groupName", group_names, "type=popupmenu",
             "Name of group from which to do eventRelated analysis"],
            ["saveName", "erAnal", "File name to try to save as"],
            ["applyFiltering", 1, "type=checkbox",
             "Apply the same filtering that was used before concatenation to the design matrix "
             "(the hipass filter and the projection done by concatTSeries)"]]
    from ..core.paramsinfo import defaults_of, parse_params_info
    defaults = defaults_of(parse_params_info(info))
    answer = defaults if use_default else mlr.params_dialog("Event Related Parameters", info,
                                                            defaults, modal=True)
    if answer is None:
        return None
    params = MatStruct()
    for k, val in dict(answer).items():
        params[k] = val
    params.inplaceConcat = False

    view_set(v, "groupName", params.groupName)
    group_num = view_get(v, "groupNum", params.groupName)
    n_scans = int(view_get(v, "nScans", group_num))
    if scan_list is not None:
        scans = [int(s) for s in np.ravel(np.asarray(scan_list, dtype=float))]
    elif use_default:
        scans = list(range(1, n_scans + 1))
    else:
        names = [f"{s}: {view_get(v, 'description', s, group_num)}" for s in range(1, n_scans + 1)]
        scans = select_in_list("Select Scans", names, list(range(1, n_scans + 1)))
    if not scans:
        return None
    params.scanNum = np.asarray(scans, dtype=float).reshape(1, -1)
    scan_params = event_related_scan_params(v, group_num, scans, use_default)
    if scan_params is None:
        return None
    params.scanParams = to_cell(scan_params)
    return params


def event_related(v, params=None, *, just_get_params=False, default_params=False, scan_list=None,
                  save=True, progress=None, stimvol=None, verbose=True):
    """``[view d] = eventRelated(view,params)``: run the event-related analysis and install it.

    ``stimvol`` lets a caller supply the stim volumes (a list of per-condition volume vectors, or
    a dict mapping scan number to one) instead of deriving them from the stimfiles; otherwise
    :func:`mrpytools.analysis.stimvol.get_stimvol` reads them from ``Etc``.
    Returns the ``d`` structure of the last scan (``None`` if cancelled).
    """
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
        # the stim volumes do not depend on which slices are loaded, so unlike MATLAB (which
        # recomputes an identical answer for every block) work them out once for the scan
        if this_stimvol is None:
            from .stimvol import get_stimvol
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
        from ..edit.filesave import save_analysis
        save_analysis(v, analysis.name, confirm=False)

    # a copy: copy.copy on a __slots__ class would share the field dict, so attaching r2 would
    # mutate the analysis that was just installed and saved
    out = er_d[int(np.ravel(params.scanNum)[-1]) - 1]
    if out is not None:
        out = out.copy(deep=False)
        out.r2 = d.r2
    return out


def _set_cell(overlay, field, scan, value):
    c = overlay[field]
    c = c.copy()
    c[0, scan - 1] = value
    overlay[field] = c
