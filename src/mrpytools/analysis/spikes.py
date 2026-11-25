"""Spike detection: ``Plot/mlrSpikeDetector.m``'s parameter dialog and ``calcSpikeInfo``, the
arithmetic of Plots > Spike detection (the figure and its controller are plot/spikes.py).

calcSpikeInfo looks for spiking artefacts: for each slice of a scan (junk frames removed) the
mean time course of the slice (in percent of its mean, ``sliceMeans``), then for every frame from
the fifth on (the first when the scan junks five frames or more) the amplitude of the 2-D Fourier
transform of the image, ``abs(fftshift(fft2(image)))`` with NaNs replaced by the image's mean.
Each Fourier component's mean and standard deviation across those frames -- or median and
interquartile range with ``useMedian`` -- give, per frame, the components that exceed
``criterion`` standard deviations above the mean: a spike of that slice and frame, with the
components' positions and z values. ``maxZvalue`` is the largest z of each slice and frame.

MATLAB loads the whole scan as double (a 7T scan of 120x120x52x168 is 1 GB); this reads and
computes one slice at a time -- the arithmetic per slice is the same -- and puts the spikes in
MATLAB's order (frame by frame, slice by slice within a frame).

The computation runs in three stages (core/jobs.py; notes/05 "An analysis runs in three
stages"): :func:`prepare_spike_detector`, :func:`compute_spike_detector` (a worker thread in the
GUI, with Cancel; MATLAB computes in its only thread) and :func:`install_spike_detector`, which
stores each scan's spikeInfo (viewSet 'spikeInfo') and saves the session, as MATLAB does.
:func:`calc_spike_info` is calcSpikeInfo itself for one scan, for scripts.
"""

from __future__ import annotations

import math
import re
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.jobs import Job, Messages, check_cancelled, never_cancelled
from ..core.mlr import mlr
from ..core.prefs import get_pref
from ..core.view import view_get, view_set
from ..io.matfile import MatStruct, is_empty
from ..io.tseries import read_tseries
from ..mlab import iqr, mcolon, nanmean, prctile

__all__ = ["DEFAULT_CRITERION", "SATURATION_FRAMES", "spike_detector_params", "calc_spike_info",
           "spike_info_from_slices", "slice_spikes", "SliceSpikes", "start_frame",
           "prepare_spike_detector", "compute_spike_detector", "install_spike_detector",
           "SpikeJob", "SpikeScan", "SpikeResult", "nanmean", "prctile", "iqr", "spike_rows",
           "spike_count", "spike_locations", "has_zvalues", "parse_scan_list"]

#: mlrSpikeDetector's default criterion (``if exist('criterion')~=1, criterion = 4``).
DEFAULT_CRITERION = 4.0
#: calcSpikeInfo skips the first frames of a scan that junks fewer than this many (saturation):
#: the statistics start at frame min(5, nFrames).
SATURATION_FRAMES = 5


# ==============================================================================================
# MATLAB's statistics, as calcSpikeInfo uses them: nanmean, prctile and iqr are mlab's (one
# implementation of each MATLAB built-in), re-exported here
# ==============================================================================================
def _std(x, axis):
    """``std(x, 0, dim)``: normalised by n-1; 0 for a single value (MATLAB), not NaN."""
    n = x.shape[axis]
    if n <= 1:
        return np.zeros(np.delete(x.shape, axis))
    return np.std(x, axis=axis, ddof=1)


def _max_ignoring_nan(x, axis):
    """MATLAB's ``max(x, [], dim)``: NaNs are ignored; NaN only where every value is NaN."""
    return np.fmax.reduce(x, axis=axis)


# ==============================================================================================
# calcSpikeInfo, one slice at a time
# ==============================================================================================
def start_frame(junk_frames, n_frames) -> int:
    """calcSpikeInfo's first frame of the statistics (1-based, after the junk frames):
    ``min(5, nFrames)`` when the scan junks fewer than 5 frames (saturation), else 1."""
    if int(junk_frames) < SATURATION_FRAMES:
        return min(SATURATION_FRAMES, int(n_frames))
    return 1


@dataclass(eq=False)
class SliceSpikes:
    """What calcSpikeInfo finds in one slice (:func:`slice_spikes`):

    * ``slice_means``: the slice's mean over x then y of each frame, in percent of its mean
      over frames (nFrames,);
    * ``max_z``: the largest z value of each frame from ``start`` on (nFrames - start + 1,);
    * ``spikes``: ``(frame, x, y, linear, z)`` for each frame with components above the
      criterion -- ``frame`` 1-based after the junk frames, ``x``/``y`` the components' 1-based
      row/column in the shifted spectrum and ``linear`` their 1-based linear index, in MATLAB's
      ``find`` order (down the columns), ``z`` their z values."""
    slice_means: np.ndarray
    max_z: np.ndarray
    spikes: list
    start: int


def slice_spikes(data, start, criterion, use_median=False) -> SliceSpikes:
    """calcSpikeInfo's arithmetic for one slice: ``data`` is nx x ny x nFrames (the slice's
    frames after the junk frames), ``start`` the first frame of the statistics
    (:func:`start_frame`). The same operations on the same values as MATLAB's loops over the
    whole scan."""
    data = np.asarray(data, dtype=float)
    if data.ndim == 2:
        data = data[:, :, None]
    nx, ny, nt = data.shape
    # sliceMeans(slicenum,:) = nanmean(nanmean(data(:,:,slicenum,:),1),2); then in percent
    means = nanmean(nanmean(data, axis=0), axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        slice_means = 100 * means / np.mean(means)
    # frames start..end: NaNs replaced by the image's mean, then abs(fftshift(fft2(.)))
    d = data[:, :, start - 1:]
    frame_means = nanmean(d.reshape(nx * ny, -1), axis=0)
    d = np.where(np.isnan(d), frame_means[None, None, :], d)
    amp = np.abs(np.fft.fftshift(np.fft.fft2(d, axes=(0, 1)), axes=(0, 1)))
    del d
    # the centre and spread of each component across frames
    if use_median:
        centre = np.median(amp, axis=2)
        spread = iqr(amp, axis=2)
    else:
        centre = np.mean(amp, axis=2)
        spread = _std(amp, axis=2)
    dev = amp - centre[:, :, None]
    del amp
    threshold = criterion * spread
    spikes = []
    for k in range(dev.shape[2]):
        above = dev[:, :, k] > threshold
        if not above.any():
            continue
        yy, xx = np.nonzero(above.T)                 # MATLAB's find: down the columns
        with np.errstate(invalid="ignore", divide="ignore"):
            z = dev[xx, yy, k] / spread[xx, yy]
        spikes.append((start + k, xx + 1, yy + 1, xx + 1 + yy * nx, z))
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = dev / spread[:, :, None]
    max_z = _max_ignoring_nan(ratio.reshape(nx * ny, -1), axis=0)
    return SliceSpikes(slice_means, max_z, spikes, int(start))


# ----------------------------------------------------------------------------------------------
# spikeInfo as MATLAB stores it (and our MAT reader returns it)
# ----------------------------------------------------------------------------------------------
def _mat_vector(values, column=False):
    """A MATLAB vector as the MAT reader represents it: [] -> None, 1x1 -> float, otherwise a
    (1, n) row or (n, 1) column of doubles."""
    v = np.asarray(values, dtype=float).ravel()
    if v.size == 0:
        return None
    if v.size == 1:
        return float(v[0])
    return v.reshape(-1, 1) if column else v.reshape(1, -1)


def spike_info_from_slices(slices, *, scan_num, group_num, filename, dims, n_frames,
                           criterion, messages=None):
    """calcSpikeInfo's spikeInfo struct from the per-slice results (a list of
    :class:`SliceSpikes`, slice 1 first): the fields in MATLAB's order -- scanNum, groupNum,
    filename, dim, n, slice, time, numspikes, spikelocs (a cell of structs with x, y, linear,
    zValue), criterion, sliceMeans (single), meanZvalue, maxZvalue -- with the spikes in
    MATLAB's order (frame, then slice) and MATLAB's messages (to ``messages`` -- a
    core.jobs.Messages -- or mlr.disp)."""
    say = messages.disp if messages is not None else mlr.disp
    nx, ny, nz = (int(x) for x in dims)
    found = []
    for z, s in enumerate(slices, 1):
        for frame, x, y, linear, zv in s.spikes:
            found.append((frame, z, x, y, linear, zv))
    found.sort(key=lambda t: (t[0], t[1]))            # (frame, slice) pairs are unique
    if found:
        say("======================================================")
        say("(mlrSpikeDetector) Found %i spikes at z>%.2f in scan %i, group %i"
            % (len(found), criterion, scan_num, group_num))
        say("======================================================")
    else:
        say("(mlrSpikeDetector) No spikes in scan %i, group %i" % (scan_num, group_num))
    start = slices[0].start if slices else 1
    info = MatStruct()
    info.scanNum = float(scan_num)
    info.groupNum = float(group_num)
    info.filename = filename
    info.dim = np.array([[nx, ny, nz, int(n_frames)]], dtype=float)
    info.n = float(len(found))
    info.slice = _mat_vector([f[1] for f in found])
    info.time = _mat_vector([f[0] for f in found])
    info.numspikes = _mat_vector([len(f[2]) for f in found])
    locs = np.empty((1, len(found)) if found else (0, 0), dtype=object)
    for i, (_, _, x, y, linear, zv) in enumerate(found):
        locs[0, i] = MatStruct(x=_mat_vector(x, column=True), y=_mat_vector(y, column=True),
                               linear=_mat_vector(linear, column=True),
                               zValue=_mat_vector(zv))
    info.spikelocs = locs
    info.criterion = float(criterion)
    info.sliceMeans = np.array([s.slice_means for s in slices], dtype=np.float32).reshape(
        nz, int(n_frames))
    info.meanZvalue = _mat_vector([np.mean(f[5]) for f in found])
    maxz = np.zeros((nz, int(n_frames)))
    for z, s in enumerate(slices):
        maxz[z, start - 1:] = s.max_z
    info.maxZvalue = maxz
    return info


# -- reading a spikeInfo whatever its origin (computed here, or read from a MATLAB session) -----
def spike_rows(info, name) -> np.ndarray:
    """A vector field of a spikeInfo (slice, time, numspikes, meanZvalue) as a 1-D float array
    ([] -> empty)."""
    x = info.get(name) if isinstance(info, MatStruct) else None
    if x is None or is_empty(x):
        return np.zeros(0)
    return np.ravel(np.asarray(x, dtype=float), order="F")


def spike_count(info) -> int:
    """spikeInfo.n."""
    n = info.get("n")
    return 0 if n is None or is_empty(n) else int(np.ravel(n)[0])


def spike_locations(info, k) -> MatStruct:
    """spikeInfo.spikelocs{k} (1-based)."""
    locs = info.spikelocs
    if isinstance(locs, np.ndarray) and locs.dtype == object:
        return locs.ravel(order="F")[k - 1]
    if isinstance(locs, (list, tuple)):
        return locs[k - 1]
    return locs                                    # (a lone struct)


def has_zvalues(info) -> bool:
    """``spikeInfo.n && isfield(spikeInfo.spikelocs{1},'zValue')``: an old spikeInfo (before
    mrTools stored the z values) has none."""
    return spike_count(info) > 0 and "zValue" in spike_locations(info, 1)


# ==============================================================================================
# the parameter dialog
# ==============================================================================================
_CRITERION_HELP = (
    "Criterion for spike detection. Spike detection works by computing the mean and standard "
    "deviation of each fourier component of the images across time. If a fourier component on "
    "any single volume exceeds criterion standard deviations of the mean, it is considered to "
    "be a spike. Default value is 4. i.e. A fourier component has to be 4 standard deviations "
    "greater from the mean to be considered to be a spike. This is a low threshold, but can be "
    "changed later on")
_MEDIAN_HELP = ("Use the median and interquartile range to calculate the center and spread of "
                "the data.  This is useful if the data are very noisy.")
_NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|[-+]?(?:inf|nan)"
_RANGE = re.compile(r"^(%s)(?::(%s))?(?::(%s))?$" % (_NUMBER, _NUMBER, _NUMBER), re.I)


def parse_scan_list(text, n) -> tuple:
    """The scans an include row names, as MATLAB's str2num would read the row: numbers and
    ranges ``a:b`` / ``a:d:b`` (brackets, commas and semicolons separate like spaces). Returns
    ``(scans, ignored)``: the distinct scan numbers 1 ... ``n`` in increasing order, and the
    entries that name no scan -- not a number, not finite (inf, nan), not an integer, or out of
    range -- as typed."""
    s = re.sub(r"\s*:\s*", ":", str(text or ""))
    scans, ignored = set(), []
    for tok in re.split(r"[\s,;\[\]]+", s):
        if not tok:
            continue
        m = _RANGE.match(tok)
        if m is None:
            ignored.append(tok)
            continue
        a, b, c = (None if g is None else float(g) for g in m.groups())
        if b is None:
            values = [a]
        else:
            start, step, stop = (a, 1.0, b) if c is None else (a, b, c)
            values = [float(x) for x in np.ravel(mcolon(start, step, stop))] \
                if all(math.isfinite(x) for x in (start, step, stop)) else [math.nan]
        good = [int(x) for x in values if math.isfinite(x) and x == int(x) and 1 <= x <= n]
        if len(good) < len(values) or not values:
            ignored.append(tok)
        scans.update(good)
    return sorted(scans), ignored


def spike_detector_params(v, group_num, scan_num, criterion=DEFAULT_CRITERION, *,
                          default_params=False):
    """mlrSpikeDetector's dialog ('mlrSpikeDetector params'): ``criterion``, ``useMedian`` and
    the scans to include (mrParamsDialogSelectScans' include checkboxes, here an ``include`` row
    of scan numbers and ranges such as ``1:3`` -- as Motion Compensation's -- listing every scan
    in its help; only ``scan_num`` at first, as MATLAB's includeList; entries that name no scan
    are ignored with a warning, :func:`parse_scan_list`). Returns a dict with ``criterion``,
    ``useMedian`` (0/1), ``include`` (0/1 per scan, as MATLAB's params.include) and
    ``scanList`` (the included scans), or None when cancelled or no scan is included.
    ``default_params``: no dialog."""
    group_num = int(group_num)
    n = int(view_get(v, "nScans", group_num) or 0)
    scans = "; ".join("%i: %s (%s)" % (i, view_get(v, "description", i, group_num),
                                       view_get(v, "tSeriesFile", i, group_num))
                      for i in range(1, n + 1))
    info = [["criterion", float(criterion), "incdec=[-1 1]", "minmax=[0 inf]", _CRITERION_HELP],
            ["useMedian", 0, "type=checkbox", _MEDIAN_HELP],
            ["include", "%i" % int(scan_num), "type=string",
             "Scans to include (scan numbers; a range as 1:3). Check this to include a "
             "particular scan: " + scans]]
    defaults = {"criterion": float(criterion), "useMedian": 0, "include": "%i" % int(scan_num)}
    out = dict(defaults) if default_params else mlr.ui.params_dialog(
        "mlrSpikeDetector params", info, defaults, modal=True)
    if out is None:
        return None
    chosen, ignored = parse_scan_list(out.get("include", ""), n)
    if ignored:
        mlr.warn("(mlrSpikeDetector) include: ignored %s (the scans are 1 to %i)"
                 % (", ".join(repr(t) for t in ignored), n))
    if not chosen:                             # ~any(params.include)
        return None
    return {"criterion": float(np.ravel(out["criterion"])[0]),
            "useMedian": 1 if out.get("useMedian") else 0,
            "include": [1 if i in chosen else 0 for i in range(1, n + 1)],
            "scanList": chosen}


# ==============================================================================================
# the three stages
# ==============================================================================================
@dataclass(eq=False)
class SpikeScan:
    """One scan of the job: what calcSpikeInfo reads with viewGet. ``filename`` None: the scan
    has no time series (calcSpikeInfo's 'Could not find scan')."""
    scan: int
    filename: Any = None
    path: Any = None
    dims: tuple = ()
    nslices: Any = None
    junk: int = 0
    nframes: int = 0
    total_frames: int = 0


@dataclass(eq=False, kw_only=True)
class SpikeJob(Job):
    """mlrSpikeDetector's job (core/jobs.py): the group, a :class:`SpikeScan` per included scan,
    the criterion and useMedian, the defaultPrecision preference; ``scan_num``, the scan whose
    spikeInfo the caller shows afterwards; ``save``: saveSession after storing."""
    group_num: int
    scans: list
    criterion: float
    use_median: bool = False
    precision: str = "double"
    scan_num: int = 1
    save: bool = True


@dataclass(eq=False)
class SpikeResult:
    """What :func:`compute_spike_detector` returns: ``infos[scan]``, the spikeInfo of each scan
    (None where the scan has no time series), in the job's scan order."""
    job: SpikeJob
    infos: dict


def prepare_spike_detector(v, params, *, group_num, scan_num=None, save=True):
    """The prepare stage (GUI thread): each included scan's file, dimensions, junk frames and
    frames, read with explicit group numbers. Changes nothing. Returns a :class:`SpikeJob`."""
    group_num = int(group_num)
    group_name = view_get(v, "groupName", group_num)
    scans = []
    for s in [int(x) for x in params["scanList"]]:
        filename = view_get(v, "tSeriesFile", s, group_num)
        if is_empty(filename):
            scans.append(SpikeScan(s))
            continue
        dims = tuple(int(x) for x in np.ravel(view_get(v, "dims", s, group_num))[:3])
        nframes = int(view_get(v, "nFrames", s, group_num))
        junk = int(view_get(v, "junkFrames", s, group_num))
        total = view_get(v, "totalFrames", s, group_num)
        total = junk + nframes if is_empty(total) else int(total)
        scans.append(SpikeScan(s, filename, view_get(v, "tseriesPathStr", s, group_num), dims,
                               view_get(v, "nSlices", s, group_num), junk, nframes,
                               max(total, junk + nframes)))
    return SpikeJob(group_name=group_name, group_num=group_num, scans=scans,
                    criterion=float(params["criterion"]),
                    use_median=bool(params.get("useMedian", 0)),
                    precision=get_pref("defaultPrecision") or "double",
                    scan_num=int(scans[0].scan if scan_num is None else scan_num), save=save)


def _scan_spike_info(job, s, progress, cancelled, done, total):
    """calcSpikeInfo for one :class:`SpikeScan` of ``job``, slice by slice."""
    nx, ny, nz = s.dims
    start = start_frame(s.junk, s.nframes)
    slices = []
    for z in range(1, nz + 1):
        check_cancelled(cancelled)
        data = read_tseries(s.path, z, [s.junk + 1, s.junk + s.nframes], precision=job.precision,
                            nslices=s.nslices, nframes=s.total_frames)
        data = np.asarray(data, dtype=float).reshape(nx, ny, s.nframes, order="F")
        slices.append(slice_spikes(data, start, job.criterion, job.use_median))
        progress((done + z / nz) / total,
                 "(mlrSpikeDetector) Looking for spikes in scan %i, slice %i" % (s.scan, z))
    return spike_info_from_slices(slices, scan_num=s.scan, group_num=job.group_num,
                                  filename=s.filename, dims=s.dims, n_frames=s.nframes,
                                  criterion=job.criterion, messages=job.messages)


def compute_spike_detector(job, progress, cancelled):
    """The compute stage: calcSpikeInfo for each scan of the job, reading one slice at a time
    (core/jobs.py: no mlr, no view). Polls ``cancelled()`` before each slice. Returns a
    :class:`SpikeResult`."""
    infos = {}
    total = max(len(job.scans), 1)
    for i, s in enumerate(job.scans):
        if s.filename is None:
            job.messages.disp("(mlrSpikeDetector) Could not find scan %i in group %i"
                              % (s.scan, job.group_num))
            infos[s.scan] = None
            continue
        infos[s.scan] = _scan_spike_info(job, s, progress, cancelled, i, total)
    return SpikeResult(job, infos)


def install_spike_detector(v, result):
    """The install stage (GUI thread): the view on the job's group (calcSpikeInfo's viewSet
    curGroup), each scan's spikeInfo stored (viewSet 'spikeInfo'), the session saved
    (saveSession; a SessionChangedError propagates). Returns the spikeInfo of the scan to show:
    the job's ``scan_num`` if it was computed, else the first scan computed (MATLAB's ``if
    ~ismember(scanNum,scanNums), scanNum = scanNums(1)``)."""
    job = result.job
    g = job.group_num
    if view_get(v, "currentGroup") != g:
        view_set(v, "curGroup", g)
    for s in job.scans:
        view_set(v, "spikeInfo", result.infos.get(s.scan), s.scan, g)
    if job.save:
        from ..core.mlr import save_session
        save_session()
    scans = [s.scan for s in job.scans]
    scan_num = job.scan_num if job.scan_num in scans else scans[0]
    return view_get(v, "spikeInfo", scan_num, g)


def calc_spike_info(v, scan_num, group_num, params, *, progress=None, cancelled=None,
                    messages=None):
    """``spikeInfo = calcSpikeInfo(v, scanNum, groupNum, params)`` (``params``: a dict or struct
    with criterion and useMedian): the spikeInfo of one scan, or None when the scan has no time
    series. Reads one slice at a time; changes nothing in the view (MATLAB's calcSpikeInfo sets
    the view's group: :func:`install_spike_detector` does). MATLAB's messages go to mlr.disp
    (or ``messages``)."""
    get = params.get if hasattr(params, "get") else (lambda k, d=None: getattr(params, k, d))
    p = {"criterion": float(get("criterion", DEFAULT_CRITERION)),
         "useMedian": get("useMedian", 0), "scanList": [int(scan_num)]}
    job = prepare_spike_detector(v, p, group_num=group_num, scan_num=scan_num, save=False)
    own = messages is None
    if not own:
        job.messages = messages
    try:
        result = compute_spike_detector(job, progress or (lambda f=None, t=None: None),
                                        cancelled or never_cancelled)
    finally:
        if own:
            job.messages.replay()
    return result.infos[int(scan_num)]
