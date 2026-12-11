"""Edit > Scan > Edit Stimfile: mgl's ``task/editStimfile.m`` ("GUI to view and edit stimfiles"),
which mrLoadRetGUI.m:2773 editStimfileMenuItem_Callback calls with the view.

The window shows an mgl stimfile as time courses: the volume (acquisition) trace with every
tenth volume numbered and the selected volume marked in red, and below it the segment traces of
the tasks with the volume each trial started in -- and, for a Varian scan whose fid directory
holds a physiology ``.car`` file, five more rows: the trigger channel, the acquisition pulses,
the two button channels, respiration and the cardiac channel (io/varian.py reads those files). A
modeless dialog steps through the scan's stimfiles (all those of a concatenation or of a whole
group), selects the volume shown in red, deletes it -- a spurious acquisition pulse that would
shift every later trial by a volume -- exports the stimfile, and saves it after a backup.

* :func:`edit_stimfile` is ``editStimfile(v)`` / ``editStimfile(v,'group=Raw')`` /
  ``editStimfile(v,'scanNum=3','groupNum=Concatenation')`` / ``editStimfile('120731_stim01')``
  / ``editStimfile(name,'carFilename=120731-07.car')``; :func:`edit_stimfile_command` is the menu
  item.
* :class:`EditStimfile` holds MATLAB's global ``gEditStimfile`` and has its callbacks:
  :meth:`~EditStimfile.dialog_callback` (editStimfileParamsCallback),
  :meth:`~EditStimfile.delete_volume` (editStimfileDeleteVolume), :meth:`~EditStimfile.export`
  (editStimfileExport), :meth:`~EditStimfile.save` (editStimfileSave), :meth:`~EditStimfile.spec`
  (editStimfileUpdateDisp: the figure as a FigureSpec) and :meth:`~EditStimfile.on_click` (the
  figure's zoom: a click zooms in around the point, Shift-, Alt- or right-click out, a double
  click back to the whole run; every row shows the same time range, as zoomCallback sets it).
* The pieces it calls: :func:`make_traces` (mgl's makeTraces.m: the traces and the time of
  every screen refresh from ``myscreen.events``), :func:`get_edges` (getedges), :func:`
  get_smooth_color` (getSmoothColor), :func:`get_vol_event`, :func:`trigger_extra` and
  :func:`disp_str` (the figure's title, makeDispStr).

What is fixed or changed on purpose (docs/differences.md, "Edit > Scan > Edit Stimfile"; ``matlab=
True`` reproduces the data errors): MATLAB runs makeTraces on a time vector makeTraces already made
-- at Delete volume, and at loading a stimfile saved with its traces (myscreen.makeTraces = 1, or
saved by MATLAB's editStimfile) --, whose ramp then starts at 0: the refreshes after the run's last
event get wrong times (stimfile 17 of the 7T event-related session: its segment row draws a line
back over its last half minute; 2 to 81 ticks, 1.5 to 127 s back, in that session's ten runs), and
when no event is at tick 1 every time after tick 1 becomes seconds since the stimulus computer
started; the port makes the traces from the file's own time base (its start time, or the time of
every tick: :func:`file_tick_times`). Save writes only the fields an edit changes
(``myscreen.events`` and ``myscreen.volnum`` -- and the stimfile's own ``traces`` and tick-time
vector made again when it holds them) into the file and keeps every other byte, where MATLAB saves
the whole struct with makeTraces' ``traces`` and time vector. Save asks before it writes -- No
preselected --, names the backup and the file in its question, makes the backup as a hard link (or
an exclusive copy) only after the new file is written and checked, never overwrites an earlier
backup, and moves the new file over the stimfile, which keeps its name throughout. There is no
MATLAB workspace: Export keeps the struct in :data:`workspace` and saves it as a MAT file of the
variable ``stimfile`` where the user chooses. MATLAB's crashes (a volume number that is not a whole
number, the last volume deleted, two stimfiles of the same name, the save question closed, a
segment trace that never changed, a stimfile without traceNames, a stimfile load cannot read) are
fixed.
"""

from __future__ import annotations

import datetime as _dt
import filecmp
import hashlib
import os
import re
import shutil
import tempfile

import numpy as np

from .. import mlab
from ..core.mlr import mlr
from ..core.mlrutil import get_last_dir, setext, stripext
from ..io.matfile import MatStruct, is_empty, loadmat
from .figure import BLACK, RED, FigureSpec, Panel, Text, Trace

__all__ = ["edit_stimfile", "edit_stimfile_command", "EditStimfile", "make_traces", "get_edges",
           "get_smooth_color", "get_vol_event", "trigger_extra", "disp_str", "task_filenames",
           "delete_event", "datenum", "auto_limits", "AUTO_INTERVALS", "file_tick_times",
           "workspace", "WINDOW",
           "DIALOG_TITLE"]

#: mlrSmartfig('editStimfile'): the named window.
WINDOW = "editStimfile"
#: mrParamsDialog(paramsInfo,'Edit Stimfile').
DIALOG_TITLE = "Edit Stimfile"
#: MATLAB's base workspace, which Export assigns the variable 'stimfile' in (assignin('base',
#: 'stimfile',stimfile)): read it from a Python console running the GUI or a script.
workspace: dict = {}

_OPEN = None                     # the editor shown (MATLAB's single global gEditStimfile)


# ==============================================================================================
# small MATLAB pieces
# ==============================================================================================
def _num(x) -> float:
    """A MATLAB scalar as a Python float (the first element of an array)."""
    a = np.ravel(np.asarray(x, dtype=float))
    return float(a[0]) if a.size else float("nan")


def _vec(x) -> np.ndarray:
    """A numeric value as a 1-D float array (MATLAB's linear order)."""
    if x is None:
        return np.zeros(0)
    return np.ravel(np.asarray(x, dtype=float), order="F")


def _row(a) -> np.ndarray:
    return np.asarray(a, dtype=float).reshape(1, -1)


def cell_array(x) -> list:
    """mrUtilities' cellArray(var): a cell's elements, or a lone value as a one-element list; []
    gives []."""
    return mlab.as_cell_items(x) if not (isinstance(x, str) and x == "") else []


_MONTHS = {m: i for i, m in enumerate(("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug",
                                         "sep", "oct", "nov", "dec"), 1)}


def datenum(text) -> float:
    """MATLAB ``datenum`` of a ``datestr(clock)`` string ('04-Dec-2026 16:03:17', what mgl's
    endScreen stores in myscreen.endtime): days since year 0 -- datenum(1,1,1) is 367 -- with the
    time of day as the fraction. (makeTraces takes it for myscreen.endtimeSecs when the stimfile
    lacks that field: a number of days where seconds since the computer started are meant, which
    MATLAB does too.)"""
    m = re.fullmatch(r"\s*(\d{1,2})-([A-Za-z]{3})-(\d{4})(?:\s+(\d{1,2}):(\d{2}):(\d{2}))?\s*",
                     str(text))
    if m is None or m.group(2).lower() not in _MONTHS:
        raise ValueError(f"(makeTraces) cannot read the date {text!r} (datestr(clock) format "
                         f"'dd-mmm-yyyy HH:MM:SS')")
    d = _dt.date(int(m.group(3)), _MONTHS[m.group(2).lower()], int(m.group(1)))
    h, mi, s = (int(m.group(k)) if m.group(k) else 0 for k in (4, 5, 6))
    return d.toordinal() + 366 + (h * 3600 + mi * 60 + s) / 86400.0


def get_edges(timeseries, cutoff, dilation=1) -> MatStruct:
    """getedges(timeseries, cutoff, dilation) (editStimfile.m's own copy, the same as
    jgMatlab/getedges.m): where ``timeseries`` goes above ``cutoff`` -- below it when ``cutoff``
    is negative --, as 1-based sample numbers. Fields as MATLAB's: ``cutofftimes`` (logical),
    ``rising`` and ``falling`` (the first and last sample of each run, float rows), ``n``,
    ``dilated`` (the runs widened by ``dilation`` samples), ``completeN`` and ``len``; without a
    sample past the cutoff only ``cutofftimes``, empty ``rising`` / ``falling``, ``n`` 0 and
    ``dilated``. A first sample already past the cutoff counts as a rising edge (MATLAB's)."""
    ts = _vec(timeseries)
    cutoff = _num(cutoff)
    with np.errstate(invalid="ignore"):
        cut = ts < cutoff if cutoff < 0 else ts > cutoff
    e = MatStruct()
    e.cutofftimes = cut.reshape(1, -1)
    f = np.flatnonzero(cut) + 1                          # find(cutofftimes), 1-based
    if f.size == 0:
        e.rising = np.zeros((1, 0))
        e.falling = np.zeros((1, 0))
        e.n = 0.0
        e.dilated = e.cutofftimes.copy()
        return e
    gaps = np.flatnonzero(np.diff(f) > 1) + 1            # find(diff(find(cutofftimes)) > 1)
    rising = np.concatenate([[0], gaps]) + 1             # positions in f, 1-based
    falling = np.concatenate([gaps, [f.size]])
    falling = falling[:rising.size]
    e.rising = _row(f[rising - 1])
    e.falling = _row(f[falling - 1])
    dil = cut.copy()
    dr = np.maximum(e.rising.ravel() - dilation, 1).astype(int)
    df = np.minimum(e.falling.ravel() + dilation, ts.size).astype(int)
    for a, b in zip(dr, df):
        dil[a - 1:b] = True
    e.dilated = dil.reshape(1, -1)
    e.n = float(rising.size)
    complete = min(e.rising.size, e.falling.size)
    e.completeN = float(complete)
    e.len = _row(e.falling.ravel()[:complete] - e.rising.ravel()[:complete])
    return e


def get_smooth_color(color_num, total_colors=256, color_map="gray", skip_range=None) -> tuple:
    """mrUtilities' getSmoothColor(colorNum, totalColors, colorMap, skipRange): colour
    ``color_num`` of ``total_colors`` taken smoothly from a colormap ('gray' -- whose top 20%
    are skipped unless ``skip_range`` says otherwise --, 'hsv', 'hot', ... or an N x 3 array,
    resampled linearly). Out of range: gray (0.5, 0.5, 0.5) after MATLAB's message."""
    if skip_range is None:
        skip_range = 0.8 if (isinstance(color_map, str) and color_map == "gray") else 1.0
    total = int(total_colors)
    if skip_range > 0:
        table_len = int(np.ceil(total * ((1 - skip_range) + 1)))
    else:
        table_len = int(np.ceil(total * ((1 + skip_range) + 1)))
    if isinstance(color_map, str):
        if color_map not in ("hsv", "gray", "pink", "cool", "bone", "copper", "flag", "hot",
                             "jet"):
            mlr.disp("(getSmoothColor) Unknown colormap function %s" % color_map)
            return (0.5, 0.5, 0.5)
        colors = getattr(mlab, color_map)(table_len)
    else:
        cm = np.asarray(color_map, dtype=float)
        if cm.shape[0] != table_len:
            if cm.shape[0] == 1:
                colors = np.repeat(cm, table_len, axis=0)
            else:
                old = np.linspace(0.0, 1.0, cm.shape[0])
                new = np.linspace(0.0, 1.0, table_len)
                colors = np.column_stack([np.interp(new, old, cm[:, k]) for k in range(3)])
        else:
            colors = cm
    if skip_range <= 0:
        colors = colors[-total:]
    if 1 <= color_num <= total:
        return tuple(float(c) for c in colors[int(color_num) - 1])
    mlr.disp("(getSmoothColor) Color %i out of bounds [1 %i]" % (int(color_num), total))
    return (0.5, 0.5, 0.5)


#: The most tick intervals MATLAB's automatic y limits span in a row of editStimfile's figure, by
#: its number of rows (two; seven with a car file): :func:`auto_limits`' ``max_intervals``.
#: Modelled from editstimfile_check (R2025b, a 559 x 481 figure): the two-row figure's segment
#: row (data 0..13) got [0 15] -- a step of 5, so 3 to 6 intervals fit in that axes (4 is
#: assumed) --, and the seven-row figure's axes are a quarter as high (subplot's geometry), so
#: at most one interval fits there: the segment row got [0 13] (one interval of 20 would end on
#: ticks 0 and 20: the data's own range instead), respiration (-400..400) [-500 500] (two
#: intervals, the fewest any step gives across zero), the buttons and the cardiac channel the
#: data's range, which ends on ticks.
AUTO_INTERVALS = {2: 4, 7: 1}


def auto_limits(lo, hi, max_intervals=4) -> tuple:
    """MATLAB's automatic axis limits ('tickaligned', R2021a and later) of data from ``lo`` to
    ``hi``, modelled: rounded outward to the ticks of the smallest step -- 1, 2 or 5 times a
    power of ten -- that gives at most ``max_intervals`` intervals; where no step gives so few
    (data on both sides of zero need two), the smallest step that gives the fewest; and when
    that is a single interval -- ticks only at the two ends -- the data's own range (a tight
    limit: editStimfile's segment row of 0..13 in a seven-row figure gets [0 13], not [0 20]).
    No range, v to v: [v-1, v+1]. (:data:`AUTO_INTERVALS` gives ``max_intervals`` for
    editStimfile's figure.)"""
    lo, hi = float(lo), float(hi)
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return (0.0, 1.0)
    if hi <= lo:
        return (lo - 1.0, hi + 1.0)
    tol = 1e-9 * (hi - lo)                               # (a limit on a tick, but for rounding)
    top = max(abs(lo), abs(hi), hi - lo)
    k = int(np.floor(np.log10(hi - lo))) - 2
    fewest = None                                        # (intervals, first, last, m, k)
    while True:
        for m in (1, 2, 5):
            step = _decimal(m, k)
            a, b = np.floor(lo / step), np.ceil(hi / step)
            if (a + 1) * step - lo <= tol:
                a += 1
            if hi - (b - 1) * step <= tol:
                b -= 1
            if fewest is None or b - a < fewest[0]:
                fewest = (b - a, a, b, m, k)
            if b - a <= max_intervals:
                return _tick_limits(lo, hi, a, b, m, k)
        if step > 10.0 * top:                            # (the fewest intervals reached)
            return _tick_limits(lo, hi, *fewest[1:])
        k += 1


def _decimal(n, k) -> float:
    """``n * 10^k`` as the double nearest to it (``0.3``, not ``3 * 0.1``)."""
    return float(n * 10.0 ** k) if k >= 0 else float(n / 10.0 ** (-k))


def _tick_limits(lo, hi, a, b, m, k) -> tuple:
    """auto_limits' result: the ticks ``a`` and ``b`` times the step ``m * 10^k``, or the
    data's range for one interval."""
    if b - a <= 1:
        return (lo, hi)
    return (_decimal(int(a) * m, k) + 0.0, _decimal(int(b) * m, k) + 0.0)


# ==============================================================================================
# makeTraces (mgl/task/makeTraces.m)
# ==============================================================================================
def _assign(arr, lo, hi, values, what):
    """MATLAB's ``arr(lo:hi) = values`` on a 1-D array (1-based, inclusive): the array grows
    with zeros when ``hi`` is past its end; ``values`` must have ``hi-lo+1`` elements (a scalar
    fills the range). Returns the (possibly new) array."""
    values = np.ravel(np.asarray(values, dtype=float))
    count = max(hi - lo + 1, 0)
    if values.size != count and values.size != 1:
        raise ValueError(f"(makeTraces) {what}: {values.size} values for {count} elements "
                         f"(MATLAB: the number of elements must be the same)")
    if count == 0:
        return arr
    if hi > arr.size:
        arr = np.concatenate([arr, np.zeros(hi - arr.size)])
    arr[lo - 1:hi] = values
    return arr


def _fixed_ticknum(ticknum_all, ev_time, n, fps, i) -> float:
    """makeTraces.m:47-57: the tick number of event ``i`` (0-based) -- a NaN one (a volume spoofed
    after the end of the original stimfile) worked out from the last event of the run that has
    one: its tick plus the time between them in frames."""
    ticknum = ticknum_all[i]
    if not np.isnan(ticknum):
        return float(ticknum)
    good = np.flatnonzero(~np.isnan(ticknum_all[:n]))
    if good.size == 0:
        raise ValueError("(makeTraces) every event's tick number is NaN")
    last_good = good[-1]
    return float(ticknum_all[last_good] + float(mlab.mround(
        (ev_time[i] - ev_time[last_good]) * fps)))


def make_traces(myscreen, *, verbose=False, disp=None, tick_times=None) -> MatStruct:
    """mgl's ``myscreen = makeTraces(myscreen)``: a copy of ``myscreen`` (the original is not
    changed) with ``traces`` -- one row per trace number, the value each trace held at every
    screen refresh (tick): an event sets its trace from its tick on, or only at its tick when
    ``events.force`` -- and ``time``, the time of every tick: a straight ramp from ``time(1)`` to
    ``endtimeSecs``, then, between consecutive events, a straight line from one event's time to
    the next one's; finally made to start at 0. The event arrays are cut to ``events.n``. A NaN
    tick number (spoofed volumes) is worked out from the last event that has one, as MATLAB
    does (from the last such event of the run, after the message). ``endtimeSecs`` missing:
    MATLAB's ``datenum(myscreen.endtime)`` (days, not seconds -- kept).

    ``tick_times`` (not MATLAB's): the time of every tick, already known -- :func:`file_tick_times`
    of a stimfile whose ``time`` makeTraces made before --, taken in place of the ramp
    (makeTraces.m:33); the events still set the times from tick 1 to the last event's tick, and
    the ticks after the last event keep theirs."""
    disp = disp or mlr.disp
    ms = myscreen.copy(deep=False)
    if "endtimeSecs" not in ms:
        ms.endtimeSecs = datenum(ms.endtime)
    if "events" not in ms:
        return ms
    ev = ms.events.copy(deep=False)
    maxtick = int(_num(ms.tick))
    if tick_times is not None:
        time = _vec(tick_times).copy()
    else:
        time = _vec(ms.time).copy()
        end = _num(ms.endtimeSecs)
        if maxtick > 2:
            ramp = mlab.mcolon(time[0], (end - time[0]) / (maxtick - 2), end)
            time = _assign(time, 2, maxtick, ramp, "myscreen.time(2:maxtick)")
    n = int(_num(ev.n))
    tracenum_all = _vec(ev.tracenum)
    tracenum = tracenum_all[:n]
    data = _vec(ev.data)[:n]
    ticknum_all = _vec(ev.ticknum)
    ev_time = _vec(ev.time)[:n]
    force = _vec(ev.force) if "force" in ev else np.zeros(n)
    nrows = int(np.max(tracenum_all)) if tracenum_all.size else 0
    traces = np.zeros((nrows, maxtick))
    fps = _num(ms.framesPerSecond) if "framesPerSecond" in ms else float("nan")
    lastticknum = 1
    for i in range(n):
        ticknum = ticknum_all[i]
        if np.isnan(ticknum):
            ticknum = _fixed_ticknum(ticknum_all, ev_time, n, fps, i)
            disp("(makeTraces) Fixing bad ticknum for event %i: %s"
                 % (i + 1, mlab.sprintf_i(ticknum)))
        ticknum = int(ticknum)
        if ticknum < 1:
            raise ValueError("(makeTraces) event %i has tick number %i (MATLAB: index must be a "
                             "positive integer)" % (i + 1, ticknum))
        row = int(tracenum[i])
        if i < force.size and force[i]:
            # traces(tracenum, ticknum) = data: MATLAB grows the matrix for a tick past its end
            if row > traces.shape[0] or ticknum > traces.shape[1]:
                traces = np.pad(traces, ((0, max(row - traces.shape[0], 0)),
                                         (0, max(ticknum - traces.shape[1], 0))))
            traces[row - 1, ticknum - 1] = data[i]
        elif ticknum <= maxtick:
            # traces(tracenum, ticknum:maxtick) = data (an empty range past maxtick: nothing)
            if row > traces.shape[0]:
                traces = np.pad(traces, ((0, row - traces.shape[0]), (0, 0)))
            traces[row - 1, ticknum - 1:maxtick] = data[i]
        thistime = ev_time[i]
        lasttime = time[lastticknum - 1]
        if lastticknum == ticknum:
            timetrace = np.array([thistime])
        elif (lasttime - thistime) != 0:
            timetrace = mlab.mcolon(lasttime, (thistime - lasttime) / (ticknum - lastticknum),
                                    thistime)
        else:
            timetrace = np.full(max(ticknum - lastticknum + 1, 0), lasttime)
        time = _assign(time, lastticknum, ticknum, timetrace,
                       "myscreen.time(lastticknum:ticknum)")
        lastticknum = ticknum
    for name in ("tracenum", "data", "ticknum", "volnum", "time"):
        if name in ev:
            ev[name] = _row(_vec(ev[name])[:n])
    ms.events = ev
    ms.traces = traces
    ms.time = _row(time - time[0])
    return ms


def file_tick_times(myscreen, *, tol=1e-6):
    """The time of every tick of a stimfile whose ``myscreen.time`` makeTraces made before -- one
    recorded with ``myscreen.makeTraces = 1`` (endTask.m:25 -> endScreen.m:56-57) or saved by
    MATLAB's editStimfile (editStimfile.m:194) --: that vector, which starts at 0
    (makeTraces.m:92), plus the time of tick 1. makeTraces gives the tick of every event the
    time of the last event at that tick, so the time of tick 1 is the last event's time less the
    vector's value at its tick. For :func:`make_traces`' ``tick_times``: makeTraces run again on
    the vector itself starts its ramp at 0 instead of the run's start (makeTraces.m:33).

    None for a stimfile whose ``time`` is one number (the start time mgl saves, from which
    makeTraces works) and for a vector that does not agree with the events: shorter than
    ``myscreen.tick`` ticks (makeTraces' ramp covers them all), the time at an event's tick --
    the event the last at its tick -- more than ``tol`` seconds from the event's own time, or an
    event past the vector's end."""
    t = _vec(myscreen.get("time"))
    if t.size < 2 or "events" not in myscreen:
        return None
    ev = myscreen.events
    try:
        if "tick" in myscreen and t.size < int(_num(myscreen.tick)):
            return None
        n = int(_num(ev.n))
        ticknum_all = _vec(ev.ticknum)
        ev_time = _vec(ev.time)[:n]
        fps = _num(myscreen.framesPerSecond) if "framesPerSecond" in myscreen else float("nan")
        ticks = np.array([_fixed_ticknum(ticknum_all, ev_time, n, fps, i) for i in range(n)])
    except (AttributeError, KeyError, ValueError, IndexError, TypeError):
        return None
    if n < 1 or ev_time.size != n or not np.all(np.isfinite(ticks)):
        return None
    ticks = ticks.astype(np.int64)
    if ticks.min() < 1 or ticks.max() > t.size:
        return None
    _, first_from_end = np.unique(ticks[::-1], return_index=True)
    last = n - 1 - first_from_end                         # the last event at each tick
    t0 = ev_time[n - 1] - t[ticks[n - 1] - 1]
    with np.errstate(invalid="ignore"):
        off = np.abs(ev_time[last] - t0 - t[ticks[last] - 1])
    if not np.isfinite(t0) or not np.all(off <= tol):
        return None
    return t + t0


# ==============================================================================================
# what editStimfile computes from a made myscreen
# ==============================================================================================
def get_vol_event(msc, volnum):
    """getVolEvent(msc, volnum): the volume event number ``volnum`` -- its index in the event
    arrays (1-based ``num``) and its time from the first event (``time``) --, or None when there
    is no such volume. A volume number that is not a whole number is no volume (MATLAB errors
    indexing with it)."""
    tracenum = _vec(msc.events.tracenum)
    vol_events = np.flatnonzero(tracenum == 1) + 1
    v = float(volnum)
    if not (v >= 1 and v <= vol_events.size) or v != np.floor(v):
        return None
    num = int(vol_events[int(v) - 1])
    t = _vec(msc.events.time)
    return {"num": num, "time": float(t[num - 1] - t[0])}


def _volume_trace(msc) -> np.ndarray:
    traces = np.asarray(msc.traces, dtype=float)
    return traces[0] if traces.shape[0] else np.zeros(traces.shape[1] if traces.ndim > 1 else 0)


def _same_length(t, y):
    """A trace's times and values cut to the shorter of the two: a tick number past
    ``myscreen.tick`` (a spoofed volume) makes makeTraces' time vector grow but not the traces,
    and MATLAB's plot then errors ('Vectors must be the same length')."""
    t, y = np.ravel(t), np.ravel(y)
    n = min(t.size, y.size)
    return t[:n], y[:n]


def trigger_extra(msc, old=None) -> dict:
    """The times editStimfile computes from the volume trace (editStimfileLoadFiles, and
    deleteVolume after an edit): ``triggerTimes`` (each acquisition pulse's time from the first),
    ``time`` (every tick's time from the first pulse), ``firstTriggerTime``, ``lastTriggerTime``,
    ``scanEndTime`` (the last pulse plus the median pulse interval: NaN with one pulse) and the
    axis range ``minTime`` / ``maxTime``. Without a pulse: the ticks' own times and 0s. ``old``:
    deleteVolume keeps the axis range of the extra it replaces (MATLAB does not reset it)."""
    time = _vec(msc.time)
    trig = get_edges(_volume_trace(msc), 0.5)
    out = {}
    if trig.n != 0:
        rising = trig.rising.ravel().astype(int)
        tt = time[rising - 1]
        first, last = float(tt[0]), float(tt[-1])
        out["triggerTimes"] = tt - first
        out["time"] = time - first
        out["firstTriggerTime"] = first
        out["lastTriggerTime"] = last
        d = np.diff(tt)
        out["scanEndTime"] = last - first + (float(np.median(d)) if d.size else float("nan"))
    else:
        out["triggerTimes"] = np.zeros(0)
        out["time"] = time.copy()
        out["firstTriggerTime"] = 0.0
        out["lastTriggerTime"] = 0.0
        out["scanEndTime"] = 0.0
    if old is not None:
        out["minTime"], out["maxTime"] = old["minTime"], old["maxTime"]
    else:
        out["minTime"] = float(np.min(out["time"])) if out["time"].size else 0.0
        out["maxTime"] = float(np.max(out["time"])) if out["time"].size else 0.0
    return out


def task_filenames(task) -> list:
    """makeDispStr's task file names: ``taskFilename`` of every phase of every task, unique and
    sorted (MATLAB's unique of a cellstr)."""
    names = []
    for t in cell_array(task):
        for phase in cell_array(t):
            if hasattr(phase, "keys") and "taskFilename" in phase:
                names.append(str(phase["taskFilename"]))
    return sorted(set(names))


def disp_str(short_name, msc, task) -> str:
    """makeDispStr: the volume row's title -- '<stimfile> (<task files>) nVols: <n> (<start> ->
    <end>) tr=<median pulse interval>'."""
    tf = ", ".join(task_filenames(task))
    trig = get_edges(_volume_trace(msc), 0.5)
    time = _vec(msc.time)
    d = np.diff(time[trig.rising.ravel().astype(int) - 1]) if trig.n else np.zeros(0)
    tr = float(np.median(d)) if d.size else float("nan")
    tr_text = "NaN" if np.isnan(tr) else ("%0.3f" % tr)
    return "%s (%s) nVols: %s (%s -> %s) tr=%s" % (
        short_name, tf, mlab.sprintf_i(_num(msc.volnum)), str(msc.get("starttime", "")),
        str(msc.get("endtime", "")), tr_text)


def delete_event(events, num) -> MatStruct:
    """deleteVolume's edit of ``myscreen.events``: event ``num`` (1-based) taken out of every
    field as long as ``events.n``, ``n`` one less, and the ``volnum`` of every later event one
    less (they happened a volume earlier). Returns a new struct."""
    ev = events.copy(deep=False)
    n = int(_num(ev.n))
    keep = np.array([k for k in range(n) if k != num - 1], dtype=int)
    for name in list(ev.keys()):
        val = ev[name]
        if mlab.mlength(val) == n and not isinstance(val, str):
            a = np.asarray(val)
            flat = np.ravel(a, order="F")[keep]
            ev[name] = flat.reshape((1, -1) if a.ndim < 2 or a.shape[0] == 1 else (-1, 1))
    ev.n = float(keep.size)
    vol = _vec(ev.volnum).copy()
    vol[num - 1:] -= 1
    ev.volnum = _row(vol)
    return ev


# ==============================================================================================
# the editor
# ==============================================================================================
class EditStimfile:
    """editStimfile's state (MATLAB's global gEditStimfile) and callbacks.

    ``stim_filenames``: the stimfiles (MATLAB's stimFilename list); ``car_filenames``: their
    physiology files, or None. :meth:`load` reads them (editStimfileLoadFiles); :meth:`show`
    opens the figure and the dialog. Per stimfile: ``stimfile[i]`` the variables as loaded with
    ``myscreen`` made by makeTraces (what MATLAB keeps, edits and exports), ``base[i]`` the
    loaded ``myscreen`` with the edits but not made (what the port makes the traces from and
    saves), ``tick_times[i]`` the time of every tick when the file's ``myscreen.time`` was made
    before (:func:`file_tick_times`; None for the start time mgl saves, and with ``matlab``),
    ``extra[i]`` (:func:`trigger_extra`), ``dispstr[i]``, ``short[i]``.

    ``matlab=True`` reproduces MATLAB's data errors (the traces made again on a time vector
    makeTraces already made -- at Delete volume, and at loading a stimfile saved with its traces
    --, Save of the whole made struct); ``keep_zoom=True`` keeps the zoomed time range when the
    figure is drawn again (MATLAB redraws the whole run after every edit)."""

    def __init__(self, stim_filenames, car_filenames=None, *, matlab=False, keep_zoom=False):
        self.stim_filenames = [str(s) for s in stim_filenames]
        self.car_filenames = None if not car_filenames else [str(c) for c in car_filenames]
        self.matlab = bool(matlab)
        self.keep_zoom = bool(keep_zoom)
        self.n = len(self.stim_filenames)
        self.index = 0                    # 0-based (MATLAB's gEditStimfile.index - 1)
        self.volnum = 1.0
        self.n_loaded = 0
        self.stimfile, self.base, self.extra, self.tick_times = [], [], [], []
        self.dispstr, self.short, self.digest = [], [], []
        self.car, self.car_short = [], []
        self.car_trig_dispstr, self.car_acq_dispstr = [], []
        self.car_cardio_dispstr, self.car_respir_dispstr = [], []
        self.xlim = None                  # the zoomed time range (None: the whole run)
        self.handle = None
        self.dialog = None
        self.closed = False
        self._gen = 0
        self.params = {}

    # -- loading (editStimfileLoadFiles) --------------------------------------------------------
    def load(self) -> int:
        """Read the stimfiles in order, stopping at the first that is missing, cannot be read as
        a MAT file (MATLAB's load errors: a damaged or a v7.3 file), lacks a ``myscreen``
        variable or cannot be made into traces (after a message); then their car files (the
        first one missing turns them all off). Returns the number loaded (``n_loaded``; MATLAB's
        caller gives up unless it is ``n``)."""
        self.n_loaded = 0
        for i, name in enumerate(self.stim_filenames):
            filename = setext(name, "mat")
            if not os.path.isfile(filename):
                mlr.disp("(editStimfile) Could not find stimfile: %s" % filename)
                return self.n_loaded
            mlr.disp("(editStimfile) Loading stimfile %s" % filename)
            try:
                with open(filename, "rb") as fh:
                    raw = fh.read()
                variables = loadmat(raw)
            except Exception as e:  # noqa: BLE001   (MATLAB's load stops with an error)
                mlr.disp("(editStimfile) Could not read stimfile %s: %s" % (filename, e))
                return self.n_loaded
            if "myscreen" not in variables:
                mlr.disp("(editStimfile) Stimfile %s is missing myscreen variable" % filename)
                return self.n_loaded
            stimfile = MatStruct(variables)
            base = stimfile.myscreen
            try:
                tick_times = None if self.matlab else file_tick_times(base)
                stimfile.myscreen = make_traces(base, tick_times=tick_times)
                extra = trigger_extra(stimfile.myscreen)
            except Exception as e:  # noqa: BLE001   (MATLAB stops with an error here)
                mlr.disp("(editStimfile) Could not make the traces of %s: %s" % (filename, e))
                return self.n_loaded
            self.stimfile.append(stimfile)
            self.base.append(base)
            self.tick_times.append(tick_times)
            self.extra.append(extra)
            self.digest.append(hashlib.sha1(raw).hexdigest())
            self.short.append(stripext(get_last_dir(name)))
            self.dispstr.append(disp_str(self.short[i], stimfile.myscreen,
                                         stimfile.get("task")))
            self.n_loaded += 1
            if self.car_filenames:
                self._load_car(i)
        return self.n_loaded

    def _load_car(self, i):
        """The physiology file of stimfile ``i`` (editStimfileLoadFiles' car part)."""
        from . import editstimfile_car as car_mod
        car_mod.load_car(self, i)

    # -- the dialog -------------------------------------------------------------------------------
    def params_info(self) -> list:
        """editStimfile's paramsInfo: the stimfile popup, the car file (shown only), the volume
        number and the three buttons. (MATLAB's per-field callbacks run in the dialog's one
        callback, :meth:`dialog_callback`.)"""
        info = [["stimFilename", list(self.short), "Name of the stimfile being displayed"]]
        if self.car_filenames:
            info.append(["carFilename", self.car_short[0], "editable=0"])
        info += [["volnum", 1.0, "incdec=[-1 1]", "minmax=[1 inf]",
                  "Current selected volume - shown in red"],
                 ["remove", 1, "type=pushbutton", "buttonString=Delete volume", "callback",
                  self._button(self.delete_volume), "Remove the current selected volume"],
                 ["export", 1, "type=pushbutton", "buttonString=Export to base workspace",
                  "callback", self._button(self.export),
                  "Export the stimfile structure to the workspace as the variable stimfile "
                  "(mrPyTools: kept in mrpytools.plot.editstimfile.workspace['stimfile'] and "
                  "saved as a MAT file of that variable where you choose)"],
                 ["save", 1, "type=pushbutton", "buttonString=Save stimfile", "callback",
                  self._button(self.save), "Save the stimfile"]]
        return info

    def defaults(self) -> dict:
        out = {"stimFilename": self.short[0] if self.short else "", "volnum": 1.0}
        if self.car_filenames:
            out["carFilename"] = self.car_short[0]
        return out

    def _button(self, fn):
        """A push button's callback: ``fn()``; an error goes to the error dialog (as MATLAB's
        callbacks print theirs) instead of into Qt."""
        def press(*args):
            if self.closed:
                return None
            try:
                fn()
            except Exception as e:  # noqa: BLE001
                from ..core.ui import report_error
                report_error(e, title="Edit Stimfile")
            return 1                           # MATLAB's dummy return value
        return press

    def _set_dialog(self, values):
        d = self.dialog
        if d is None:
            return
        try:
            d.set_values(values)
        except RuntimeError:                   # (its Qt object is gone)
            self.dialog = None

    def dialog_callback(self, params):
        """editStimfileParamsCallback (an edit of the stimfile popup or the volume number): the
        stimfile chosen -- the first of that name --, its car file shown, the volume taken, and
        the figure drawn again (the whole run, as MATLAB's redraw; ``keep_zoom`` keeps the
        range)."""
        if self.closed:
            return None
        name = str(params.get("stimFilename", self.short[self.index]))
        if name in self.short:
            self.index = self.short.index(name)
        if self.car_filenames and params.get("carFilename") != self.car_short[self.index]:
            self._set_dialog({"carFilename": self.car_short[self.index]})
        try:
            self.volnum = _num(params.get("volnum", self.volnum))
        except (TypeError, ValueError):
            pass
        self.params = dict(params)
        if self.car_filenames:
            self.params["carFilename"] = self.car_short[self.index]
        self.redraw(reset_zoom=not self.keep_zoom)
        return None

    # -- the buttons ------------------------------------------------------------------------------
    def delete_volume(self):
        """editStimfileDeleteVolume: take the selected volume's event out of the shown
        stimfile (:func:`delete_event`), one volume fewer, the traces made again -- from the
        file's time base: its start time, or the time of every tick when the file's time vector
        was made before (``matlab``: from the time vector already made, as MATLAB) --, the
        pulse times computed again (the axis range kept, as MATLAB), the title remade and the
        figure drawn. A volume that does not exist changes nothing but the message. Returns
        True when a volume was deleted."""
        i = self.index
        msc = self.stimfile[i].myscreen
        event = get_vol_event(msc, self.volnum)
        deleted = False
        if event is None:
            mlr.disp("(editStimfile:deleteVolume) Volume %s does not exist"
                     % mlab.sprintf_i(self.volnum))
        else:
            events = delete_event(msc.events, event["num"])
            base = self.base[i].copy(deep=False)
            base.events = events
            base.volnum = _num(base.volnum) - 1
            self.base[i] = base
            if self.matlab:
                m2 = msc.copy(deep=False)
                m2.events = events
                m2.volnum = _num(msc.volnum) - 1
                made = make_traces(m2)
            else:
                made = make_traces(base, tick_times=self.tick_times[i])
            sf = self.stimfile[i].copy(deep=False)
            sf.myscreen = made
            self.stimfile[i] = sf
            self.extra[i] = trigger_extra(made, old=self.extra[i])
            deleted = True
        self.dispstr[i] = disp_str(self.short[i], self.stimfile[i].myscreen,
                                   self.stimfile[i].get("task"))
        self.redraw(reset_zoom=not self.keep_zoom)
        return deleted

    def exported(self) -> MatStruct:
        """What editStimfileExport assigns: the shown stimfile as kept (its ``myscreen`` made),
        with ``filename`` (and ``car``)."""
        sf = self.stimfile[self.index].copy(deep=True)
        sf.filename = self.stim_filenames[self.index]
        if self.car_filenames:
            sf.car = self.car[self.index]
        return sf

    def export(self, path=None, *, ask=True):
        """editStimfileExport: the variable ``stimfile`` (:meth:`exported`) -- kept in
        :data:`workspace` (MATLAB's base workspace) and, with ``path`` or when the user names a
        file (``ask``: a save dialog; Cancel, or no GUI: none), saved there as a MAT file holding
        the variable ``stimfile`` (values mrPyTools cannot write -- myscreen.eyetracker's function
        handles -- become [], with a warning). Returns the struct."""
        from ..io.matfile import savemat
        sf = self.exported()
        mlr.disp("(editStimfile) Exporting to variable: stimfile")
        workspace["stimfile"] = sf
        if path is None and ask:
            start = os.path.join(os.path.expanduser("~"), "%s_stimfile.mat" % self.short[self.index])
            path = mlr.ui.put_file("Export the stimfile structure as the variable stimfile",
                                   start, "*.mat")
        if path:
            path = setext(os.fspath(path), "mat")
            dropped = savemat(path, {"stimfile": sf})
            mlr.disp("(editStimfile) Saved the variable stimfile to %s" % path)
            if dropped:
                mlr.warn("(editStimfile) %d values of the stimfile (function handles or objects) "
                         "were written as [] in %s" % (dropped, path))
        return sf

    def _backup_stem(self, filename, now=None) -> str:
        now = now or _dt.datetime.now()
        return os.path.join(os.path.dirname(filename), "%s_backup_%s" % (
            self.short[self.index], now.strftime("%Y_%m_%d_%H_%M_%S")))

    def backup_name(self, filename, now=None) -> str:
        """editStimfileSave's backup: '<stimfile>_backup_<YYYY_mm_DD_HH_MM_SS>.mat' beside the
        stimfile -- with _2, _3, ... appended when that file exists (MATLAB's movefile would
        replace it). This is the name Save's question shows; Save makes the backup under the
        first of these names still free when it writes (:func:`_make_backup`)."""
        stem = self._backup_stem(filename, now)
        name, k = stem + ".mat", 1
        while os.path.exists(name):
            k += 1
            name = "%s_%d.mat" % (stem, k)
        return name

    def saved_fields(self) -> dict:
        """The ``myscreen`` fields Save writes into the stimfile: the edited ``events`` (cut to
        ``events.n``) and ``volnum``; and, when the file holds makeTraces' ``traces`` (a stimfile
        recorded with ``myscreen.makeTraces = 1``, endTask.m:25 -> endScreen.m:56-57, or saved by
        MATLAB's editStimfile, :194), those made again from the edited events -- MATLAB's
        getStimvol reads the volumes and the stimulus from them (getStimvolFromTraces,
        getStimvol.m:459-479), getTaskParameters copies them (tracesAll, :322-331) --, and when
        its ``time`` is makeTraces' tick-time vector, that made again (:func:`file_tick_times`).
        With ``matlab``: the made ``events``, ``volnum``, ``time`` vector and ``traces`` (and the
        ``endtimeSecs`` makeTraces added), as MATLAB saves its whole made struct."""
        i = self.index
        base = self.base[i]
        made = self.stimfile[i].myscreen
        if self.matlab:
            fields = {"events": made.events, "volnum": made.volnum, "time": made.time}
            if "endtimeSecs" not in base:
                fields["endtimeSecs"] = made.endtimeSecs
            fields["traces"] = made.traces
            return fields
        fields = {"events": MatStruct({k: v for k, v in base.events.items()}),
                  "volnum": base.volnum}
        if "traces" in base:
            fields["traces"] = made.traces
        if self.tick_times[i] is not None:
            fields["time"] = made.time
        return fields

    def save(self, *, confirm=None, now=None):
        """editStimfileSave: after a question naming the files -- "Make backup of original and
        save this version as <stimfile>"; No preselected, and No when the question is closed or
        there is no GUI (``confirm`` answers it for a script) -- the stimfile on disk is kept as
        its backup and the shown stimfile written in its place: the file's variables as they
        are, its ``myscreen`` with :meth:`saved_fields` replaced (io/matsplice.py; every other
        byte kept). The new file is written to a temporary file and read back first; then the
        backup is made -- a hard link to the stimfile, or where hard links fail an exclusive
        copy, under a name no file has (:func:`_make_backup`) -- and the new file moved over the
        stimfile (os.replace): the stimfile has its name all along, and a failure leaves it as it
        was (the backup just made removed). The question says when the file changed on disk
        since it was loaded. Returns ``{'path': ..., 'backup': ...}`` (backup None when there was
        no original), or None. A stimfile inside the folder of a session open read-only (the GUI's
        --read-only) is refused before the question -- ReadOnlySessionError, nothing written
        (io/writeguard.py)."""
        i = self.index
        short = self.short[i]
        path = setext(self.stim_filenames[i], "mat")
        from ..io.writeguard import check_write
        check_write(path, what=f"Edit Stimfile: Save {short}")
        exists = os.path.isfile(path)
        fields = self.saved_fields()
        stem = self._backup_stem(path, now)
        backup = self.backup_name(path, now) if exists else None
        if confirm is None:
            q = "(editStimfile) Make backup of original and save this version as %s" % short
            if backup is not None:
                q += "\n\nThe original %s is kept as %s, and the edited stimfile is written " \
                     "to %s." % (path, os.path.basename(backup), path)
                if self._digest(path) != self.digest[i]:
                    q += "\n\n%s changed on disk after Edit Stimfile read it: its %s would be " \
                         "replaced by the ones shown here." % (
                             os.path.basename(path),
                             _and_list(["myscreen.%s" % f for f in fields]))
            else:
                q += "\n\n%s does not exist any more: it is written anew." % path
            confirm = mlr.ui.ask_question(q, ["Yes", "No"], "No") == "Yes"
        if not confirm:
            return None
        directory = os.path.dirname(path) or "."
        if exists:
            from ..io.matsplice import replace_struct_fields
            fd, tmp = tempfile.mkstemp(prefix=".%s_mrpy_" % short, suffix=".mat", dir=directory)
            os.close(fd)
            backup = linked = None
            replaced = False
            try:
                replace_struct_fields(path, tmp, "myscreen", fields)
                os.chmod(tmp, os.stat(path).st_mode & 0o7777)    # (mkstemp made it 0600)
                backup, linked = _make_backup(path, stem)
                mlr.disp("(editStimfile) Making backup of %s to %s"
                         % (get_last_dir(path), get_last_dir(backup)))
                os.replace(tmp, path)
                replaced = True
            except BaseException:
                if os.path.exists(tmp):
                    os.unlink(tmp)
                if backup is not None and not replaced:
                    _drop_backup(path, backup, linked)
                raise
        else:
            from ..io.matfile import savemat
            mlr.disp("(editStimfile) Could not find original %s to make backup of" % path)
            sf = self.stimfile[i].copy(deep=False)
            if self.matlab:
                ms = sf.myscreen
            else:
                ms = self.base[i].copy(deep=False)
                for k, val in fields.items():
                    ms[k] = val
            sf.myscreen = ms
            dropped = savemat(path, dict(sf.items()))
            if dropped:
                mlr.warn("(editStimfile) %d values of %s (function handles or objects) were "
                         "written as []" % (dropped, path))
        mlr.disp("(editStimfile) Saving %s" % path)
        self.digest[i] = self._digest(path)
        return {"path": path, "backup": backup}

    @staticmethod
    def _digest(path):
        try:
            with open(path, "rb") as fh:
                return hashlib.sha1(fh.read()).hexdigest()
        except OSError:
            return None

    # -- the figure (editStimfileUpdateDisp) --------------------------------------------------------
    @property
    def num_rows(self) -> int:
        return 7 if self.car_filenames else 2

    def full_xlim(self) -> tuple:
        """axis([extra.minTime extra.maxTime ...]) of the shown stimfile (a run of one tick:
        one second either side, where MATLAB's axis errors)."""
        e = self.extra[self.index]
        lo, hi = float(e["minTime"]), float(e["maxTime"])
        if not hi > lo:
            return (lo - 1.0, hi + 1.0)
        return (lo, hi)

    def segment_trace_nums(self) -> list:
        """``find(strncmp(msc.traceNames,'segment',7))-1``: the trace numbers of the tasks'
        segment traces (mgl names trace k in traceNames{k+1}; 'segmentTime', trace 1's name, is
        taken too, as MATLAB's prefix test takes it). [] without traceNames (MATLAB errors)."""
        msc = self.stimfile[self.index].myscreen
        if "traceNames" not in msc:
            return []
        names = cell_array(msc.traceNames)
        return [k for k, nm in enumerate(names) if isinstance(nm, str) and nm[:7] == "segment"]

    def _volume_panel(self, xlim) -> Panel:
        g_msc = self.stimfile[self.index].myscreen
        extra = self.extra[self.index]
        t, y = _same_length(extra["time"], _volume_trace(g_msc))
        traces = [Trace(t, y, "line", BLACK)]
        event = get_vol_event(g_msc, self.volnum)
        if event is not None:
            x = event["time"] - extra["firstTriggerTime"]
            traces.append(Trace(np.array([x, x]), np.array([0.0, 1.0]), "line", RED))
        tt = extra["triggerTimes"]
        n = tt.size
        vols = sorted(set([1] + list(range(10, n + 1, 10)) + [n]))
        texts = [Text(float(tt[k - 1]), 1.5, mlab.sprintf_i(k), BLACK, halign="center")
                 for k in vols if 1 <= k <= n]
        return Panel(0, 0, title=self.dispstr[self.index], ylabel="Volume trace", traces=traces,
                     texts=texts, xlim=xlim, ylim=(-0.1, 2.0), tag="volume")

    def _segment_panel(self, xlim) -> Panel:
        msc = self.stimfile[self.index].myscreen
        extra = self.extra[self.index]
        t = extra["time"]
        all_traces = np.asarray(msc.traces, dtype=float)
        nums = self.segment_trace_nums()
        tracenum = _vec(msc.events.tracenum)
        data = _vec(msc.events.data)
        volnums = _vec(msc.events.volnum)
        ev_time = _vec(msc.events.time)
        traces, texts, lo, hi = [], [], np.inf, -np.inf
        for k, num in enumerate(nums, 1):
            c = get_smooth_color(k, len(nums), "hsv")
            y = all_traces[num - 1] if 1 <= num <= all_traces.shape[0] else np.zeros(t.size)
            tx, ty = _same_length(t, y)
            traces.append(Trace(tx, ty, "line", c))
            if y.size:
                lo, hi = min(lo, float(np.min(y))), max(hi, float(np.max(y)))
            idx = np.flatnonzero(tracenum == num)
            idx = idx[data[idx] == 1]
            vn = volnums[idx]
            # extra.time(find(msc.traces(k,:) == 1)) (:385): the time vector may be longer than
            # the trace (a spoofed volume's tick past myscreen.tick); shorter, MATLAB's index
            # would exceed it: then the events' times, as for a count that differs (:387-388)
            ones = np.flatnonzero(y == 1)
            when = t[ones] if (ones.size == 0 or ones[-1] < t.size) else None
            if when is None or when.size != vn.size:
                when = ev_time[idx] - ev_time[0] - extra["firstTriggerTime"]
            texts += [Text(float(when[j]), 1.5, mlab.sprintf_i(vn[j]), c, halign="center")
                      for j in range(vn.size)]
        # thisAxis = axis(a) after plotting (:397): MATLAB's automatic limits, which depend on
        # the axes' height -- the figure's number of rows (AUTO_INTERVALS)
        ylim = auto_limits(lo, hi, AUTO_INTERVALS[self.num_rows]) if traces else (0.0, 1.0)
        return Panel(1, 0, title="Segment trace", xlabel="Time (sec)", ylabel="Segment num",
                     traces=traces, texts=texts, xlim=xlim, ylim=ylim, tag="segment")

    def spec(self) -> FigureSpec:
        """editStimfileUpdateDisp: the figure of the shown stimfile -- the volume row, the
        segment row and (with car files) the five physiology rows -- every row over the zoomed
        time range (the whole run unless zoomed)."""
        xlim = self.xlim if self.xlim is not None else self.full_xlim()
        panels = [self._volume_panel(xlim), self._segment_panel(xlim)]
        if self.car_filenames:
            from . import editstimfile_car as car_mod
            panels += car_mod.car_panels(self, xlim)
        return FigureSpec(WINDOW, self.num_rows, 1, panels, on_click=self.on_click)

    def on_click(self, panel_index, x, y, modifiers=frozenset()):
        """The figure's zoom (``zoom(fig)`` with 'Motion','horizontal' and zoomCallback, which
        gives every row the zoomed row's time range): a click zooms in twofold around the time
        clicked; Shift-, Alt- or right-click zooms out twofold, no further than the whole run; a
        double click shows the whole run again. Returns the new figure."""
        lo0, hi0 = self.full_xlim()
        lo, hi = self.xlim if self.xlim is not None else (lo0, hi0)
        mods = frozenset(modifiers or ())
        x = float(x)
        if "double" in mods:
            new = (lo0, hi0)
        elif mods & {"shift", "alt", "right"}:
            w = min(2.0 * (hi - lo), hi0 - lo0)
            a = min(max(x - w / 2, lo0), hi0 - w)
            new = (a, a + w)
        else:
            w = (hi - lo) / 2.0
            new = (x - w / 2, x + w / 2)
        self.xlim = None if new == (lo0, hi0) else new
        return self.spec()

    # -- showing -------------------------------------------------------------------------------
    def redraw(self, *, reset_zoom=False):
        """Draw the shown stimfile (the window opens again if it was closed: MATLAB's figure
        stays as long as its dialog, and an edit draws into it)."""
        if self.closed:
            return False
        if reset_zoom:
            self.xlim = None
        spec = self.spec()
        if self.handle is None or self.handle.closed:
            self._show_figure(spec)
            return True
        return self.handle.update(spec)

    def _show_figure(self, spec):
        """The figure in the window 'editStimfile', its closing tied to this showing of the
        editor (a figure an earlier showing left, replaced in its window, does not close it)."""
        gen = self._gen
        self.handle = None                     # (the figure the window may replace is not ours)
        handle = mlr.ui.show_figure(spec, name=WINDOW)
        self.handle = handle
        handle.on_close(lambda g=gen, h=handle: self._if_current(g, self._figure_closed, h))

    def show(self):
        """Open the figure ('editStimfile', mlrSmartfig) and the dialog (modeless; MATLAB's is
        modal and closes the figure when it ends). One editor at a time: an open one is closed
        first (MATLAB's single global). An editor already shown is drawn again (its dialog
        stays); a closed one opens anew. Returns self."""
        global _OPEN
        if not self.closed and self.handle is not None and not self.handle.closed:
            self.redraw()
            return self
        previous, _OPEN = _OPEN, self
        if previous is not None and previous is not self:
            previous.close()
        self.closed = False
        self._gen += 1
        gen = self._gen
        self.params = self.defaults()
        self._show_figure(self.spec())
        self.dialog = mlr.ui.params_dialog(
            DIALOG_TITLE, self.params_info(), self.params,
            callback=lambda p, g=gen: self._if_current(g, self.dialog_callback, p),
            ok_callback=lambda p=None, g=gen: self._if_current(g, self.close),
            cancel_callback=lambda g=gen: self._if_current(g, self.close))
        return self

    def _if_current(self, gen, fn, *args):
        if gen != self._gen:
            return None
        return fn(*args)

    def _figure_closed(self, handle=None):
        """The figure went (closed by the user, or replaced): the dialog goes too (MATLAB's
        closes at its next edit, mrParamsClose)."""
        if handle is not None and handle is not self.handle:
            return
        self.handle = None
        if not self.closed:
            self.close()

    def close(self, *args):
        """The dialog's OK, Cancel or close box, or the figure closed: both go (MATLAB closes the
        figure when mrParamsDialog returns); nothing is saved."""
        if self.closed:
            return
        self.closed = True
        self._gen += 1
        global _OPEN
        if _OPEN is self:
            _OPEN = None
        h, self.handle = self.handle, None
        if h is not None:
            h.close()
        d, self.dialog = self.dialog, None
        if d is not None:
            try:
                d.close()
            except RuntimeError:
                pass


# ==============================================================================================
# Save's backup
# ==============================================================================================
def _and_list(names) -> str:
    """'a', 'a and b', 'a, b and c'."""
    names = list(names)
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _make_backup(path, stem) -> tuple:
    """The backup of ``path`` under '<stem>.mat' -- '<stem>_2.mat', '_3', ... when that name is
    taken --, made so that an existing file is never replaced and ``path`` keeps its name: a
    hard link (os.link fails on an existing name: the check and the act are one), or, where the
    file system has no hard links, a copy into a file opened with O_EXCL ('xb'; the bytes, then
    shutil.copystat: shutil.copy2 with an exclusive create). Returns ``(backup, linked)``."""
    k = 1
    while True:
        name = stem + ".mat" if k == 1 else "%s_%d.mat" % (stem, k)
        try:
            os.link(path, name)
            return name, True
        except FileExistsError:
            k += 1
            continue
        except OSError:
            pass                          # (no hard links here, e.g. EPERM / ENOTSUP: a copy)
        try:
            dst = open(name, "xb")
        except FileExistsError:
            k += 1
            continue
        try:
            with open(path, "rb") as src, dst:
                shutil.copyfileobj(src, dst, 1 << 20)
                dst.flush()
                os.fsync(dst.fileno())
            shutil.copystat(path, name)
        except BaseException:
            try:
                os.unlink(name)
            except OSError:
                pass
            raise
        return name, False


def _drop_backup(path, backup, linked):
    """Save failed before the new file replaced ``path``: remove the backup just made -- only
    when ``path`` still holds the original (the same file as a link, the same bytes as a copy),
    so that the original never loses its last name."""
    try:
        same = os.path.samefile(path, backup) if linked else filecmp.cmp(path, backup,
                                                                          shallow=False)
        if same:
            os.unlink(backup)
    except OSError:
        pass


# ==============================================================================================
# the function and the menu item
# ==============================================================================================
def _view_scan_group(v, scan_num, group_num):
    """The scan and group getFilenamesFromView reads -- without switching the view (MATLAB's
    viewSet curGroup / curScan change the window's group and scan): the group asked for (by
    number or name; else the current one) and the scan asked for, else the one MATLAB's
    viewSet curGroup would show -- the group's remembered scan, at most its number of scans, at
    least 1 -- or, for the current group, the current scan."""
    from ..core.view import view_get
    cur_g = int(view_get(v, "curGroup"))
    g = cur_g
    if group_num is not None and not is_empty(group_num):
        g = view_get(v, "groupNum", group_num) if isinstance(group_num, str) else group_num
        if g is None or is_empty(g):
            raise ValueError("(viewSet:curGroup) No group %s found" % group_num)
        g = int(_num(g))
    if scan_num is not None and not is_empty(scan_num):
        return int(_num(scan_num)), g
    if g != cur_g:
        n = int(view_get(v, "nScans", g) or 0)
        remembered = view_get(v, "groupScanNum", g)
        s = min(int(_num(remembered)) if not is_empty(remembered) else 0, n)
        if not s and n:
            s = 1
        return s, g
    cur = view_get(v, "curScan")
    return (int(_num(cur)) if not is_empty(cur) else 0), g


def filenames_from_view(v, scan_num=None, group_num=None):
    """getFilenamesFromView(v, scanNum, groupNum): the scan's stimfiles (viewGet stimFileName:
    those of the original scans for a concatenation or an average) and, for each of its Varian
    fid directories (viewGet fidFilename), the last .car file in it ('' when it has none);
    ``(stim_filenames, car_filenames)``, the second [] without fid directories."""
    from ..core.view import view_get
    s, g = _view_scan_group(v, scan_num, group_num)
    stim = list(view_get(v, "stimFileName", s, g) or [])
    cars = []
    try:
        fids = list(view_get(v, "fidFilename", s, g) or [])
    except NotImplementedError:                         # pragma: no cover
        fids = []
    for fid in fids:
        name = ""
        fid = str(fid) if fid is not None else ""
        if fid and os.path.isdir(fid):
            for entry in sorted(os.listdir(fid)):
                if os.path.splitext(entry)[1][1:].lower() == "car":
                    name = os.path.join(fid, entry)
        cars.append(name)
    return stim, cars


def open_editor(stim_filename, *, scan_num=None, group_num=None, car_filename=None, group=None,
                matlab=False, keep_zoom=False):
    """editStimfile's checks and loading without the window: ``(editor, None)``, or ``(None,
    message)`` with MATLAB's message (also said through ``mlr.disp``) when there is nothing to
    show."""
    from ..core.view import View, view_get

    def stop(msg):
        mlr.disp(msg)
        return None, msg

    cars = car_filename
    if isinstance(stim_filename, View):
        v = stim_filename
        if group is not None and not is_empty(group):
            g = view_get(v, "groupNum", group)
            if g is None or is_empty(g):
                return stop("(editStimfile) Could not find group %s" % group)
            g = int(_num(g))
            n = int(view_get(v, "nScans", g) or 0)
            names, cars = [], []
            for s in range(1, n + 1):
                st, ca = filenames_from_view(v, s, g)
                names += st
                cars += ca
        else:
            try:
                names, cars = filenames_from_view(v, scan_num, group_num)
            except ValueError as e:
                return stop(str(e))
    elif isinstance(stim_filename, (MatStruct, dict)):
        return stop("(editStimfile) Structure passed in is not an open view. Try v = newView "
                    "and start over")
    else:
        names = [str(x) for x in cell_array(stim_filename) if x is not None]
    if cars is not None and not is_empty(cars) and not (isinstance(cars, list) and not cars):
        cars = [str(c) for c in cell_array(cars)]
        if len(cars) != len(names):
            mlr.disp("(editStimfile) Length of carFilename list does not match length of "
                     "stimFilename")
            cars = None
    else:
        cars = None
    if not names:
        return stop("(editStimfile) No stimfiles to load")
    editor = EditStimfile(names, cars, matlab=matlab, keep_zoom=keep_zoom)
    editor.load()
    if editor.n_loaded < editor.n:
        return stop("(editStimfile) Unable to load all stimfiles")
    return editor, None


def edit_stimfile(stim_filename, *, scan_num=None, group_num=None, car_filename=None, group=None,
                  show=True, matlab=False, keep_zoom=False):
    """``editStimfile(stimFilename, ...)``: a view -- the stimfiles of its current scan, or of
    ``scan_num`` / ``group_num`` (a number or a name), or of every scan of ``group`` -- a stimfile
    name, or a list of names; ``car_filename`` a physiology file per stimfile (for a view, found
    in the scans' fid directories). Returns the :class:`EditStimfile` (shown unless
    ``show=False``), or None after MATLAB's message when there is nothing to show."""
    editor, _ = open_editor(stim_filename, scan_num=scan_num, group_num=group_num,
                            car_filename=car_filename, group=group, matlab=matlab,
                            keep_zoom=keep_zoom)
    if editor is None:
        return None
    return editor.show() if show else editor


def edit_stimfile_command(v):
    """Edit > Scan > Edit Stimfile (editStimfileMenuItem_Callback, mrLoadRetGUI.m:2773):
    editStimfile(v). MATLAB first checks that mgl is on the path and warns if not; mgl's
    editStimfile and what it calls are part of mrPyTools, so nothing is checked. Returns the
    editor, or MATLAB's message (the status bar shows it) when nothing opens."""
    editor, msg = open_editor(v)
    if editor is None:
        return msg
    return editor.show()
