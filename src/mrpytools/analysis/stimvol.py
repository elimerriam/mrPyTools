"""Stimulus volumes from stimfiles of every kind viewGet 'stimfile' loads.

Ports ``Analysis/EventRelated/getStimvol.m`` -- with its subfunctions getStimvolFromEventTimes
and getStimvolFromStimTS -- together with the mgl functions it needs, ``getTaskParameters.m``
and ``getStimvolFromVarname.m`` (plus ``getVarFromParameters.m``).

``get_task_parameters`` replays ``myscreen.events`` to recover, for every trial, the volume it
started on and the value each task parameter had; ``get_stimvol_from_varname`` turns a variable
name into one list of volume numbers per condition; ``get_stimvol`` does that for each stimfile of
a scan and shifts the volumes of a concatenation into the concatenated time base.

The stimfile types (viewGet's viewGetLoadStimFile tags each file): 'mgl' (``myscreen`` and
``task``: the variable named), 'eventtimes' (``mylog.stimtimes_s``: onset times in seconds per
condition, optionally ``mylog.stimdurations_s`` and ``stimNames`` -- with GLM_v2's design
supersampling for onsets and durations between frames), 'afni' (``stimts``: a volumes x
conditions 0/1 time series, as AFNI's -stim_file) and 'stimvol' (``stimvol``: volume numbers per
condition, ``stimNames``). Not ported: mgl's old trace stimfiles (getStimvolFromTraces) and a
cell array of variables.

Fixed on purpose (docs/differences.md, "Fixed on purpose" and "Stimfiles of every kind"):

* a concatenation whose runs do not each have exactly one stimfile is refused, naming the runs
  -- a run whose original scan has none (MATLAB's viewGet 'stimfile' leaves it out of the list
  and getStimvol takes the list in order, so the events of every later run go into the run
  before it and the last run gets none, without a word; ``get_stimvol(..., matlab=True)`` or
  :data:`MATLAB_STIMFILES_IN_ORDER` reproduces that), or one with several (linked to two, or an
  average of scans: viewGet nests them in the run's entry and MATLAB stops with an error); a
  concatenation linked itself to fewer stimfiles than it has runs is refused too (MATLAB takes
  them as the first runs': one stimfile gives run 1's events only);
* a scan without concatInfo with several stimfiles (an average): MATLAB keeps the first
  stimfile's events without a word; so does the port, with a warning saying how the others
  differ when they do (the user's decision of 2026-12-06: an average may be made for another
  purpose than an event-related analysis, so it is not refused); ``matlab=True`` reads as MATLAB
  does, without comparing (a stimfile linked to the average itself is read instead, in MATLAB
  too);
* an unknown stimfile type (MATLAB: its line and no events), a condition with another number of
  durations than of event times (MATLAB pairs the events with the first durations or stops), a
  'Block' condition whose events are not in time order (MATLAB gives them each other's
  durations) and two conditions of a concatenation's first stimfile with one name (MATLAB keeps
  the last one's events) -- ``matlab=True`` gives MATLAB's;
* pRF (v2)'s pairing of stimfiles and runs (analysis/prf/stimulus.py): :func:`stim_image_problems`.
"""

from __future__ import annotations

import math
import os
import re

import numpy as np

from ..core.mlr import mlr
from ..io.matfile import MatStruct, is_empty
from ..mlab import as_cell_items, iscell, mrem, mround

__all__ = ["get_stimvol", "get_stimvol_from_varname", "get_task_parameters",
           "get_var_from_parameters", "get_task_varnames", "num2str",
           "get_stimvol_from_event_times", "get_stimvol_from_stim_ts",
           "check_stimfiles_per_run", "stimfiles_one_per_run", "stimfile_runs_message",
           "stimfile_links", "stim_image_problems",
           "MATLAB_STIMFILES_IN_ORDER", "RESOLUTION_LIMIT"]

#: True: getStimvol takes a concatenation's stimfiles in order whatever their number, as
#: MATLAB's does -- with a run that has no stimfile, the events of every later run are put into
#: the run before it and the last run gets none. False (default): such a concatenation is
#: refused (module docstring). ``get_stimvol(..., matlab=...)`` decides for one call. A run with
#: several stimfiles is refused either way (MATLAB stops with an error there).
MATLAB_STIMFILES_IN_ORDER = False

#: the averages already warned about in this process (their stimfiles' paths): a plot that reads
#: the events at every click warns once
_WARNED_AVERAGES: set = set()


# ------------------------------------------------------------------------------- helpers
def _scalar(x) -> float:
    return float(np.ravel(np.asarray(x, dtype=float))[0])


def _vec(x) -> np.ndarray:
    return np.ravel(np.asarray(x, dtype=float))


def _logical_index(x, mask) -> np.ndarray:
    """MATLAB's ``x(mask)`` with a logical ``mask`` of any length: a mask shorter than ``x``
    leaves the elements past its end out; a longer one is an error where it holds a true value
    past the end of ``x`` (MATLAB: 'The logical indices contain a true value outside of the
    array bounds'), else its extra elements are ignored."""
    x = np.ravel(np.asarray(x))
    mask = np.ravel(np.asarray(mask, dtype=bool))
    if mask.size > x.size:
        if np.any(mask[x.size:]):
            raise IndexError(f"(getStimvol) The logical indices contain a true value outside of "
                             f"the array bounds (index {int(np.flatnonzero(mask)[-1]) + 1} of "
                             f"{x.size}: MATLAB's error)")
        mask = mask[:x.size]
    return x[:mask.size][mask]


def _fields(s) -> list[str]:
    f = s.fieldnames
    return list(f() if callable(f) else f)


def _as_rows(x):
    """A task parameter as a 2-D numeric array (rows = split-screen settings), or None.

    MATLAB only asks ``size(param,1)``, so a non-numeric parameter passes straight through
    there; here it is kept verbatim instead of raising."""
    try:
        return np.atleast_2d(np.asarray(x, dtype=float))
    except (TypeError, ValueError):
        return None


def _num2str_vector(x) -> str:
    """MATLAB ``num2str`` of a vector (int2str's columns for integers: '1  2  3')."""
    from ..mlab import num2str as mlab_num2str
    return mlab_num2str(np.ravel(np.asarray(x, dtype=float)))


def num2str(x) -> str:
    """MATLAB ``num2str`` for a real scalar.

    Integers print exactly; other values get ``max(floor(log10(|x|)) + 5, 5)`` significant digits,
    which is what MATLAB's ``%11.*g`` default works out to (num2str(pi) = '3.1416',
    num2str(123.456) = '123.456'). These strings become condition names, and getStimvol matches
    conditions across runs *by name*, so they have to agree with MATLAB character for character.
    """
    x = float(x)
    if np.isnan(x):
        return "NaN"
    if np.isinf(x):
        return "Inf" if x > 0 else "-Inf"
    if x == int(x) and abs(x) < 1e15:
        return str(int(x))
    digits = max(int(np.floor(np.log10(abs(x)))) + 5, 5) if x != 0 else 5
    return f"{x:.{digits}g}"


# ------------------------------------------------------------------------ getTaskParameters.m
def get_task_parameters(myscreen, task=None):
    """``e = getTaskParameters(myscreen,task)``: per-trial parameters and volume numbers.

    Returns a list (one entry per task) of lists (one per phase) of :class:`MatStruct` with
    ``nTrials``, ``trialVolume``, ``trialTime``, ``trialTicknum``, ``blockNum``,
    ``blockTrialNum``, ``trials`` (per-trial ``segtime``/``volnum``/``ticknum``/responses),
    ``parameter``, ``randVars``, ``originalTaskParameter`` and ``originalRandVars``.
    Volume numbers are rounded to the *closest* volume, as in MATLAB.
    """
    if task is None and "task" in myscreen:
        task = myscreen.task
    if "myscreen" in myscreen and "task" in myscreen:       # a whole stimfile was passed in
        task, myscreen = myscreen.task, myscreen.myscreen
    if task is None or is_empty(task):
        raise ValueError("(getTaskParameters) No task variable")

    if not iscell(task):
        all_tasks, multi_task = [[task]], False
    elif not iscell(as_cell_items(task)[0]):
        all_tasks, multi_task = [as_cell_items(task)], False
    else:
        all_tasks, multi_task = [as_cell_items(t) for t in as_cell_items(task)], True

    events = myscreen.events
    n_events = int(_scalar(events.n))
    ev_tracenum, ev_data = _vec(events.tracenum), _vec(events.data)
    ev_ticknum, ev_volnum, ev_time = _vec(events.ticknum), _vec(events.volnum), _vec(events.time)
    stimtrace = _scalar(myscreen.stimtrace)
    num_traces = max(0, int(ev_tracenum.max() - stimtrace + 1))

    volume_tr: list[float] = []
    retval = []
    for phases in all_tasks:
        expt_start_time = np.inf
        volnum, next_vol_num, vol_time, next_vol_time = 0.0, 1.0, 0.0, np.inf
        phase_num, block_num, block_trial_num = 1, 1, 0
        experiment = {}
        _init_phase(experiment, phase_num, num_traces, phases[phase_num - 1])
        tnum = 0
        thisseg, segtime = 0, 0.0

        if not is_empty(phases[phase_num - 1].get("segmentTrace")):
            for enum in range(n_events):
                volnum = ev_volnum[enum]
                event_time = ev_time[enum]
                if (event_time - vol_time) > (next_vol_time - event_time):
                    volnum = next_vol_num
                phase = phases[phase_num - 1]
                tracenum = ev_tracenum[enum]

                if tracenum == _scalar(phase.segmentTrace):
                    if round(ev_data[enum]) != ev_data[enum] or ev_data[enum] < 1:
                        mlr.disp(f"(getTaskParameters) Bad segmentTrace ({int(tracenum)}) value "
                                 f"{ev_data[enum]} at {enum + 1}")
                        continue
                    thisseg = int(ev_data[enum])
                    segtime = ev_time[enum]
                    ticknum = ev_ticknum[enum]
                    if thisseg == 1:
                        tnum += 1
                        if tnum > _scalar(phase.numTrials):
                            mlr.disp("Recorded trace events past end of last trial.")
                            return _finish(retval, experiment, multi_task, all_tasks)
                        e = experiment[phase_num]
                        e.nTrials = float(tnum)
                        expt_start_time = min(segtime, expt_start_time)
                        e.trialTime = _append(e.trialTime, segtime - expt_start_time)
                        e.trialTicknum = _append(e.trialTicknum, ev_ticknum[enum])
                        e.trialVolume = _append(e.trialVolume, volnum)
                        block_trial_num += 1
                        blocks = _blocks(phase)
                        if _scalar(blocks[block_num - 1].trialn) < block_trial_num:
                            block_num += 1
                            block_trial_num = 1
                        e.blockNum = _append(e.blockNum, block_num)
                        e.blockTrialNum = _append(e.blockTrialNum, block_trial_num)
                        e.trials.append(MatStruct(response=[], responseVolume=[], responseSegnum=[],
                                                  reactionTime=[], responseTimeRaw=[],
                                                  segtime=[], volnum=[], ticknum=[],
                                                  traces=MatStruct(tracenum=[], val=[], time=[])))
                        if num_traces > 0:
                            e.traces = np.concatenate(
                                [e.traces, np.full((num_traces, 1), np.nan)], axis=1)
                        e.response = _append(e.response, np.nan)
                        e.responseVolume = _append(e.responseVolume, np.nan)
                        e.reactionTime = _append(e.reactionTime, np.nan)
                        e.responseTimeRaw = _append(e.responseTimeRaw, np.nan)
                        rv = phase.randVars
                        for rnum in range(int(_scalar(rv.n_))):
                            name = str(as_cell_items(rv.names_)[rnum])
                            varlen = int(_vec(rv.varlen_)[rnum])
                            vals = _vec(rv[name])
                            e.randVars[name] = _append(e.randVars.get(name),
                                                       vals[(tnum - 1) % varlen])
                        if "parameterCode" in phase:
                            e.parameterCode = phase.parameterCode
                        bp = blocks[block_num - 1].parameter
                        for name in _fields(bp):
                            this_param = _as_rows(bp[name])
                            if this_param is None:              # non-numeric: keep verbatim
                                e.parameter[name] = bp[name]
                            elif this_param.shape[0] == 1:
                                e.parameter[name] = _append(e.parameter.get(name),
                                                            this_param[0, block_trial_num - 1])
                            else:
                                for row in range(this_param.shape[0]):
                                    key = f"{name}{row + 1}"
                                    e.parameter[key] = _append(e.parameter.get(key),
                                                               this_param[row, block_trial_num - 1])
                    e = experiment[phase_num]
                    segtime = segtime - expt_start_time
                    tr = e.trials[tnum - 1]
                    tr.segtime = _set_at(tr.segtime, thisseg, segtime)
                    tr.volnum = _set_at(tr.volnum, thisseg, volnum)
                    tr.ticknum = _set_at(tr.ticknum, thisseg, ticknum)

                elif tracenum == 1:
                    if ev_data[enum]:
                        vol_time = ev_time[enum]
                        later = np.nonzero((ev_tracenum[enum + 1:n_events] == 1)
                                           & (ev_data[enum + 1:n_events] == 1))[0]
                        if later.size:
                            nxt = later[0] + enum + 1
                            next_vol_time = ev_time[nxt]
                            next_vol_num = ev_volnum[nxt] + 1
                        else:
                            finite = [t for t in volume_tr if not np.isnan(t)]
                            next_vol_time = vol_time + np.median(finite) if finite else np.inf
                            next_vol_num = np.nan
                        volume_tr.append(next_vol_time - vol_time)

                elif tracenum == _scalar(phase.phaseTrace):
                    phase_num = int(ev_data[enum])
                    if phase_num <= len(phases):
                        block_num, block_trial_num = 1, 0
                        _init_phase(experiment, phase_num, num_traces, phases[phase_num - 1])
                        experiment[phase_num].nTrials = 1.0
                        tnum = 0
                    else:
                        break

                elif tracenum == _scalar(phase.responseTrace):
                    if tnum:
                        e = experiment[phase_num]
                        which_button = ev_data[enum]
                        reaction_time = ev_time[enum] - expt_start_time - segtime
                        response_time_raw = ev_time[enum] - expt_start_time
                        gr = phase.get("getResponse")
                        if not is_empty(gr) and len(_vec(gr)) >= thisseg:
                            seglen = np.diff(np.asarray(e.trials[tnum - 1].segtime, dtype=float))
                            i = thisseg - 1
                            grv = _vec(gr)
                            while i >= 1 and grv[i - 1]:
                                reaction_time += seglen[i - 1]
                                i -= 1
                        if np.isnan(_vec(e.response)[tnum - 1]):
                            e.response[tnum - 1] = which_button
                            e.reactionTime[tnum - 1] = reaction_time
                            e.responseTimeRaw[tnum - 1] = response_time_raw
                            e.responseVolume[tnum - 1] = volnum
                        tr = e.trials[tnum - 1]
                        tr.response.append(which_button)
                        tr.reactionTime.append(reaction_time)
                        tr.responseTimeRaw.append(response_time_raw)
                        tr.responseSegnum.append(thisseg)
                        tr.responseVolume.append(volnum)

                elif tracenum >= stimtrace and tnum:
                    e = experiment[phase_num]
                    ti = int(tracenum - stimtrace)
                    userval = ev_data[enum]
                    usertime = ev_time[enum] - expt_start_time
                    if np.isnan(e.traces[ti, tnum - 1]):
                        e.traces[ti, tnum - 1] = userval
                    tr = e.trials[tnum - 1]
                    tr.traces.tracenum.append(ti + 1)
                    tr.traces.val.append(userval)
                    tr.traces.time.append(usertime)

        retval.append(_as_phase_list(experiment))
    return retval if multi_task else retval[0]


def _finish(retval, experiment, multi_task, all_tasks):
    retval.append(_as_phase_list(experiment))
    while len(retval) < len(all_tasks):
        retval.append([])
    return retval if multi_task else retval[0]


def _as_phase_list(experiment) -> list:
    out = []
    for p in range(1, max(experiment) + 1):
        out.append(experiment.get(p, MatStruct(nTrials=0.0, trialVolume=np.zeros(0),
                                               trials=[], parameter=MatStruct(),
                                               randVars=MatStruct())))
    return out


def _append(arr, value):
    """MATLAB ``x(end+1) = value`` on a row vector."""
    if arr is None or (isinstance(arr, np.ndarray) and arr.size == 0):
        return np.array([float(value)])
    return np.append(np.asarray(arr, dtype=float), float(value))


def _set_at(arr, idx, value):
    """MATLAB ``x(idx) = value``, growing with zeros (idx is 1-based)."""
    a = np.asarray(arr, dtype=float) if np.size(arr) else np.zeros(0)
    if a.size < idx:
        a = np.append(a, np.zeros(idx - a.size))
    a[idx - 1] = float(value)
    return a


def _blocks(phase) -> list:
    b = phase.block
    return list(b) if hasattr(b, "__len__") and not isinstance(b, MatStruct) else [b]


def _init_phase(experiment, phase_num, num_traces, task_phase):
    """initPhase: a fresh phase entry plus the originally intended parameter / randVar values."""
    e = MatStruct()
    e.nTrials = 0.0
    e.trialVolume = np.zeros(0)
    e.trialTime = np.zeros(0)
    e.trialTicknum = np.zeros(0)
    e.trials = []
    e.blockNum = np.zeros(0)
    e.blockTrialNum = np.zeros(0)
    e.response = np.zeros(0)
    e.responseVolume = np.zeros(0)
    e.reactionTime = np.zeros(0)
    e.responseTimeRaw = np.zeros(0)
    e.parameter = MatStruct()
    e.randVars = MatStruct()
    if num_traces > 0:
        e.traces = np.full((num_traces, 0), np.nan)

    orig = MatStruct()
    p = task_phase.parameter
    for name in _fields(p):
        if name.endswith("_"):
            continue
        val = _as_rows(p[name])
        if val is not None and val.shape[0] > 1:
            for row in range(val.shape[0]):
                orig[f"{name}{row + 1}"] = val[row, :]
        else:
            orig[name] = p[name]
    e.originalTaskParameter = orig

    orig_rv = MatStruct()
    rv = task_phase.get("randVars")
    if not is_empty(rv):
        for kind in ("uniform", "block", "calculated"):
            if kind in rv and not is_empty(rv[kind]):
                sub = rv[kind]
                names = _fields(sub)
                for name in names:
                    if name.endswith("_"):
                        continue
                    orig_rv[name] = sub[f"{name}_"] if f"{name}_" in names else sub[name]
    e.originalRandVars = orig_rv
    experiment[phase_num] = e
    return experiment


# ------------------------------------------------------------------------ getTaskVarnames.m
def get_task_varnames(task) -> tuple[list[str], str]:
    """``[varnames varnamesStr] = getTaskVarnames(task)``: the analysable variables of a task.

    Every parameter and randVar name of every task/phase, minus the bookkeeping names ending in
    ``_`` and the placeholder ``default``; sorted and de-duplicated as MATLAB's ``unique``.
    """
    tasks = [as_cell_items(t) for t in as_cell_items(task)] \
        if iscell(task) and iscell(as_cell_items(task)[0]) else [as_cell_items(task)]
    names: list[str] = []
    for phases in tasks:
        for phase in phases:
            for group in ("parameter", "randVars"):
                if group in phase and not is_empty(phase[group]):
                    names += [f for f in _fields(phase[group]) if not f.endswith("_")]
    return sorted(set(names) - {"default"}), ", ".join(sorted(set(names) - {"default"}))


# --------------------------------------------------------------------- getVarFromParameters.m
def get_var_from_parameters(varname, e, all_possible_vals: bool = False):
    """``[varval taskNum phaseNum] = getVarFromParameters(varname,e,<allPossibleVals>)``.

    Searches the phases of ``e`` for a task parameter, a randVar or (for ``all_possible_vals``)
    a parameterCode named ``varname``. ``varname`` may be ``refvar(indexvar)``.
    """
    if not isinstance(e, list) or (e and not isinstance(e[0], list)):
        e = [e if isinstance(e, list) else [e]]
    varval, task_num, phase_num = None, None, None

    m = re.match(r"^(.*)\((.*)\)$", varname)
    if m:
        refname, indexvar = m.group(1), m.group(2)
        indexval, task_num, phase_num = get_var_from_parameters(indexvar, e)
        if is_empty(indexval):
            raise ValueError(f"(getVarFromParameters) Could not find index variable {indexvar}")
        phase = e[task_num - 1][phase_num - 1]
        if "parameterCode" not in phase or refname not in phase.parameterCode:
            mlr.disp(f"(getVarFromParameters) Could not find parameterCode {refname}")
            return None, task_num, phase_num
        refvar = _vec(phase.parameterCode[refname])
        idx = np.asarray(indexval, dtype=int)
        if idx.min() < 1 or idx.max() > refvar.size:
            mlr.disp(f"(getVarFromParameters) Index variable {indexvar} has invalid index for "
                     f"parameterCode {refname}")
            return None, task_num, phase_num
        return (np.unique(refvar) if all_possible_vals else refvar[idx - 1]), task_num, phase_num

    for i, phases in enumerate(e, start=1):
        for j, phase in enumerate(phases, start=1):
            if "parameter" in phase and varname in phase.parameter:
                varval = (np.unique(_vec(phase.originalTaskParameter[varname]))
                          if all_possible_vals else _vec(phase.parameter[varname]))
                task_num, phase_num = i, j
            elif "randVars" in phase and varname in phase.randVars:
                if all_possible_vals:
                    orig = phase.get("originalRandVars")
                    have = (not is_empty(orig) and varname in orig and not is_empty(orig[varname])
                            and not np.any(np.isnan(_vec(orig[varname]))))
                    if have:
                        varval = np.unique(_vec(orig[varname]))
                        actual = np.unique(_vec(phase.randVars[varname]))
                        missing = int(np.sum(~np.isin(actual, varval)))
                        if missing:
                            mlr.disp(f"(getVarFromParameters) !!! Found {missing} values for variable "
                                     f"{varname} recorded that were unexpected !!!")
                            varval = np.union1d(varval, actual)
                    else:
                        varval = np.unique(_vec(phase.randVars[varname]))
                        varval = varval[~np.isnan(varval)]
                else:
                    varval = _vec(phase.randVars[varname])
                task_num, phase_num = i, j
            elif all_possible_vals and "parameterCode" in phase and varname in phase.parameterCode:
                varval = np.unique(_vec(phase.parameterCode[varname]))
                task_num, phase_num = i, j
    return varval, task_num, phase_num


# --------------------------------------------------------------------- getStimvolFromVarname.m
def get_stimvol_from_varname(varname_in, myscreen, task, task_num=None, phase_num=None,
                             segment_num=None, verbose: bool = True):
    """``[stimvol stimNames trialNum] = getStimvolFromVarname(varname,myscreen,task,...)``.

    ``varname_in`` is a variable name, a struct with ``varname``/``taskNum``/``phaseNum``/
    ``segmentNum``, a comma separated list (one set of stimvols per variable), or names joined by
    ``_x_`` (every combination of the variables). Returns ``(stimvol, stimNames, trialNum)``,
    where ``stimvol[i]`` are the 1-based volume numbers of condition *i*.
    """
    num_sig_digits = 7
    if isinstance(varname_in, MatStruct):
        if "segmentNum" in varname_in and not is_empty(varname_in.segmentNum):
            segment_num = _vec(varname_in.segmentNum)
        if "segmentBegin" in varname_in and "segmentEnd" in varname_in:
            segment_num = np.array([_scalar(varname_in.segmentBegin), _scalar(varname_in.segmentEnd)])
        if "taskNum" in varname_in and not is_empty(varname_in.taskNum):
            task_num = _vec(varname_in.taskNum)
        if "phaseNum" in varname_in and not is_empty(varname_in.phaseNum):
            phase_num = _vec(varname_in.phaseNum)
        if "varname" not in varname_in:
            raise ValueError("Passed in structure must have field varname")
        varname_in = varname_in.varname

    tasks = as_cell_items(task)
    if task_num is None or np.size(task_num) == 0 or np.array_equal(np.ravel(task_num), [1]):
        if len(tasks) <= 1:                                  # one task with several phases
            task_num = np.array([1.0])
            if phase_num is None:
                phase_num = np.arange(1, len(tasks) + 1, dtype=float)
            # getStimvolFromVarname.m:123, its num2str of the phases ('1', '1  2')
            mlr.disp("(getStimvolFromVarname) Found one task with multiple phases - extracting "
                     "phase: %s" % _num2str_vector(phase_num))
    if task_num is None:
        task_num = np.arange(1, len(tasks) + 1, dtype=float)
    if segment_num is None:
        segment_num = np.array([1.0])
    if phase_num is None:
        n = 1
        for t in tasks:
            n = max(n, len(as_cell_items(t)))
        phase_num = np.arange(1, n + 1, dtype=float)
    task_num, phase_num, segment_num = _vec(task_num), _vec(phase_num), _vec(segment_num)

    if isinstance(varname_in, str) and "," in varname_in:
        stimvol_out, names_out, trial_out = [], [], []
        rest = varname_in
        while rest:
            tok, rest = _mystrtok(rest, ",")
            sv, nm, tn = get_stimvol_from_varname(tok, myscreen, task, task_num, phase_num,
                                                  segment_num, verbose)
            stimvol_out += sv
            names_out += nm
            trial_out += tn
        return stimvol_out, names_out, trial_out

    if isinstance(varname_in, str) and "_x_" in varname_in:
        cross_sv, cross_nm, cross_tn = [], [], []
        rest = varname_in
        while rest:
            tok, rest = _mystrtok(rest, "_x_")
            sv, nm, tn = get_stimvol_from_varname(tok, myscreen, task, task_num, phase_num,
                                                  segment_num, verbose)
            if not cross_sv:                       # MATLAB re-tests isempty every time round
                cross_sv, cross_nm, cross_tn = sv, nm, tn
            else:
                new_sv, new_nm, new_tn = [], [], []
                for i_cross in range(len(cross_sv)):
                    for i_stim in range(len(sv)):
                        common, idx, _ = np.intersect1d(cross_sv[i_cross], sv[i_stim],
                                                        return_indices=True)
                        new_sv.append(common)
                        new_nm.append(f"{cross_nm[i_cross]} and {nm[i_stim]}")
                        new_tn.append(np.asarray(cross_tn[i_cross])[idx]
                                      if np.size(cross_tn[i_cross]) else np.zeros(0))
                cross_sv, cross_nm, cross_tn = new_sv, new_nm, new_tn
        return list(cross_sv), list(cross_nm), list(cross_tn)

    if segment_num.size == 2:
        sv1, names_out, tn1 = get_stimvol_from_varname(varname_in, myscreen, task, task_num,
                                                       phase_num, segment_num[:1], verbose)
        sv2, names_out, _ = get_stimvol_from_varname(varname_in, myscreen, task, task_num,
                                                     phase_num, segment_num[1:], verbose)
        stimvol_out, trial_out = [], []
        for i in range(len(sv1)):
            vols, trials = [], []
            for j in range(np.size(sv1[i])):
                if np.size(sv2[i]) >= j + 1:
                    span = np.arange(sv1[i][j], sv2[i][j] + 1)
                    vols.append(span)
                    trials.append(np.full(span.size, np.asarray(tn1[i])[j]))
            stimvol_out.append(np.concatenate(vols) if vols else np.zeros(0))
            trial_out.append(np.concatenate(trials) if trials else np.zeros(0))
        return stimvol_out, names_out, trial_out

    varname = [[varname_in]] if isinstance(varname_in, str) else _nested_varname(varname_in)

    e = get_task_parameters(myscreen, task)
    if not (isinstance(e, list) and e and isinstance(e[0], list)):
        e = [e]

    if len(varname) == 1 and len(varname[0]) == 1 and varname[0][0] == "_every_":
        raise NotImplementedError("(getStimvolFromVarname) '_every_' (makeEveryCombination) is not "
                                  "ported; name the variables explicitly, e.g. 'a_x_b'")

    stimvol_out: list = []
    names_out: list = []
    trial_out: list = []
    seg = int(segment_num[0])

    if len(varname) == 1 and len(varname[0]) == 1 and varname[0][0] == "_all_":
        vols, trials = [], []
        for i_task in task_num.astype(int):
            for i_phase in phase_num.astype(int):
                if 0 < i_task <= len(e) and 0 < i_phase <= len(e[i_task - 1]):
                    phase = e[i_task - 1][i_phase - 1]
                    for t_i, trial in enumerate(phase.trials, start=1):
                        if np.size(trial.volnum) >= seg:
                            vols.append(np.asarray(trial.volnum, dtype=float)[seg - 1])
                            trials.append(float(t_i))
        stimvol_out = [np.asarray(vols)]
        trial_out = [np.asarray(trials)]
        names_out = ["_all_"]
    else:
        for tnum in range(1, len(e) + 1):
            for pnum in range(1, len(e[tnum - 1]) + 1):
                if not (np.any(task_num == tnum) and np.any(phase_num == pnum)):
                    continue
                phase = e[tnum - 1][pnum - 1]
                stimvol: list[list] = []
                stimnames: list[list] = []
                for i, group in enumerate(varname):
                    stimvol.append([])
                    stimnames.append([])
                    for name in group:
                        base = _mystrtok(name, "=")[0]
                        varval = get_var_from_parameters(base, phase)[0]
                        if is_empty(varval):
                            mlr.disp(f"(getStimvolFromVarname) Could not find variable {base} in "
                                     f"task {tnum} phase {pnum}")
                            # MATLAB returns here with whatever earlier phases already produced
                            return stimvol_out, names_out, trial_out
                        if "=" not in name:
                            vartypes = get_var_from_parameters(name, phase, True)[0]
                            for val in np.ravel(vartypes):
                                stimvol[i].append(_vec(varval) == val)
                                stimnames[i].append(f"{name}={num2str(val)}")
                    for name in group:
                        base = _mystrtok(name, "=")[0]
                        varval = get_var_from_parameters(base, phase)[0]
                        # MATLAB's round (np.round sends halves to the even neighbour)
                        varval = mround(_vec(varval) * 10 ** num_sig_digits) / 10 ** num_sig_digits
                        if "=" in name:
                            _, rest = _mystrtok(name, "=")
                            cond = _parse_cond(_mystrtok(rest, "=")[0])
                            mask = np.isin(varval, cond)
                            if not stimvol[i]:
                                stimvol[i].append(mask)
                                stimnames[i].append(name)
                            else:
                                for k in range(len(stimvol[i])):
                                    stimvol[i][k] = stimvol[i][k] & mask
                                    stimnames[i][k] = f"{stimnames[i][k]} {name}"

                if seg == 1:
                    trial_volume = _vec(phase.trialVolume)
                else:
                    trial_volume = np.full(int(_scalar(phase.nTrials)), np.nan)
                    for t_i in range(1, int(_scalar(phase.nTrials)) + 1):
                        vn = np.asarray(phase.trials[t_i - 1].volnum, dtype=float)
                        if seg <= vn.size:
                            trial_volume[t_i - 1] = vn[seg - 1]
                        elif t_i == int(_scalar(phase.nTrials)):
                            trial_volume[t_i - 1] = np.nan
                            for d1 in range(len(stimvol)):
                                for d2 in range(len(stimvol[d1])):
                                    if t_i <= np.size(stimvol[d1][d2]):
                                        stimvol[d1][d2][t_i - 1] = False
                        else:
                            mlr.disp(f"(getStimvolFromVarname) Asked for segment {seg} but trials "
                                     f"only have {vn.size} segments")

                k = 0
                for i in range(len(stimvol)):
                    for j in range(len(stimvol[i])):
                        mask = np.asarray(stimvol[i][j], dtype=bool)
                        vols = trial_volume[:mask.size][mask[:trial_volume.size]]
                        if len(stimvol_out) >= k + 1:
                            stimvol_out[k] = np.append(stimvol_out[k], vols)
                            names_out[k] = names_out[k] + stimnames[i][j]
                            trial_out[k] = np.nonzero(mask)[0] + 1
                        else:
                            stimvol_out.append(vols)
                            names_out.append(stimnames[i][j])
                            trial_out.append(np.nonzero(mask)[0] + 1)
                        k += 1

    if _scalar(myscreen.volnum) > 0:
        for i in range(len(stimvol_out)):
            if np.any(stimvol_out[i] == 0):
                mlr.disp(f"(getStimvolFromVarname) !!! Removing {int(np.sum(stimvol_out[i] == 0))} "
                         "trials that occurred before scanning !!!")
                keep = stimvol_out[i] != 0
                trial_out[i] = np.asarray(trial_out[i])[keep]
                stimvol_out[i] = stimvol_out[i][keep]
        for i in range(len(stimvol_out)):
            keep = ~np.isnan(stimvol_out[i])
            trial_out[i] = np.asarray(trial_out[i])[keep]
            stimvol_out[i] = stimvol_out[i][keep]
    else:
        mlr.disp("(getStimvolFromVarname) Skipping stimvol checks: No stimvols found")

    allvols = np.concatenate(stimvol_out) if stimvol_out else np.zeros(0)
    if allvols.size != np.unique(allvols).size:
        mlr.disp("(getstimvol) Same trial in multiple conditions.")
    if not stimvol_out:
        mlr.disp("(getStimvolFromVarname) No stimvols found")
    if verbose:
        for i in range(len(stimvol_out)):
            mlr.disp(f"(getStimvolFromVarname) {names_out[i]}: {np.size(stimvol_out[i])} trials")
    return stimvol_out, names_out, trial_out


def _nested_varname(varname_in) -> list[list[str]]:
    items = as_cell_items(varname_in)
    if all(isinstance(x, str) for x in items):
        return [list(items)]
    return [[x] if isinstance(x, str) else [str(y) for y in as_cell_items(x)] for x in items]


def _mystrtok(s: str, delim: str) -> tuple[str, str]:
    """mystrtok: split on the first occurrence of the whole string ``delim``, trimming blanks."""
    pos = s.find(delim)
    if pos < 0:
        return s.strip(), ""
    return s[:pos].strip(), s[pos + len(delim):]


def _parse_cond(text: str) -> np.ndarray:
    """``var=[1 2 3]`` / ``var=1`` / ``var=[1:3]``: the MATLAB literal right of '=' as an array.

    MATLAB evals the string, so arbitrary expressions work there; here only number lists and
    ``first:last`` / ``first:step:last`` ranges are accepted (anything else raises).
    """
    t = text.strip()
    if t.startswith("[") and t.endswith("]"):
        t = t[1:-1]
    out: list[float] = []
    for part in (p for p in re.split(r"[,\s]+", t.strip()) if p):
        if ":" in part:
            bits = [float(b) for b in part.split(":")]
            if len(bits) == 2:
                first, step, last = bits[0], 1.0, bits[1]
            elif len(bits) == 3:
                first, step, last = bits
            else:
                raise ValueError(f"(getStimvolFromVarname) cannot parse condition '{text}'")
            out += list(np.arange(first, last + step / 2.0, step))
        else:
            out.append(float(part))
    return np.asarray(out, dtype=float)


# ----------------------------------------------------------------------------- getStimvol.m
#: getStimvol.m:194: 'Automatic' supersampling's temporal resolution limit in seconds (the
#: sub-sampled frame period is taken to be a multiple of it)
RESOLUTION_LIMIT = 0.05


def _entry_files(entry) -> list:
    """The stimfile structs of one entry of ``d.stimfile``: the struct itself -- or the several
    structs viewGet 'stimfile' nests in one run's entry when the run's original scan is linked to
    two stimfiles or is an average of scans that have one each -- ; none for an empty entry."""
    if isinstance(entry, MatStruct):
        return [entry]
    if iscell(entry):
        out = []
        for e in as_cell_items(entry):
            out += _entry_files(e)
        return out
    return [] if is_empty(entry) else [entry]


def _file_label(sf) -> str:
    """A loaded stimfile's file name (viewGetLoadStimFile's ``filename``, without its folder)."""
    name = sf.get("filename") if isinstance(sf, MatStruct) and "filename" in sf else None
    return os.path.basename(str(name)) if not is_empty(name) else "?"


def _ints(x) -> list:
    if x is None or is_empty(x):
        return []
    return [int(round(float(e))) for e in np.ravel(np.asarray(x, dtype=float))]


def _linked_names(x) -> list:
    """The stimfile names of one original scan's auxParam stimFileName (a name, a cell of names
    or nothing), without their folders."""
    if x is None or is_empty(x):
        return []
    if iscell(x):
        out = []
        for e in as_cell_items(x):
            out += _linked_names(e)
        return out
    return [os.path.basename(str(x))]


def _scan_label(s, g) -> str:
    from ..core.view import view_get
    return f"{view_get(None, 'groupName', g)} scan {s}"


def _originals(s, g) -> list:
    """viewGet(view,'originalScanNum',s,g) as [(scan, group), ...] ([] for a scan made from no
    other)."""
    from ..core.view import view_get
    os_, og = view_get(None, "originalScanNum", s, g)
    osl, ogl = _ints(os_), _ints(og)
    return list(zip(osl, ogl)) if len(osl) == len(ogl) else []


def _origin_label(s, g) -> str:
    """'MotionComp scan 2, made from Raw scan 2': the scan and the scan its links come from
    (originalScanNum followed while a scan has one original), or ', an average of 3 scans' (', a
    concatenation of 3 scans' for one with concatInfo)."""
    from ..core.view import view_get
    label = _scan_label(s, g)
    cur, seen = (s, g), {(s, g)}
    while True:
        os_, og = view_get(None, "originalScanNum", cur[0], cur[1])
        osl, ogl = _ints(os_), _ints(og)
        if len(osl) > 1 and cur == (s, g):
            ci = view_get(None, "concatInfo", s, g)
            kind = "a concatenation" if ci is not None and not is_empty(ci) else "an average"
            return f"{label}, {kind} of {len(osl)} scans"
        if len(osl) != 1 or len(ogl) != 1 or (osl[0], ogl[0]) in seen:
            break
        cur = (osl[0], ogl[0])
        seen.add(cur)
    return label if cur == (s, g) else f"{label}, made from {_scan_label(*cur)}"


def _own_names(s, g) -> list:
    """The stimfile names linked to scan (s, g) itself -- its auxParams stimFileName, which viewGet
    'auxParam' reads before those of the scans it was made from (viewGet.m:413-436) --, without
    their folders; [] for none."""
    from ..core.view import view_get
    try:
        ap = view_get(None, "auxParams", s, g)
    except Exception:  # noqa: BLE001  (auxParams shorter than the scans: no link of its own)
        return []
    if not isinstance(ap, MatStruct) or "stimFileName" not in ap:
        return []
    return _linked_names(ap.stimFileName)


class _Run(tuple):
    """One run of a concatenation (one original scan): ``label`` ('MotionComp scan 2, made from
    Raw scan 2'), ``names`` (the stimfile names viewGet gives it, nested ones flattened: none,
    one, or several) and ``averaged`` -- for a run whose scan is an average of scans (several
    originals, no link of its own): ``[(label, names)]`` for each scan averaged, else None."""
    __slots__ = ()

    def __new__(cls, label, names, averaged=None):
        return tuple.__new__(cls, (label, list(names), averaged))

    label = property(lambda self: self[0])
    names = property(lambda self: self[1])
    averaged = property(lambda self: self[2])


def _concat_links(scan, group, n=None):
    """The stimfile links of a scan made from others (the runs of a concatenation), in the open
    session: ``(own, runs)`` -- ``own`` the names linked to the scan itself when it has a link of
    its own (viewGet then reads that one, not its runs': :func:`_own_names`), else None; ``runs``
    one :class:`_Run` per original scan, from viewGet 'auxParam' 'stimFileName' with
    removeEmpties 0, which keeps every original's position. None when the session cannot tell
    (no session open, no originals, or ``n`` given and not their number)."""
    from ..core.view import view_get
    try:
        s, g = int(_scalar(scan)), int(_scalar(group))
        origs = _originals(s, g)
        if not origs or (n is not None and len(origs) != n):
            return None
        own = _own_names(s, g)
        if own:
            return own, [_Run(_origin_label(*o), []) for o in origs]
        names = view_get(None, "auxParam", "stimFileName", s, g, None, False)
        if not isinstance(names, list) or len(names) != len(origs):
            return None
        runs = []
        for o, x in zip(origs, names):
            averaged = None
            inner = _originals(*o)
            if len(inner) > 1 and not _own_names(*o):
                items = as_cell_items(x) if iscell(x) else [x]
                if len(items) == len(inner):
                    averaged = [(_origin_label(*i), _linked_names(y)) for i, y in zip(inner, items)]
            runs.append(_Run(_origin_label(*o), _linked_names(x), averaged))
        return None, runs
    except Exception:  # noqa: BLE001  (only the messages use it: they say less without it)
        return None


def stimfile_links(scan, group, n=None):
    """For each scan a scan was made from (the runs of a concatenation, the scans of an average;
    viewGet 'originalScanNum'), in the open session: ``(label, names)`` -- the original scan, e.g.
    'MotionComp scan 2, made from Raw scan 2', and the stimfile names linked to it (viewGet
    'auxParam' 'stimFileName' with removeEmpties 0, which keeps every original's position: none,
    one, or several). None when the session cannot tell (no session open, no originals, ``n``
    given and not their number, or the scan has a stimfile link of its own, which viewGet reads
    instead of its originals'). Not in MATLAB: the refusals' messages name the runs with it."""
    links = _concat_links(scan, group, n)
    if links is None or links[0] is not None:
        return None
    return [(r.label, r.names) for r in links[1]]


def _links_of(where, stimfiles, n):
    """:func:`_concat_links` for the scan ``where`` = (scan, group) -- load_scan's ``d.scanNum``
    / ``d.groupNum``, or the view call's -- when its names are those of ``stimfiles`` (else None:
    a ``d`` of another session, or one a script built)."""
    if where is None:
        return None
    links = _concat_links(where[0], where[1], n)
    if links is None:
        return None
    own, runs = links
    given = [_file_label(f) for e in stimfiles for f in _entry_files(e)]
    have = own if own is not None else [x for r in runs for x in r.names]
    return links if have == given else None


def _normalized(links):
    """(own, runs) of the links a message is given: :func:`_concat_links`' pair, or
    :func:`stimfile_links`' list of (label, names); (None, None) when unknown."""
    if links is None:
        return None, None
    if isinstance(links, tuple) and len(links) == 2 and isinstance(links[1], list) \
            and (links[0] is None or isinstance(links[0], list)) \
            and all(isinstance(r, _Run) for r in links[1]):
        return links
    return None, [_Run(label, names) for label, names in links]


#: what the refusal of a concatenation says each run needs (checked: tests/test_stimvol.py): for
#: getStimvol ('events') and for pRF's stimulus images ('images')
_GUIDANCE = {
    "events": ("Each run needs exactly one stimfile, linked to the run's original scan (for runs "
               "of group Raw: mrpytools set-stimfile, or Edit > Scan > Set Stimfiles... in the "
               "mrLoadRet window) or to the run's own scan (Edit > Scan > Link Stimfile: a scan's "
               "own link is read before those of the scans it was made from, in MATLAB too -- the "
               "way for a run that is an average of runs of one stimulus sequence)."),
    "images": ("Each run needs its stimfile, linked to the run's original scan (for runs of group "
               "Raw: mrpytools set-stimfile, or Edit > Scan > Set Stimfiles... in the mrLoadRet "
               "window) or to the run's own scan (Edit > Scan > Link Stimfile: a scan's own link "
               "is read before those of the scans it was made from, in MATLAB too); a run that is "
               "an average of scans may have one for each scan averaged (their stimulus images are "
               "compared, as MATLAB's pRF does)."),
}
_CONSEQUENCE = {
    ("events", "middle"): ("Otherwise the stimfiles would be taken in order: the events of the "
                           "runs after a missing one would be put into the run before them, and "
                           "the last run would have none (MATLAB's getStimvol does that, without "
                           "a word)."),
    ("events", "end"): ("Otherwise {runs} would have no events (MATLAB's getStimvol does that, "
                        "without a word)."),
    ("events", "several"): "MATLAB's getStimvol stops with an error at a run with several.",
    ("images", "middle"): ("Otherwise the stimfiles would be taken in order: each run after a "
                           "missing one would get the stimulus of a later run, and MATLAB's pRF "
                           "stops with an index error at run {first}."),
    ("images", "end"): ("Otherwise {runs} would have no stimulus image (MATLAB's pRF stops with "
                        "an index error at run {first})."),
    ("images", "several"): ("MATLAB's pRF stops with an error at a run whose scan is linked to "
                            "several stimfiles."),
}
#: how to include a run without events on purpose (checked: tests/test_stimvol.py)
_NO_EVENTS = ("A run without events on purpose: link it to a stimvol file that holds none -- a "
              "MAT-file in Etc whose variable stimvol is an empty cell array (Python: "
              "mrpytools.io.matfile.savemat(<file>, {'stimvol': []}); MATLAB: stimvol = {}; "
              "save(<file>, 'stimvol')) --, though not for run 1 when the other runs have mgl "
              "stimfiles (the analysis takes its variable names from run 1's stimfile); GLM "
              "analysis (v2) needs stimfiles of one kind in every run.")
#: how to give a scan made from others one stimfile of its own (MATLAB's viewGet reads it first)
_OWN_LINK = ("Or link one stimfile to this scan itself (Edit > Scan > Link Stimfile: a scan's own "
             "link is read before those of the scans it was made from, in MATLAB too).")
_RAW_TOOLS = ("(for scans of group Raw: mrpytools set-stimfile, or Edit > Scan > Set "
              "Stimfiles... in the mrLoadRet window)")


def _runs_text(runs) -> str:
    """'run 3', 'runs 3 and 4', 'runs 2, 3 and 4'."""
    if len(runs) == 1:
        return f"run {runs[0]}"
    return "runs " + ", ".join(str(r) for r in runs[:-1]) + f" and {runs[-1]}"


def _names_text(names) -> str:
    """'2 (a.mat, b.mat)'."""
    return f"{len(names)} ({', '.join(names)})"


def _run_problems(runs, kind) -> tuple:
    """The runs that do not pair with their stimfiles: (the message's parts, the runs without a
    stimfile, whether a run has several). For pRF's images ('images') a run that is an average
    of scans may have one stimfile per scan averaged -- not one of those scans several."""
    parts, missing, several = [], [], False
    for r, run in enumerate(runs, start=1):
        if not run.names:
            parts.append(f"run {r} ({run.label}) has no stimfile")
            missing.append(r)
        elif kind == "images" and run.averaged is not None:
            bad = [f"{label} has {_names_text(names)}" for label, names in run.averaged
                   if len(names) > 1]
            if bad:
                parts.append(f"run {r} ({run.label}): " + ", ".join(bad))
                several = True
        elif len(run.names) > 1:
            parts.append(f"run {r} ({run.label}) has {_names_text(run.names)}")
            several = True
    return parts, missing, several


def _own_link_message(start, own, n_runs, kind) -> str:
    """The refusal of a concatenation linked itself to stimfiles -- not its runs -- whose number
    is not that of its runs: viewGet gives the scan's own link (viewGet.m:413-436), which
    getStimvol takes as its runs' in order (getStimvol.m:233-412)."""
    k = len(own)
    head = (f"{start} {n_runs} runs, and it is linked itself to {k} stimfile"
            f"{'' if k == 1 else 's'} ({', '.join(own)}), not its runs.")
    if kind == "events":
        if k == 1:
            what = ("MATLAB's getStimvol reads it as run 1's: the events within run 1's frames "
                    "are kept and every later one removed ('(getStimvol) Removing <n> event(s) "
                    "from concatenated scan 1:...'), without another word.")
        elif k < n_runs:
            what = (f"MATLAB's getStimvol reads them as the first {k} runs' stimfiles, in order: "
                    f"{_runs_text(list(range(k + 1, n_runs + 1)))} get no events, without a "
                    "word.")
        else:
            what = ("MATLAB's getStimvol reads them as the runs' stimfiles, in order, and stops "
                    f"with an index error at the stimfile after run {n_runs}.")
    elif k < n_runs:
        what = (f"MATLAB's pRF takes them as the runs' stimuli, in order, and stops with an index "
                f"error at run {k + 1}.")
    else:
        what = "MATLAB's pRF takes them as the runs' stimuli, in order."
    return (f"{head} {what} Unlink the concatenation's own (Edit > Scan > Unlink Stimfile on it) "
            f"and link each run's stimfile to the run's original scan {_RAW_TOOLS} -- or link "
            "one stimfile per run to the concatenation, in the runs' order.")


def stimfile_runs_message(stimfiles, n_runs, links=None, *, prefix="(getStimvol)",
                          kind="events") -> str:
    """The refusal of a concatenation of ``n_runs`` runs whose stimfiles (``stimfiles``: viewGet
    'stimfile''s list, missing runs left out, a run with several nested in its entry) do not
    pair with its runs, naming the runs (``links``: :func:`stimfile_links` or the pair of
    :func:`_concat_links`, when known). ``kind`` 'events' (getStimvol: exactly one stimfile per
    run) or 'images' (pRF's stimulus: one per run, or one per scan averaged for a run that is an
    average of scans)."""
    files = [f for e in stimfiles for f in _entry_files(e)]
    names = [_file_label(f) for f in files]
    n = len(names)
    # (getStimvol's written out: the text a reader looks for)
    start = "(getStimvol) This scan is a concatenation of" if prefix == "(getStimvol)" else \
        f"{prefix} This scan is a concatenation of"
    own, runs = _normalized(links)
    if own:
        return _own_link_message(start, own, n_runs, kind)
    entries = len(stimfiles)
    if n == 0:
        head = f"{start} {n_runs} runs, but no stimfile was found for it"
    elif kind == "images" and entries < n_runs:
        head = (f"{start} {n_runs} runs, but stimfiles ({', '.join(names)}) were found for "
                f"{entries} of them")
    elif kind == "images":
        head = (f"{start} {n_runs} runs, and its stimfiles ({', '.join(names)}) do not pair with "
                "them")
    elif n != n_runs:
        head = (f"{start} {n_runs} runs, but {n} stimfile{'' if n == 1 else 's'} "
                f"({', '.join(names)}) {'was' if n == 1 else 'were'} found for it")
    else:
        head = (f"{start} {n_runs} runs, and its {n} stimfiles ({', '.join(names)}) are not one "
                "per run")
    if runs is not None:
        parts, missing_runs, several = _run_problems(runs, kind)
        missing = bool(missing_runs)
    else:
        missing_runs = None
        nested = [e for e in stimfiles if len(_entry_files(e)) > 1]
        parts = [f"one of its runs has {_names_text([_file_label(f) for f in _entry_files(e)])}"
                 for e in nested]
        several = bool(nested)
        missing = entries < n_runs if kind == "images" else \
            len([e for e in stimfiles if len(_entry_files(e)) == 1]) < n_runs
    text = head + (": " + "; ".join(parts) + "." if parts else ".") + " " + _GUIDANCE[kind]
    if missing:
        at_end = missing_runs is not None and \
            missing_runs == list(range(n_runs - len(missing_runs) + 1, n_runs + 1))
        text += " " + _CONSEQUENCE[(kind, "end" if at_end else "middle")].format(
            runs=_runs_text(missing_runs) if at_end else "", first=min(entries, n_runs) + 1)
    if several:
        text += " " + _CONSEQUENCE[(kind, "several")]
    one = "one per run" if kind == "events" else "one per scan"
    if missing and several:
        text += (f" Link the missing stimfiles and leave {one}, or concatenate only the runs "
                 "that have one.")
    elif missing:
        text += " Link the missing stimfiles, or concatenate only the runs that have one."
    else:
        text += f" Leave {one}, or concatenate only the runs that have one."
    if missing and kind == "events":
        text += " " + _NO_EVENTS
    return text


def stimfiles_one_per_run(stimfiles, n_runs, allow_in_order=False) -> bool:
    """True when ``stimfiles`` (viewGet 'stimfile''s list) give each of ``n_runs`` runs exactly
    one stimfile -- or, with ``allow_in_order`` (MATLAB's behaviour), when no entry holds
    several, whatever their number."""
    sizes = [len(_entry_files(e)) for e in stimfiles]
    return all(k == 1 for k in sizes) and (allow_in_order or len(sizes) == n_runs)


def check_stimfiles_per_run(stimfiles, n_runs, links=None, *, prefix="(getStimvol)",
                            kind="events", allow_in_order=False):
    """Not in MATLAB: raise ValueError (:func:`stimfile_runs_message`) unless each of the
    ``n_runs`` runs of a concatenation has exactly one stimfile. ``allow_in_order`` (MATLAB's
    behaviour, ``matlab=True``) lets another number of stimfiles through -- they are then taken
    in order -- but never a run with several (MATLAB's getStimvol stops at it with an error).
    ``links``: :func:`stimfile_links` (or :func:`_concat_links`' pair), or a function returning
    it (called only to refuse)."""
    entries = list(stimfiles)
    if stimfiles_one_per_run(entries, n_runs, allow_in_order):
        return
    if callable(links):
        links = links()
    raise ValueError(stimfile_runs_message(entries, n_runs, links, prefix=prefix, kind=kind))


def stim_image_problems(stimfiles, n_runs, averages) -> bool:
    """pRF (v2)'s pairing of a concatenation's stimfiles with its runs (not in MATLAB): True when
    MATLAB's pRF cannot use them -- another number of entries than of runs (MATLAB pairs them in
    order and stops at the run after the last: pRFFit.m:128), a run whose scan is not an average
    with several stimfiles, or an average of scans one of which has several (MATLAB stops at
    it). ``stimfiles``: viewGet 'stimfile''s list; ``averages``: for each run whether its scan
    is an average of scans (originalScanNum with several entries, as checkStimForAverages asks,
    pRFFit.m:955-966)."""
    entries = list(stimfiles)
    if len(entries) != n_runs:
        return True
    for e, average in zip(entries, averages):
        if len(_entry_files(e)) <= 1:
            continue
        nested_item = iscell(e) and any(len(_entry_files(x)) > 1 for x in as_cell_items(e))
        if not average or nested_item:
            return True
    return False


def _differences(a, b, ds) -> str:
    """How the events of one stimfile (``b``: names, stimvols, durations) differ from another's
    (``a``), in a few words -- 'condition left: 2 of 5 events at other volumes, by up to 1'
    (``ds``: samples per volume)."""
    names_a, names_b = [str(x) for x in a[0]], [str(x) for x in b[0]]
    if names_a != names_b:
        return f"other conditions: {', '.join(names_b)} against {', '.join(names_a)}"
    out = []
    for k, name in enumerate(names_a):
        va = np.ravel(np.asarray(a[1][k], dtype=float)) if k < len(a[1]) else np.zeros(0)
        vb = np.ravel(np.asarray(b[1][k], dtype=float)) if k < len(b[1]) else np.zeros(0)
        if va.size != vb.size:
            out.append(f"condition {name}: {vb.size} events against {va.size}")
            continue
        moved = va != vb
        if np.any(moved):
            by = float(np.max(np.abs(va[moved] - vb[moved]))) / ds
            m = int(moved.sum())
            out.append(f"condition {name}: {m} of {va.size} event{'' if va.size == 1 else 's'} "
                       f"at {'another volume' if m == 1 else 'other volumes'}, by up to {by:g} "
                       f"volume{'' if by == 1 else 's'}")
            continue
        da = np.ravel(np.asarray(a[2][k], dtype=float)) if k < len(a[2]) else np.zeros(0)
        db = np.ravel(np.asarray(b[2][k], dtype=float)) if k < len(b[2]) else np.zeros(0)
        if not np.array_equal(da, db):
            out.append(f"condition {name}: other durations")
    if len(out) > 3:
        out = out[:3] + [f"{len(out) - 3} more condition{'s' if len(out) > 4 else ''}"]
    return "; ".join(out)


def _check_average_entries(stimfiles, where):
    """A scan without concatInfo (an average, a motion-compensated scan, ...) whose list nests
    several stimfiles in one entry -- a scan it was made from linked to two: refused, MATLAB's
    getStimvol stops with an error there (getStimvol.m:236, ``.filetype`` of a cell)."""
    nested = [e for e in stimfiles if len(_entry_files(e)) > 1]
    if not nested:
        return
    try:
        origs = _originals(*where) if where is not None else []
    except Exception:  # noqa: BLE001  (a d of another session, or one a script built)
        origs = []
    links = _links_of(where, stimfiles, None)
    runs = links[1] if links is not None and links[0] is None else None
    if len(origs) > 1:
        parts = ([f"{r.label} has {_names_text(r.names)}" for r in runs if len(r.names) > 1]
                 if runs is not None else
                 [f"one of them has {_names_text([_file_label(f) for f in _entry_files(e)])}"
                  for e in nested])
        raise ValueError(
            f"(getStimvol) This scan was made from {len(origs)} scans, each of which needs one "
            f"stimfile, but {'; '.join(parts)}. MATLAB's getStimvol stops with an error here. "
            f"Link one stimfile to each scan {_RAW_TOOLS}. {_OWN_LINK}")
    if runs is not None and len(runs) == 1:
        r = runs[0]
        source = r.label.rsplit(", made from ", 1)[-1]
        raise ValueError(
            f"(getStimvol) This scan ({_origin_label(*where)}) takes its stimfile from {source}, "
            f"which is linked to {_names_text(r.names)}; a scan needs one. MATLAB's getStimvol "
            f"stops with an error here. Link one stimfile to {source} {_RAW_TOOLS}. {_OWN_LINK}")
    fs = [_file_label(f) for f in _entry_files(nested[0])]
    raise ValueError(
        f"(getStimvol) A scan this scan was made from is linked to {_names_text(fs)}; a scan "
        f"needs one. MATLAB's getStimvol stops with an error here. Link one stimfile to it "
        f"{_RAW_TOOLS}. {_OWN_LINK}")


def _event_cells(sf, field) -> list:
    """``mylog.<field>`` of an event-times stimfile: one vector per condition. MATLAB's
    viewGetLoadStimFile indexes it with braces (``stimtimes_s{iEvent}``), so anything but a cell
    array stops it with an error: refused here with what the file needs. An empty value is no
    condition (MATLAB's length([]) is 0)."""
    c = sf.mylog[field]
    if not iscell(c):
        if is_empty(c):
            return []
        raise ValueError(
            f"(getStimvol) {_file_label(sf)}: mylog.{field} is not a cell array. An event-times "
            f"stimfile's mylog.{field} needs one cell per condition, each holding that "
            f"condition's {'onset times' if field == 'stimtimes_s' else 'durations'} in seconds "
            "(MATLAB: {[t1 t2 ...], [t1 t2 ...]}; Python: a list of arrays). MATLAB's viewGet "
            "stops with an error on it.")
    return [np.zeros(0) if is_empty(x) else _vec(x) for x in as_cell_items(c)]


def get_stimvol_from_event_times(stimfile, tr, duration=None, *, matlab=False):
    """getStimvol.m's ``[stimOnsets,stimDurations] = getStimvolFromEventTimes(stimfile,tr,duration)``
    ("Farshad's file type"): for each condition of an event-times stimfile, the sample of each
    event -- ``round(stimtimes_s{i}/tr)+1``, MATLAB's round, so the sample whose start is nearest,
    counted from 1 at the first volume (junk frames included); ``tr`` is the frame period over
    the design supersampling -- and its duration in samples: ``max(1, round(duration/tr))`` for a
    ``duration`` given (seconds), else ``max(1, round(stimdurations_s{i}/tr))`` per event when the
    file has durations, else 1. ``stimfile``: the loaded stimfile (viewGet 'stimfile''s struct,
    with ``mylog``) or the ``mylog`` struct itself.

    Not MATLAB's: an empty ``mylog.stimdurations_s`` counts as none (MATLAB's viewGet stops at it
    for a file with conditions, viewGet.m:4794); a condition with another number of durations
    than of event times is refused -- MATLAB keeps both vectors, and getStimvol's later steps
    pair the events with the first durations or stop at an index error (getStimvol.m:352,
    :368) --; ``matlab=True`` keeps them as MATLAB does."""
    sf = stimfile if "mylog" in stimfile else MatStruct(mylog=stimfile)
    times = _event_cells(sf, "stimtimes_s")
    mylog = sf.mylog
    have = "stimdurations_s" in mylog and not is_empty(mylog.stimdurations_s)
    file_durations = _event_cells(sf, "stimdurations_s") if have else None
    if file_durations is not None and len(file_durations) < len(times):
        # MATLAB: stimdurations_s{i} past its end, an index error
        raise ValueError(f"(getStimvol) {_file_label(sf)}: mylog.stimdurations_s has "
                         f"{len(file_durations)} conditions, mylog.stimtimes_s {len(times)}: "
                         "it needs one duration per event of each condition")
    onsets, durations = [], []
    for i, t in enumerate(times):
        on = np.asarray(mround(t / tr), dtype=float).reshape(-1) + 1
        if duration is not None and not is_empty(duration):
            dur = np.maximum(np.ones(on.shape), float(mround(_scalar(duration) / tr)))
        elif file_durations is not None:
            fd = file_durations[i]
            if fd.size != on.size and not matlab:
                # MATLAB keeps the two vectors of different lengths, and the later steps
                # (getStimvol.m:352-369) then fail or pair events with other events' durations
                raise ValueError(f"(getStimvol) {_file_label(sf)}: condition {i + 1} has "
                                 f"{on.size} event times but {fd.size} durations")
            dur = np.maximum(1.0, np.asarray(mround(fd / tr), dtype=float).reshape(-1))
        else:
            dur = np.ones(on.shape)
        onsets.append(on)
        durations.append(np.asarray(dur, dtype=float))
    return onsets, durations


def get_stimvol_from_stim_ts(stimfile):
    """getStimvol.m's ``stimvol = getStimvolFromStimTS(stimfile)`` (viewGet's 'afni' type: a
    MAT-file holding ``stimts``, volumes x conditions, an AFNI -stim_file style 0/1 time series
    per condition): for each column the volumes (from 1, junk frames included) where it is not 0
    (``find(stimts(:,i))'``; NaN counts as not 0, as in MATLAB). A 1-D array (Python) is one
    condition; more than two dimensions are read as MATLAB's ``size`` does (columns
    ``size(stimts,2)*size(stimts,3)*...``)."""
    ts = np.asarray(stimfile.stimts)
    if ts.ndim == 0:
        ts = ts.reshape(1, 1)
    elif ts.ndim == 1:
        ts = ts.reshape(-1, 1)
    elif ts.ndim > 2:
        ts = ts.reshape(ts.shape[0], -1, order="F")
    return [np.flatnonzero(ts[:, i]).astype(float) + 1 for i in range(ts.shape[1])]


def _stimvol_of_file(sf) -> list:
    """getStimvol.m:261-274: a stimvol file's ``stimvol``, each condition 1 x n -- n x 1 turned
    with MATLAB's message, a matrix refused with MATLAB's error. An empty value is no condition
    (MATLAB's length([]) is 0); a value that is not a cell array -- numbers, which MATLAB's brace
    indexing stops at (getStimvol.m:265) -- is refused, saying what the file needs (as an
    event-times file's stimtimes_s)."""
    raw = sf.stimvol
    if not iscell(raw):
        if is_empty(raw):
            return []
        raise ValueError(
            f"(getStimvol) {_file_label(sf)}: stimvol is not a cell array. A stimvol file's "
            "stimvol needs one cell per condition, each holding that condition's volume numbers "
            "(MATLAB: {[v1 v2 ...], [v1 v2 ...]}; Python: a list of arrays). MATLAB's getStimvol "
            "stops with an error on it.")
    out = []
    for j, s in enumerate(as_cell_items(raw), start=1):
        a = np.asarray(s, dtype=float)
        if a.ndim == 2 and a.shape[0] > 1:
            if a.shape[1] == 1:
                mlr.disp(f"(getStimvol) Stimvol{{{j}}} converted from {a.shape[0]}x1 to "
                         f"1x{a.shape[0]} array")
            else:
                raise ValueError(f"(getStimvol) Stimvol{{{j}}} is {a.shape[0]}x{a.shape[1]} "
                                 "must be 1xn")
        out.append(np.ravel(a))
    return out


def _is(x, text) -> bool:
    return isinstance(x, str) and x == text


def _supersampling(var, stimfiles, tr):
    """getStimvol.m:128-220: ``(designSupersampling, estimationSupersampling)`` from
    supersamplingMode -- 'Automatic': the largest factor at which every event time and duration
    of event-times stimfiles falls on a sample (remainders over the frame period in steps of
    :data:`RESOLUTION_LIMIT`, their greatest common factor), with MATLAB's messages for mgl,
    AFNI and stimvol files and its getStimvol.m:181 duration quirk; 'Set value': the given
    factors --, and ``var.stimDuration`` as MATLAB leaves it (``var`` is the caller's copy)."""
    mode = var.get("supersamplingMode") if "supersamplingMode" in var else None
    if _is(mode, "Automatic"):
        time_rem = []
        for sf in stimfiles:
            if "eventtimes" in str(sf.filetype):
                for t in _event_cells(sf, "stimtimes_s"):
                    time_rem += [mrem(x, tr) for x in t]
            else:
                mlr.disp("(getStimvol) off TR stim onset is not supported for mgl or afni files. "
                         "Forcing stim on (sub)sample onset")
                time_rem = []
                break
        duration_rem = []
        if "stimDurationMode" in var:
            if _is(var.stimDurationMode, "From file"):
                for sf in stimfiles:
                    if "eventtimes" in str(sf.filetype):
                        # (an empty stimdurations_s, which MATLAB's braces stop at, as missing)
                        if "stimdurations_s" in sf.mylog and not is_empty(sf.mylog.stimdurations_s):
                            durs = _event_cells(sf, "stimdurations_s")
                            for i_type in range(len(_event_cells(sf, "stimtimes_s"))):
                                if i_type >= len(durs):
                                    raise ValueError(
                                        f"(getStimvol) {_file_label(sf)}: mylog.stimdurations_s "
                                        "has fewer conditions than mylog.stimtimes_s")
                                duration_rem += [mrem(x, tr) for x in durs[i_type]]
                        else:
                            mlr.disp("(getStimvol) Field stimdurations_s missing, using "
                                     "stimDuration = 1 (sub)frame")
                            duration_rem = []
                            var.stimDuration = tr
                            break
                    else:
                        mlr.disp("(getStimvol) Stim duration from files not supported for mgl or "
                                 "afni files, using stimDuration = 1 (sub)frame")
                        duration_rem = []
                        var.stimDuration = tr
                        break
            else:
                if isinstance(var.stimDuration, str):              # MATLAB: eval
                    from ..core.mlrutil import str2num
                    var.stimDuration = str2num(var.stimDuration)
                if not is_empty(var.stimDuration):
                    r = mrem(_scalar(var.stimDuration), tr)
                    duration_rem.append(r)
                    if r:
                        for sf in stimfiles:
                            if str(sf.filetype) != "eventtimes":
                                # getStimvol.m:181 (kept): tr*rem(duration,tr), not a rounding
                                var.stimDuration = tr * r
                                mlr.disp("(getStimvol) Stim duration that are not multiple of the "
                                         "frame period are not supported for mgl or afni files, "
                                         "rounding stimDuration to %f sec" % var.stimDuration)
                                duration_rem = []
                                break
        else:
            var.stimDuration = tr
        rem = np.asarray(time_rem + duration_rem + [tr], dtype=float)
        rem = np.asarray(mround(rem / RESOLUTION_LIMIT), dtype=float).reshape(-1)
        rem = np.unique(rem[rem != 0])
        factor = 0
        for r in rem:
            factor = math.gcd(factor, int(r))
            if factor == 1:
                break
        design = float(mround(tr / (factor * RESOLUTION_LIMIT)))
        return design, design
    if _is(mode, "Set value"):
        estimation = _scalar(var.estimationSupersampling)
        if "designSupersampling" in var and not is_empty(var.designSupersampling):
            design = _scalar(var.designSupersampling)
        else:
            # getStimvol.m:210-213: MATLAB's warning() (its text; MATLAB adds the backtrace
            # lines when the warning backtrace is on). An empty designSupersampling counts as
            # none: MATLAB goes on with [] in its arithmetic -- an event-times file's events
            # vanish (round(t/(tr/[])) is empty), other files stop it at their first condition
            # with events
            mlr.disp("Warning: supersampleMode is Set value but no designSupersampling field. "
                     "Recomputing old GLM result?")
            design = 1.0
        return design, estimation
    return 1.0, 1.0


def _same_events(a, b) -> bool:
    """Two stimfiles' results (names, stimvols, durations) equal."""
    if [str(x) for x in a[0]] != [str(x) for x in b[0]] or len(a[1]) != len(b[1]) \
            or len(a[2]) != len(b[2]):
        return False
    for x, y in zip(list(a[1]) + list(a[2]), list(b[1]) + list(b[2])):
        if not np.array_equal(np.ravel(np.asarray(x, dtype=float)),
                              np.ravel(np.asarray(y, dtype=float))):
            return False
    return True


def get_stimvol(d, stim_variable=None, v=None, scan=None, group=None, return_only_stimvol=None,
                *, matlab=None):
    """``d = getStimvol(d,varname)`` / ``stimvol = getStimvol(view,varname)``.

    ``d`` needs ``stimfile``, ``tr`` and ``dim`` (``concatInfo``, ``junkFrames`` and
    ``volTrigRatio`` are used when present); pass ``v`` (and ``scan``/``group``) instead to have
    those read from the view. Sets ``d.stimvol`` (one vector of 1-based design samples per
    condition: frames, or frames times the design supersampling), ``d.stimNames``,
    ``d.stimDurations`` (in samples), ``d.trialNum`` and the supersampling factors, shifting each
    run of a concatenation into the concatenated time base. Returns ``d``, or just the stimvol
    list when called with a view.

    Every stimfile type of viewGet 'stimfile' is read: mgl (the variable named by ``varname``,
    getStimvolFromVarname), event times (``mylog.stimtimes_s`` in seconds, with durations from
    ``mylog.stimdurations_s`` or ``stimDuration``, sub-frame onsets with GLM_v2's supersampling:
    :func:`get_stimvol_from_event_times`), AFNI (``stimts``, volumes x conditions:
    :func:`get_stimvol_from_stim_ts`) and stimvol files (``stimvol``, ``stimNames``). Not
    ported: mgl's old trace stimfiles (getStimvolFromTraces) and a cell of variables.

    Fixed on purpose (docs/differences.md): a concatenation needs exactly one stimfile per run --
    a run whose original scan has no stimfile (viewGet 'stimfile' leaves it out of the list, and
    MATLAB takes the list in order: the events of the runs after it land in the run before them,
    the last run gets none, without a word) or one with several (linked to two, or an average of
    scans: viewGet nests them in the run's entry, and MATLAB stops with an error) -- it raises
    ValueError naming the runs (:func:`check_stimfiles_per_run`); so does a concatenation linked
    itself to fewer stimfiles than it has runs (MATLAB takes them as the first runs'). ``matlab=
    True`` (default: :data:`MATLAB_STIMFILES_IN_ORDER`) takes another number of stimfiles in order
    as MATLAB does (a stimfile past the last run then fails: IndexError); a run with several is
    refused either way. A scan without concatInfo with several stimfiles (an average;
    getStimvol.m:383-386: MATLAB says '(getStimvol) No concatInfo found for multiple stimfiles'
    and keeps the first stimfile's events) gets the first's events too; the port reads the others
    and, when their events differ, warns once how (the user's decision of 2026-12-06: averaging
    is allowed whatever the stimfiles, an average may serve another purpose); ``matlab=True``
    reads as MATLAB, without comparing. A stimfile linked to the average scan itself is read
    instead of its scans', in MATLAB too. With ``matlab=True`` also: an unknown stimfile type gives MATLAB's line
    '(getStimvol) Unknown stimfile type: ...' and no events (by default: ValueError); a condition
    of an event-times file with another number of durations than of event times keeps both, as
    MATLAB pairs them (by default: refused); 'Block' gives each condition its durations in sample
    order, MATLAB's (by default each event its own: the same for events in time order, each in a
    sample of its own); of two conditions of a concatenation's first stimfile with one name the
    last one's events stay (by default both are kept, put together as later runs' are). Every
    other difference is a crash of MATLAB's fixed (docs/differences.md).
    """
    from ..core.view import to_cell, view_get

    if iscell(stim_variable) and not isinstance(stim_variable, MatStruct):
        raise NotImplementedError("(getStimvol) a cell array of stimVariables is not ported")

    if d is None or not isinstance(d, MatStruct) or "stimfile" not in d:
        if v is None:
            raise ValueError("(getStimvol) stimFile is not loaded")
        if return_only_stimvol is None:
            return_only_stimvol = d is None
        d = d if isinstance(d, MatStruct) else MatStruct()
        scan = scan if scan is not None else view_get(v, "curScan")
        group = group if group is not None else view_get(v, "curGroup")
        if "dim" not in d:
            dim = np.ravel(np.asarray(view_get(v, "scanDims", scan, group), dtype=float))[:3]
            d.dim = np.append(dim, float(view_get(v, "nFrames", scan, group))).reshape(1, -1)
        d.stimfile = view_get(v, "stimFile", scan, group)
        if "tr" not in d:
            d.tr = float(view_get(v, "framePeriod", scan, group))
        if "concatInfo" not in d:
            d.concatInfo = view_get(v, "concatInfo", scan, group)
        if "junkFrames" not in d:
            d.junkFrames = view_get(v, "totalJunkedFrames", scan, group)
        d.volTrigRatio = view_get(v, "auxParam", "volTrigRatio", scan, group)
        where = (scan, group)              # (the refusals' messages name the runs with them)
    else:
        where = (d.scanNum, d.groupNum) if "scanNum" in d and "groupNum" in d else None
    try:
        where = None if where is None else (int(_scalar(where[0])), int(_scalar(where[1])))
    except (TypeError, ValueError, IndexError):
        where = None
    if return_only_stimvol is None:
        return_only_stimvol = False

    stimfiles = as_cell_items(d.stimfile)
    if not stimfiles:
        raise ValueError("(getStimvol) No stimfiles found")

    var0 = stim_variable if isinstance(stim_variable, MatStruct) else MatStruct(varname=stim_variable)
    d.varname = var0
    var = var0.copy(deep=False)                   # (MATLAB's var: a copy it changes)
    if "stimDuration" not in var:
        var.stimDuration = np.zeros((0, 0))       # getStimvol.m:128-130
    tr = _scalar(d.tr)

    junk = d.get("junkFrames") if "junkFrames" in d else None
    concat = d.get("concatInfo") if "concatInfo" in d else None
    has_concat = not is_empty(concat)
    rt = (np.atleast_2d(np.asarray(concat.runTransition, dtype=float))
          if has_concat and "runTransition" in concat else None)
    in_order = MATLAB_STIMFILES_IN_ORDER if matlab is None else bool(matlab)
    first_of_average = bool(matlab)  # (MATLAB's way: the first stimfile, the others unread)
    strict = bool(matlab)            # (MATLAB's way for the rest: no events for an unknown type,
    #                                  durations kept as MATLAB pairs them, last of a duplicate name)
    # (port) a concatenation: one stimfile per run; an average: one per scan it was made from
    if rt is not None:
        check_stimfiles_per_run(stimfiles, rt.shape[0],
                                lambda: _links_of(where, stimfiles, rt.shape[0]),
                                allow_in_order=in_order)
    elif not has_concat:
        stimfiles = [e for e in stimfiles if _entry_files(e)]
        _check_average_entries(stimfiles, where)

    design_ss, estimation_ss = _supersampling(var, stimfiles, tr)
    ds = int(round(design_ss))
    if design_ss != 1:
        for sf in stimfiles:                                   # getStimvol.m:222-229
            if str(sf.filetype) != "eventtimes":
                raise ValueError("(getStimvol) TR supersampling and/or durations that are not "
                                 "multiples of the TR are not supported for mgl or afni files.")

    junk = np.zeros(len(stimfiles)) if is_empty(junk) else _vec(junk)
    vol_trig_ratio = as_cell_items(d.get("volTrigRatio")) \
        if "volTrigRatio" in d and not is_empty(d.get("volTrigRatio")) else None
    duration_mode = var.get("stimDurationMode") if "stimDurationMode" in var else None

    d.trialNum = [None] * len(stimfiles)
    results = []
    unknown = False
    for i, sf in enumerate(stimfiles):
        filetype = str(sf.filetype)
        stim_names, durations = [], None
        if filetype == "mgl":
            if "stimtrace" in var:
                raise NotImplementedError("(getStimvol) getStimvolFromTraces is not ported")
            stimvol, stim_names, d.trialNum[i] = get_stimvol_from_varname(var, sf.myscreen, sf.task)
        elif filetype == "eventtimes":
            if _is(duration_mode, "From file"):
                var.stimDuration = np.zeros((0, 0))    # the durations come from the file
            stimvol, durations = get_stimvol_from_event_times(sf, tr / design_ss, var.stimDuration,
                                                              matlab=strict)
            if "stimNames" in sf:
                stim_names = [str(s) for s in as_cell_items(sf.stimNames)]
        elif filetype == "afni":
            stimvol = get_stimvol_from_stim_ts(sf)
            if "stimNames" in sf:
                stim_names = [str(s) for s in as_cell_items(sf.stimNames)]
        elif filetype == "stimvol":
            stimvol = _stimvol_of_file(sf)
            if "stimNames" in sf:
                stim_names = [str(s) for s in as_cell_items(sf.stimNames)]
        elif strict:
            # getStimvol.m:279-282: MATLAB's line, and d returned with no events (d.stimvol = {})
            mlr.disp(f"(getStimvol) Unknown stimfile type: {filetype}")
            unknown = True
            break
        else:
            # MATLAB prints this and returns d with no events (getStimvol.m:279-282), which the
            # analysis then fits without a word
            raise ValueError(f"(getStimvol) Unknown stimfile type: {filetype} ({_file_label(sf)} "
                             "holds none of mylog, stimts, myscreen and stimvol: viewGet's "
                             "stimfile types). MATLAB's getStimvol prints that line and returns "
                             "no events, which the analysis then fits without a word "
                             "(get_stimvol(..., matlab=True) does the same).")
        stim_names = list(stim_names) + [str(k + 1) for k in range(len(stim_names), len(stimvol))]

        # getStimvol.m:291-310: volTrigRatio more volumes than triggers (not for event times)
        if filetype != "eventtimes" and vol_trig_ratio is not None:
            if i < len(vol_trig_ratio):
                ratio = vol_trig_ratio[i]
                if iscell(ratio) and not (isinstance(ratio, list) and not ratio):
                    mlr.disp(f"(getStimvol) !!! volTrigRatio is not a scalar for component scan: "
                             f"{i + 1}. Ignoring")
                elif not is_empty(ratio):
                    ratio = _scalar(ratio)
                    stimvol = [s * ratio - (ratio - 1) for s in stimvol]
            else:
                mlr.disp(f"(getStimvol) !!! volTrigRatio missing entry for component scan: "
                         f"{i + 1}. Ignoring")

        if _is(duration_mode, "Block"):
            # getStimvol.m:312-331: every event lasts until the next event of any type, the last
            # until the end of the run
            if rt is None:
                run_length = int(_vec(d.dim)[-1]) * ds
            else:
                run_length = int(np.diff(rt[i])[0]) * ds + 1
            # (port) the run's samples where the events are counted: the stimfile's samples
            # still include the junk frames (they come off below, getStimvol.m:344-348), the
            # run's length does not. MATLAB ends the blocks with every event of the stimfile --
            # also those in the junk frames or past the run's end, which are then removed -- and
            # the last one at runLength+1 counted from the stimfile's first sample: a block can
            # run past the run's end (to an event the run no longer has) or end junkFrames early,
            # even with a negative duration. Here only the events within the run's samples end
            # blocks, the last at the run's end; matlab=True keeps MATLAB's (docs/differences.md)
            lo = 0 if strict else int(round(
                float(junk[i] if i < junk.size or rt is not None else junk[0]) * design_ss))
            run_end = run_length + lo
            onsets = [np.asarray(s, dtype=float).reshape(-1) for s in stimvol]
            valid = [np.isfinite(s) & (s >= 1) for s in onsets]
            counted = valid if strict else [ok & (s > lo) & (s <= run_end)
                                            for s, ok in zip(onsets, valid)]
            rows = max([run_end] + [int(np.max(s[ok])) for s, ok in zip(onsets, valid)
                                    if np.any(ok)])
            stim = np.zeros((rows, len(stimvol)), dtype=bool)
            for k, (s, ok) in enumerate(zip(onsets, counted)):
                stim[s[ok].astype(np.int64) - 1, k] = True
            starts = np.flatnonzero(stim.any(axis=1))
            all_durations = np.zeros(rows)
            all_durations[starts] = np.diff(np.append(starts, run_end))
            if not strict:
                # (the events outside the run's samples -- removed below -- a duration of 1
                #  meanwhile; their samples are no block's start)
                for s, ok, c in zip(onsets, valid, counted):
                    all_durations[s[ok & ~c].astype(np.int64) - 1] = 1.0
            # (each event's own duration, in the order of its stimvol -- the same as MATLAB's for
            # the sorted, distinct volumes of a condition; events before the first sample, which
            # MATLAB cannot index, get 1 and are removed with the junk frames below)
            durations = [np.where(ok, all_durations[np.where(ok, s, 1).astype(np.int64) - 1], 1.0)
                         for s, ok in zip(onsets, valid)]
            if strict:
                # MATLAB's allDurations(logical(stimMatrix(:,iStim)))': one duration per distinct
                # sample of the condition, in sample order -- for a condition whose events are
                # not in time order, or share a sample, other events' durations, or fewer (a
                # condition with an event before the first sample stops MATLAB: the port's kept)
                durations = [all_durations[np.unique(s.astype(np.int64)) - 1] if np.all(ok) else dur
                             for s, ok, dur in zip(onsets, valid, durations)]
        if durations is None or len(durations) == 0:
            # getStimvol.m:333-342: the duration the user gave, in samples, or one sample;
            # MATLAB's round (Python's sends halves to the even neighbour), doubles
            stim_duration = var.stimDuration
            if not is_empty(stim_duration):
                n_samples = float(max(1, int(mround(_scalar(stim_duration) / tr * design_ss))))
                durations = [np.full(np.size(s), n_samples) for s in stimvol]
            else:
                durations = [np.ones(np.size(s)) for s in stimvol]
        stimvol = [np.asarray(s, dtype=float).reshape(-1) for s in stimvol]
        durations = [np.asarray(x, dtype=float).reshape(-1) for x in durations]

        # getStimvol.m:344-372: the junk frames out, events after the run's end removed
        # (an average's junk frames: one total, its runs' -- MATLAB's junkFrames(i) fails at the
        # second stimfile unless loadScan made them zeros, one per stimfile)
        junk_i = junk[i] if i < junk.size or rt is not None else junk[0]
        runlen = int(_vec(d.dim)[-1]) * ds if rt is None else int(np.diff(rt[i])[0]) * ds + 1
        for k in range(len(stimvol)):
            if np.size(stimvol[k]) == 0:
                continue
            stimvol[k] = stimvol[k] - junk_i * design_ss
            keep = stimvol[k] > 0
            # (MATLAB's x(mask): the same as x[mask] where durations pair with the events --
            # always, unless matlab=True kept a file's or 'Block''s other number of durations)
            durations[k], stimvol[k] = _logical_index(durations[k], keep), stimvol[k][keep]
            over = stimvol[k] > runlen
            if np.any(over):
                if rt is None:
                    mlr.disp(f"(getStimvol) Removing {int(over.sum())} event(s) from scan since "
                             "they happen after the last volume of the scan ")
                else:
                    run_files = as_cell_items(concat.get("filename")) if "filename" in concat \
                        else []
                    run_file = str(run_files[i]) if i < len(run_files) else ""
                    mlr.disp(f"(getStimvol) Removing {int(over.sum())} event(s) from concatenated "
                             f"scan {i + 1}:{run_file} since they happen after the last volume "
                             f"({runlen}) of the scan ")
                if d.trialNum[i] is not None and k < len(d.trialNum[i]):
                    # MATLAB indexes trialNum with a mask that the '>0' step above already made
                    # shorter (trialNum keeps the events before the junk frames), which silently
                    # keeps a prefix; the same here. (A concatenation whose earlier run had an mgl
                    # stimfile and whose event-times run has an event past its end stops MATLAB
                    # at d.trialNum{i}, getStimvol.m:367: no trialNum for that run here.)
                    d.trialNum[i][k] = _logical_index(np.asarray(d.trialNum[i][k]), ~over)
                durations[k], stimvol[k] = _logical_index(durations[k], ~over), stimvol[k][~over]
        results.append((stim_names, stimvol, durations))

        if i == 0:
            d.stimNames, d.stimvol, d.stimDurations = stim_names, stimvol, durations
        elif not has_concat:
            # getStimvol.m:383-386: no concatInfo for several stimfiles (an average): MATLAB says
            # so and keeps the first stimfile's events
            if i == 1:
                mlr.disp("(getStimvol) No concatInfo found for multiple stimfiles")
            if first_of_average:
                break                        # (MATLAB returns here, after the second file)
        else:
            # getStimvol.m:390-411: the conditions merged by name -- union's names, the earlier
            # runs' names first (each once, in their order), then this run's new ones; MATLAB
            # puts the earlier runs' stimvols back with d.stimvol(whichStims) = oldStimvol, so of
            # two conditions of the first stimfile with one name only the last one's events stay
            # (matlab=True); here they are put together, as this run's are appended
            old_names, old_vol, old_dur = list(d.stimNames), d.stimvol, d.stimDurations
            new_names = []
            for n in old_names + list(stim_names):
                if n not in new_names:
                    new_names.append(n)
            d.stimNames = new_names
            d.stimvol = [np.zeros(0)] * len(new_names)
            d.stimDurations = [np.zeros(0)] * len(new_names)
            for k, n in enumerate(old_names):
                idx = new_names.index(n)
                if strict:
                    d.stimvol[idx], d.stimDurations[idx] = old_vol[k], old_dur[k]
                else:
                    d.stimvol[idx] = np.append(d.stimvol[idx], old_vol[k])
                    d.stimDurations[idx] = np.append(d.stimDurations[idx], old_dur[k])
            offset = (rt[i, 0] - 1) * design_ss
            for k, n in enumerate(stim_names):
                idx = new_names.index(n)
                d.stimvol[idx] = np.append(d.stimvol[idx], stimvol[k] + offset)
                d.stimDurations[idx] = np.append(d.stimDurations[idx], durations[k])

    d.estimationSupersampling = float(estimation_ss)
    d.designSupersampling = float(design_ss)
    if unknown:
        # MATLAB returns there with d.stimvol = {} (d.stimNames as the earlier runs left it:
        # none here when it was the first stimfile; and before the fields below, which here are
        # set all the same)
        d.stimvol = []
        d.stimDurations = []
        d.stimNames = to_cell(list(d.stimNames) if "stimNames" in d else [])
        return d.stimvol if return_only_stimvol else d

    if not has_concat and len(results) > 1 and not first_of_average:
        # (port) the first stimfile's events, as MATLAB's -- an average of runs of one stimulus
        # sequence has the same events in every stimfile; when they differ, a warning saying how
        # (the user's decision of 2026-12-06: averaging is not refused, an average may be made
        # for another purpose). Also for a scan of group Raw linked to several (viewGet lists
        # them, none nested)
        names = [_file_label(sf) for sf in stimfiles]
        differ = [k for k in range(1, len(results)) if not _same_events(results[0], results[k])]
        if differ:
            key = tuple(str(sf.get("filename", "")) if isinstance(sf, MatStruct) else str(sf)
                        for sf in stimfiles) + (str(names),)
            if key not in _WARNED_AVERAGES:
                _WARNED_AVERAGES.add(key)
                how = (_differences(results[0], results[differ[0]], design_ss)
                       if len(differ) == 1 else
                       "; ".join(f"{names[k]}: {_differences(results[0], results[k], design_ss)}"
                                 for k in differ))
                mlr.warn(
                    f"(getStimvol) This scan has no concatInfo but {len(names)} stimfiles "
                    f"({', '.join(names)}), and the events of "
                    f"{', '.join(names[k] for k in differ)} are not those of {names[0]} ({how}): "
                    f"using {names[0]}'s events, as MATLAB's getStimvol does. That is right for an "
                    "average of runs of one stimulus sequence; if the scans averaged showed "
                    "different sequences, an event-related or GLM analysis of this scan mixes "
                    "responses to different events -- analyse the runs as a concatenation instead "
                    "(Analysis > Concatenate Time Series), or link the stimfile that fits this scan "
                    "to the scan itself (Edit > Scan > Link Stimfile: a scan's own link is read "
                    "before those of the scans it was made from, in MATLAB too). A scan of group "
                    "Raw linked to several stimfiles needs one (mrpytools set-stimfile, or Edit > "
                    "Scan > Set Stimfiles... in the mrLoadRet window).")
        else:
            mlr.disp(f"(getStimvol) The {len(names)} stimfiles of this scan ({', '.join(names)}) "
                     f"hold the same events: using {names[0]}'s")

    if "designSupersampling" in var and not is_empty(var.designSupersampling) \
            and design_ss != _scalar(var.designSupersampling) \
            and (has_concat or len(stimfiles) < 2):
        # (MATLAB returns at 'No concatInfo found for multiple stimfiles', before this)
        mlr.warn(f"(getStimvol) Design super-sampling changed to {int(design_ss)}")
    if "eventRelatedVarname" in d:                    # getStimvol.m:441-448
        d.eventRelatedVarname = d.varname.varname if "varname" in d.varname else d.varname
    d.stimNames = to_cell(list(d.stimNames))
    return d.stimvol if return_only_stimvol else d
