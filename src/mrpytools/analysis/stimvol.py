"""Stimulus volumes from mgl stimfiles.

Ports ``Analysis/EventRelated/getStimvol.m`` together with the two mgl functions it needs,
``getTaskParameters.m`` and ``getStimvolFromVarname.m`` (plus ``getVarFromParameters.m``).

``get_task_parameters`` replays ``myscreen.events`` to recover, for every trial, the volume it
started on and the value each task parameter had; ``get_stimvol_from_varname`` turns a variable
name into one list of volume numbers per condition; ``get_stimvol`` does that for each stimfile of
a scan and shifts the volumes of a concatenation into the concatenated time base.

Only the mgl ('mgl') and pre-computed ('stimvol') stimfile types are ported -- 'eventtimes'
and 'afni' files, TR supersampling and stimulus durations raise instead.
"""

from __future__ import annotations

import re

import numpy as np

from ..core.mlr import mlr
from ..io.matfile import MatStruct, is_empty
from ..mlab import as_cell_items, iscell, mrem, mround

__all__ = ["get_stimvol", "get_stimvol_from_varname", "get_task_parameters",
           "get_var_from_parameters", "get_task_varnames", "num2str"]


# ------------------------------------------------------------------------------- helpers
def _scalar(x) -> float:
    return float(np.ravel(np.asarray(x, dtype=float))[0])


def _vec(x) -> np.ndarray:
    return np.ravel(np.asarray(x, dtype=float))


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
            mlr.disp("(getStimvolFromVarname) Found one task with multiple phases")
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
def get_stimvol(d, stim_variable=None, v=None, scan=None, group=None, return_only_stimvol=None):
    """``d = getStimvol(d,varname)`` / ``stimvol = getStimvol(view,varname)``.

    ``d`` needs ``stimfile``, ``tr`` and ``dim`` (``concatInfo`` and ``junkFrames`` are used when
    present); pass ``v`` (and ``scan``/``group``) instead to have those read from the view.
    Sets ``d.stimvol`` (one 1-based volume vector per condition), ``d.stimNames``,
    ``d.stimDurations`` and ``d.trialNum``, shifting each run of a concatenation into the
    concatenated time base. Returns ``d``, or just the stimvol list when called with a view.
    """
    from ..core.view import to_cell, view_get

    if iscell(stim_variable) and not isinstance(stim_variable, MatStruct):
        raise NotImplementedError("(getStimvol) a cell array of stimVariables is not ported")

    if d is None or not isinstance(d, MatStruct) or "stimfile" not in d:
        if v is None:
            raise ValueError("(getStimvol) stimFile is not loaded")
        if return_only_stimvol is None:
            return_only_stimvol = d is None
        src, d = (d if isinstance(d, MatStruct) else MatStruct()), None
        d = src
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
    if return_only_stimvol is None:
        return_only_stimvol = False

    stimfiles = as_cell_items(d.stimfile)
    if not stimfiles:
        raise ValueError("(getStimvol) No stimfiles found")

    var = stim_variable if isinstance(stim_variable, MatStruct) else MatStruct(varname=stim_variable)
    d.varname = var
    tr = _scalar(d.tr)
    mode = var.get("supersamplingMode") if "supersamplingMode" in var else None
    duration_mode = var.get("stimDurationMode") if "stimDurationMode" in var else None
    stim_duration = var.get("stimDuration") if "stimDuration" in var else None
    if mode == "Automatic":
        # getStimvol.m:133-206 for the stimfile types ported (mgl, stimvol): no sub-frame onsets
        # or durations, so supersampling 1; MATLAB's messages, and its :181 duration quirk (a
        # duration that is not a multiple of the frame period becomes tr*rem(duration, tr) --
        # the dialogs round it to a multiple first, so only scripts reach it)
        if any("eventtimes" not in str(sf.filetype) for sf in stimfiles):
            mlr.disp("(getStimvol) off TR stim onset is not supported for mgl or afni files. "
                     "Forcing stim on (sub)sample onset")
        if "stimDuration" in var and "stimDurationMode" in var:
            if duration_mode == "From file":
                mlr.disp("(getStimvol) Stim duration from files not supported for mgl or afni "
                         "files, using stimDuration = 1 (sub)frame")
                stim_duration = tr
            else:
                if isinstance(stim_duration, str):
                    from ..core.mlrutil import str2num
                    stim_duration = str2num(stim_duration)
                if not is_empty(stim_duration) and mrem(_scalar(stim_duration), tr):
                    stim_duration = tr * mrem(_scalar(stim_duration), tr)   # getStimvol.m:181 quirk
                    mlr.disp("(getStimvol) Stim duration that are not multiple of the frame "
                             "period are not supported for mgl or afni files, rounding "
                             "stimDuration to %f sec" % stim_duration)
        else:
            stim_duration = tr
        design_ss = estimation_ss = 1.0
    elif mode == "Set value":
        estimation_ss = _scalar(var.estimationSupersampling)
        if "designSupersampling" in var and not is_empty(var.designSupersampling):
            design_ss = _scalar(var.designSupersampling)
        else:
            mlr.disp("(getStimvol) supersampleMode is Set value but no designSupersampling field. "
                     "Recomputing old GLM result?")
            design_ss = 1.0
    else:
        design_ss = estimation_ss = 1.0
    if design_ss != 1:
        raise ValueError("(getStimvol) TR supersampling and/or durations that are not multiples "
                         "of the TR are not supported for mgl or afni files.")

    junk = d.get("junkFrames") if "junkFrames" in d else None
    junk = np.zeros(len(stimfiles)) if is_empty(junk) else _vec(junk)
    concat = d.get("concatInfo") if "concatInfo" in d else None
    vol_trig_ratio = as_cell_items(d.get("volTrigRatio")) if "volTrigRatio" in d else []

    d.trialNum = [None] * len(stimfiles)
    for i, sf in enumerate(stimfiles):
        filetype = str(sf.filetype)
        if filetype == "mgl":
            if "stimtrace" in var:
                raise NotImplementedError("(getStimvol) getStimvolFromTraces is not ported")
            stimvol, stim_names, d.trialNum[i] = get_stimvol_from_varname(var, sf.myscreen, sf.task)
        elif filetype == "stimvol":
            stimvol = [_vec(s) for s in as_cell_items(sf.stimvol)]
            stim_names = [str(s) for s in as_cell_items(sf.get("stimNames"))]
        else:
            raise NotImplementedError(f"(getStimvol) stimfile type '{filetype}' is not ported")
        stim_names = list(stim_names) + [str(k + 1) for k in range(len(stim_names), len(stimvol))]

        if i < len(vol_trig_ratio) and not is_empty(vol_trig_ratio[i]):
            ratio = _scalar(vol_trig_ratio[i])
            stimvol = [s * ratio - (ratio - 1) for s in stimvol]

        if duration_mode == "Block":
            run_length = (int(_vec(d.dim)[-1]) * int(design_ss) if is_empty(concat) else
                          int(np.diff(np.atleast_2d(np.asarray(concat.runTransition,
                                                               dtype=float))[i])[0])
                          * int(design_ss) + 1)
            rows = max([run_length] + [int(np.max(s)) for s in stimvol if np.size(s)])
            stim = np.zeros((rows, len(stimvol)), dtype=bool)
            for k, s in enumerate(stimvol):
                stim[np.asarray(s, dtype=np.int64) - 1, k] = True
            onsets = np.flatnonzero(stim.any(axis=1))
            all_durations = np.zeros(rows)
            all_durations[onsets] = np.diff(np.append(onsets, run_length))
            durations = [all_durations[stim[:, k]] for k in range(len(stimvol))]
        elif stim_duration is not None and not is_empty(stim_duration):
            # getStimvol.m:337 max(1,round(stimDuration/tr*designSupersampling)) with MATLAB's
            # round (Python's round sends halves to the even neighbour: 2.5 TRs -> 2, MATLAB 3);
            # doubles, as MATLAB's (np.full of a Python int would make int64 durations)
            n_samples = float(max(1, int(mround(_scalar(stim_duration) / tr * design_ss))))
            durations = [np.full(np.size(s), n_samples) for s in stimvol]
        else:
            durations = [np.ones(np.size(s)) for s in stimvol]

        runlen = (int(_vec(d.dim)[-1]) if is_empty(concat) else
                  int(np.diff(np.atleast_2d(np.asarray(concat.runTransition, dtype=float))[i])[0]) + 1)
        for k in range(len(stimvol)):
            if np.size(stimvol[k]) == 0:
                continue
            stimvol[k] = stimvol[k] - junk[i]
            keep = stimvol[k] > 0
            durations[k], stimvol[k] = durations[k][keep], stimvol[k][keep]
            over = stimvol[k] > runlen
            if np.any(over):
                mlr.disp(f"(getStimvol) Removing {int(over.sum())} event(s) from scan {i + 1} since "
                         f"they happen after the last volume ({runlen}) of the scan")
                if d.trialNum[i] is not None and k < len(d.trialNum[i]):
                    # MATLAB indexes trialNum with a mask that the '>0' step above already made
                    # shorter, which silently keeps a prefix; do the same instead of raising
                    tn = np.asarray(d.trialNum[i][k])
                    d.trialNum[i][k] = tn[~over[:tn.size]] if tn.size else tn
                durations[k], stimvol[k] = durations[k][~over], stimvol[k][~over]

        if i == 0:
            d.stimNames, d.stimvol, d.stimDurations = stim_names, stimvol, durations
        else:
            if is_empty(concat):
                raise ValueError("(getStimvol) No concatInfo found for multiple stimfiles")
            old_names, old_vol, old_dur = d.stimNames, d.stimvol, d.stimDurations
            new_names = list(old_names)
            for n in stim_names:                        # MATLAB's union() also de-duplicates
                if n not in new_names:
                    new_names.append(n)
            d.stimNames = new_names
            d.stimvol = [np.zeros(0)] * len(new_names)
            d.stimDurations = [np.zeros(0)] * len(new_names)
            for k, n in enumerate(old_names):
                d.stimvol[new_names.index(n)] = old_vol[k]
                d.stimDurations[new_names.index(n)] = old_dur[k]
            offset = np.atleast_2d(np.asarray(concat.runTransition, dtype=float))[i, 0] - 1
            for k, n in enumerate(stim_names):
                idx = new_names.index(n)
                d.stimvol[idx] = np.append(d.stimvol[idx], stimvol[k] + offset)
                d.stimDurations[idx] = np.append(d.stimDurations[idx], durations[k])

    d.estimationSupersampling = float(estimation_ss)
    d.designSupersampling = float(design_ss)
    if "designSupersampling" in var and not is_empty(var.designSupersampling) \
            and design_ss != _scalar(var.designSupersampling):
        mlr.warn(f"(getStimvol) Design super-sampling changed to {int(design_ss)}")
    d.stimNames = to_cell(list(d.stimNames))
    return d.stimvol if return_only_stimvol else d
