"""getStimvol's GLM_v2 timing fields (analysis/stimvol.py get_stimvol: supersamplingMode,
stimDurationMode, stimDuration and the supersampling factors -- getStimvol.m:133-342), on
synthetic 'stimvol' stimfiles (no session needed) and the 7T session's mgl stimfiles: the
'Automatic' and 'Set value' supersampling modes, 'Block' durations, MATLAB's messages and its
getStimvol.m:181 duration quirk, and the durations' class (double, as MATLAB's)."""

import os

import numpy as np
import pytest

from mrpytools.analysis.stimvol import get_stimvol
from mrpytools.io.matfile import MatStruct

TR = 1.5


def _d(stimvols, names=None, n_frames=40, runs=None, junk=None):
    """A d with one 'stimvol' stimfile per run (stimvols: a list per run of lists per type)."""
    files = [MatStruct(filetype="stimvol", stimvol=[np.asarray(v, dtype=float) for v in run],
                       stimNames=list(names or [f"s{k + 1}" for k in range(len(run))]))
             for run in stimvols]
    d = MatStruct(stimfile=files, tr=TR, dim=np.array([[2, 2, 1, n_frames]], dtype=float))
    if runs is not None:
        d.concatInfo = MatStruct(runTransition=np.asarray(runs, dtype=float))
    if junk is not None:
        d.junkFrames = np.asarray(junk, dtype=float)
    return d


def _var(**kw):
    return MatStruct(varname="x", **kw)


def test_automatic_set_value_durations(headless_ui):
    """'Automatic' with a duration that is a multiple of the frame period (what the dialogs
    give): round(stimDuration/tr) frames, supersampling 1, MATLAB's message for stimfiles
    without sub-frame times; durations are doubles."""
    d = get_stimvol(_d([[[3, 10], [20]]]), _var(supersamplingMode="Automatic",
                                                 stimDurationMode="Set value",
                                                 stimDuration=4.5))
    assert d.designSupersampling == 1.0 and d.estimationSupersampling == 1.0
    assert [x.tolist() for x in d.stimDurations] == [[3.0, 3.0], [3.0]]
    assert all(x.dtype == np.float64 for x in d.stimDurations)
    assert "(getStimvol) off TR stim onset is not supported for mgl or afni files. Forcing " \
           "stim on (sub)sample onset" in headless_ui.messages
    # a text duration is evaluated (MATLAB: eval)
    d = get_stimvol(_d([[[3]]]), _var(supersamplingMode="Automatic",
                                       stimDurationMode="Set value", stimDuration="3"))
    assert d.stimDurations[0].tolist() == [2.0]


def test_automatic_quirk_of_getstimvol_181(headless_ui):
    """A duration that is not a multiple of the frame period: MATLAB replaces it by
    tr*rem(duration, tr) (getStimvol.m:181) and says so -- 2.4 s at 1.5 s becomes 1.35 s, one
    frame. Kept (the dialogs round the duration to a multiple first; MATLAB's rem calls a
    quotient within rounding of an integer exact, so 3 frames of 0.7 s stay 2.1 s)."""
    d = get_stimvol(_d([[[3, 10]]]), _var(supersamplingMode="Automatic",
                                           stimDurationMode="Set value", stimDuration=2.4))
    assert d.stimDurations[0].tolist() == [1.0, 1.0]
    assert any(m == "(getStimvol) Stim duration that are not multiple of the frame period are "
               "not supported for mgl or afni files, rounding stimDuration to 1.350000 sec"
               for m in headless_ui.messages)
    headless_ui.calls.clear()
    dd = _d([[[3]]])
    dd.tr = 0.7
    d = get_stimvol(dd, _var(supersamplingMode="Automatic", stimDurationMode="Set value",
                             stimDuration=0.7 * 3))
    assert d.stimDurations[0].tolist() == [3.0]
    assert not any("rounding stimDuration" in m for m in headless_ui.messages)


def test_automatic_from_file_and_without_duration_mode(headless_ui):
    d = get_stimvol(_d([[[3, 10]]]), _var(supersamplingMode="Automatic",
                                           stimDurationMode="From file", stimDuration=None))
    assert d.stimDurations[0].tolist() == [1.0, 1.0]
    assert "(getStimvol) Stim duration from files not supported for mgl or afni files, using " \
           "stimDuration = 1 (sub)frame" in headless_ui.messages
    # no stimDurationMode field: one frame (stimDuration = tr)
    d = get_stimvol(_d([[[3, 10]]]), _var(supersamplingMode="Automatic", stimDuration=6.0))
    assert d.stimDurations[0].tolist() == [1.0, 1.0]


def test_automatic_changes_a_given_design_supersampling(headless_ui):
    d = get_stimvol(_d([[[3]]]), _var(supersamplingMode="Automatic", designSupersampling=2.0,
                                       estimationSupersampling=2.0))
    assert d.designSupersampling == 1.0
    assert headless_ui.warnings == ["(getStimvol) Design super-sampling changed to 1"]


def test_set_value_supersampling(headless_ui):
    """'Set value': the factors as given; a design supersampling other than 1 is refused for
    these stimfiles (getStimvol.m:213-218); without designSupersampling, 1 and a message."""
    d = get_stimvol(_d([[[3, 10]]]), _var(supersamplingMode="Set value",
                                           estimationSupersampling=2.0,
                                           designSupersampling=1.0, stimDuration=3.75))
    assert d.estimationSupersampling == 2.0 and d.designSupersampling == 1.0
    # round(3.75/1.5) = round(2.5) = 3 with MATLAB's round (Python's would give 2)
    assert d.stimDurations[0].tolist() == [3.0, 3.0] and d.stimDurations[0].dtype == np.float64
    with pytest.raises(ValueError, match="TR supersampling"):
        get_stimvol(_d([[[3]]]), _var(supersamplingMode="Set value",
                                       estimationSupersampling=2.0, designSupersampling=2.0))
    d = get_stimvol(_d([[[3]]]), _var(supersamplingMode="Set value",
                                       estimationSupersampling=1.0))
    assert d.designSupersampling == 1.0
    assert any("no designSupersampling field" in m for m in headless_ui.messages)


def test_event_related_durations_are_doubles(headless_ui):
    """Finding 10: stimDuration given (no mode): max(1, round(stimDuration/tr)) frames as doubles
    (np.full of a Python int gave int64); no stimDuration: ones."""
    d = get_stimvol(_d([[[3, 10], [7]]]), _var(stimDuration=1.5))
    assert all(x.dtype == np.float64 and x.tolist() == [1.0] * x.size for x in d.stimDurations)
    d = get_stimvol(_d([[[3, 10]]]), _var(stimDuration=0.2))
    assert d.stimDurations[0].tolist() == [1.0, 1.0]          # at least one frame
    d = get_stimvol(_d([[[3, 10]]]), "x")
    assert d.stimDurations[0].dtype == np.float64


def _block_literal(stimvols, run_length):
    """getStimvol.m:305-322 for one run: every event lasts until the next event of any type,
    the last until the end of the run."""
    starts = sorted({int(v) for vols in stimvols for v in vols})
    nxt = {s: (starts[k + 1] if k + 1 < len(starts) else run_length + 1)
           for k, s in enumerate(starts)}
    return [[float(nxt[int(v)] - int(v)) for v in sorted(vols)] for vols in stimvols]


def test_block_durations_in_a_concatenation(headless_ui):
    """'Block': each event lasts until the next event of any type in its run (the last until the
    run's end), computed per stimfile before the junk frames are removed and the runs shifted
    into the concatenation's time base."""
    run1 = [[3, 12], [7, 25]]
    run2 = [[2], [9, 30]]
    d = get_stimvol(_d([run1, run2], n_frames=70, runs=[[1, 35], [36, 70]]),
                    _var(stimDurationMode="Block", supersamplingMode="Automatic"))
    want1, want2 = _block_literal(run1, 35), _block_literal(run2, 35)
    assert d.stimvol[0].tolist() == [3.0, 12.0, 37.0]
    assert d.stimvol[1].tolist() == [7.0, 25.0, 44.0, 65.0]
    assert d.stimDurations[0].tolist() == want1[0] + want2[0] == [4.0, 13.0, 7.0]
    assert d.stimDurations[1].tolist() == want1[1] + want2[1] == [5.0, 11.0, 21.0, 6.0]
    # a single run: the run is the scan (d.dim(4) frames); junk frames removed afterwards
    d = get_stimvol(_d([run1], n_frames=35, junk=[2]), _var(stimDurationMode="Block"))
    assert d.stimvol[0].tolist() == [1.0, 10.0]
    assert d.stimDurations[0].tolist() == want1[0]


def test_a_concatenation_needs_one_stimfile_per_run(monkeypatch):
    """Fixed on purpose: a run without a stimfile (viewGet 'stimfile' leaves it out of the list)
    is refused -- MATLAB's getStimvol takes the list in order, so the stimfile of run 3 lands
    in run 2 and run 3 gets run 4's, silently; ``matlab=True`` / MATLAB_STIMFILES_IN_ORDER
    reproduce that. Too many stimfiles are refused too (MATLAB: an index error)."""
    from mrpytools.analysis import stimvol as SV
    runs = [[1, 30], [31, 60], [61, 90]]
    run1, run3 = [[3, 12]], [[5, 20]]               # run 2's stimfile missing
    d = _d([run1, run3], n_frames=90, runs=runs)
    for k, sf in enumerate(d.stimfile):
        sf.filename = f"/s/Etc/261211_stim0{2 * k + 1}.mat"
    with pytest.raises(ValueError) as e:
        get_stimvol(d, "x")
    text = str(e.value)
    assert text.startswith("(getStimvol) This scan is a concatenation of 3 runs, but 2 "
                           "stimfiles (261211_stim01.mat, 261211_stim03.mat) were found")
    assert "mrpytools set-stimfile" in text and "Set Stimfiles..." in text
    # MATLAB: the second stimfile put into the second run (its events at 30 + 5, 30 + 20)
    d = get_stimvol(_d([run1, run3], n_frames=90, runs=runs), "x", matlab=True)
    assert d.stimvol[0].tolist() == [3.0, 12.0, 35.0, 50.0]
    monkeypatch.setattr(SV, "MATLAB_STIMFILES_IN_ORDER", True)
    d = get_stimvol(_d([run1, run3], n_frames=90, runs=runs), "x")
    assert d.stimvol[0].tolist() == [3.0, 12.0, 35.0, 50.0]
    with pytest.raises(ValueError, match="concatenation of 3 runs"):
        get_stimvol(_d([run1, run3], n_frames=90, runs=runs), "x", matlab=False)
    monkeypatch.setattr(SV, "MATLAB_STIMFILES_IN_ORDER", False)
    # one stimfile for one run of a concatenation of two: refused ('1 stimfile (...) was')
    with pytest.raises(ValueError, match=r"of 2 runs, but 1 stimfile \(\?\) was found"):
        get_stimvol(_d([run1], n_frames=60, runs=runs[:2]), "x")
    # more stimfiles than runs: refused; MATLAB indexes past the last run
    with pytest.raises(ValueError, match="of 2 runs, but 3 stimfiles"):
        get_stimvol(_d([run1, run1, run3], n_frames=60, runs=runs[:2]), "x")
    with pytest.raises(IndexError):
        get_stimvol(_d([run1, run1, run3], n_frames=60, runs=runs[:2]), "x", matlab=True)
    # one stimfile per run: as before
    d = get_stimvol(_d([run1, run1, run3], n_frames=90, runs=runs), "x")
    assert d.stimvol[0].tolist() == [3.0, 12.0, 33.0, 42.0, 65.0, 80.0]


def test_events_after_the_last_volume_go_with_matlabs_messages(headless_ui):
    """getStimvol.m:360-370: events after the run's last frame are removed, with MATLAB's
    message for a single scan and its message naming the run of a concatenation."""
    from mrpytools.mlab import cell_row
    d = get_stimvol(_d([[[3, 45]]], n_frames=40), "x")
    assert d.stimvol[0].tolist() == [3.0]
    assert "(getStimvol) Removing 1 event(s) from scan since they happen after the last " \
           "volume of the scan " in headless_ui.messages
    dd = _d([[[3]], [[5, 33]]], n_frames=60, runs=[[1, 30], [31, 60]])
    dd.concatInfo.filename = cell_row(["tseries-1", "tseries-2"])
    d = get_stimvol(dd, "x")
    assert d.stimvol[0].tolist() == [3.0, 35.0]
    assert "(getStimvol) Removing 1 event(s) from concatenated scan 2:tseries-2 since they " \
           "happen after the last volume (30) of the scan " in headless_ui.messages


# ---------------------------------------------------------------- the 7T session (read-only)
@pytest.fixture(scope="module")
def er_loadscan(er_session_dir):
    from mrpytools.analysis.eventrelated import load_scan
    from mrpytools.core.mlr import close_session, mlr, open_session
    from mrpytools.core.view import new_view, view_get
    open_session(er_session_dir)
    try:
        mlr.disp = lambda m: None
        v = new_view()
        d = load_scan(v, 1, view_get(v, "groupNum", "Concatenation"), 0)
    finally:
        close_session()
    return d


@pytest.mark.session
def test_block_and_set_value_on_the_7t_stimfiles(er_loadscan, headless_ui):
    """The 7T session's mgl stimfiles (10 runs): 'Block' durations against getStimvol.m's rule
    written out run by run, 'Set value' and 'Event-related' durations, every one a double."""
    base = MatStruct(varname="location_x_orientation", taskNum=1.0, segmentNum=1.0)
    ev = get_stimvol(er_loadscan.copy(deep=False), base)
    blk = get_stimvol(er_loadscan.copy(deep=False),
                      MatStruct(base, stimDurationMode="Block", supersamplingMode="Automatic"))
    rt = np.asarray(er_loadscan.concatInfo.runTransition, dtype=int)
    for k in range(len(ev.stimvol)):
        assert np.array_equal(blk.stimvol[k], ev.stimvol[k])
    for r, (a, b) in enumerate(rt):
        local = [np.asarray(v)[(np.asarray(v) >= a) & (np.asarray(v) <= b)] - (a - 1)
                 for v in ev.stimvol]
        want = _block_literal(local, b - a + 1)
        for k in range(len(local)):
            sel = (np.asarray(blk.stimvol[k]) >= a) & (np.asarray(blk.stimvol[k]) <= b)
            assert np.asarray(blk.stimDurations[k])[sel].tolist() == want[k], (r, k)
    sv = get_stimvol(er_loadscan.copy(deep=False),
                     MatStruct(base, stimDurationMode="Set value", stimDuration=3.0,
                               supersamplingMode="Automatic"))
    assert all(np.all(np.asarray(x) == 2.0) for x in sv.stimDurations)
    for dd in (ev, blk, sv):
        assert all(np.asarray(x).dtype == np.float64 for x in dd.stimDurations)


# ------------------------------------------------- event-time and AFNI stimfiles (2026-12-06)
def _eventtimes(times, durations=None, names=None, filename="/s/Etc/ev.mat"):
    """An event-times stimfile as viewGet 'stimfile' loads it (viewGetLoadStimFile: filetype
    'eventtimes', mylog.stimNames moved to stimNames)."""
    mylog = MatStruct(stimtimes_s=[np.asarray(t, dtype=float) for t in times])
    if durations is not None:
        mylog.stimdurations_s = [np.asarray(t, dtype=float) for t in durations]
    sf = MatStruct(mylog=mylog, filetype="eventtimes", filename=filename)
    if names is not None:
        sf.stimNames = list(names)
    return sf


def _afni(stimts, names=None, filename="/s/Etc/afni.mat"):
    sf = MatStruct(stimts=np.asarray(stimts, dtype=float), filetype="afni", filename=filename)
    if names is not None:
        sf.stimNames = list(names)
    return sf


def _dd(files, n_frames=40, runs=None, junk=None, tr=TR):
    d = MatStruct(stimfile=list(files), tr=tr, dim=np.array([[2, 2, 1, n_frames]], dtype=float))
    if runs is not None:
        d.concatInfo = MatStruct(runTransition=np.asarray(runs, dtype=float))
    if junk is not None:
        d.junkFrames = np.asarray(junk, dtype=float)
    return d


def _literal_event_times(times, tr, duration, file_durations):
    """getStimvol.m:505-521 getStimvolFromEventTimes written out: MATLAB's round is half away
    from zero."""
    def mround(x):
        x = np.asarray(x, dtype=float)
        return np.sign(x) * np.floor(np.abs(x) + 0.5)
    onsets, durs = [], []
    for i, t in enumerate(times):
        on = mround(np.asarray(t, dtype=float) / tr) + 1
        if duration is not None:
            durs.append(np.maximum(np.ones(on.shape), mround(duration / tr)))
        elif file_durations is not None:
            durs.append(np.maximum(1, mround(np.asarray(file_durations[i], float) / tr)))
        else:
            durs.append(np.ones(on.shape))
        onsets.append(on)
    return onsets, durs


def test_event_times_onsets_and_durations_as_matlab(headless_ui):
    """getStimvolFromEventTimes: each event at round(t/tr)+1 (the frame whose start is nearest,
    a half frame rounded up as MATLAB's round), counted from the first volume, junk frames then
    taken out; durations from the file (at least one frame), from stimDuration when given, else
    one frame; the conditions' names from the file (viewGet moves mylog.stimNames)."""
    from mrpytools.analysis.stimvol import get_stimvol_from_event_times
    times = [[0.0, 0.74, 0.75, 2.25, 10.4], [3.0, 6.75]]
    durs = [[1.5, 0.2, 2.3, 3.75, 6.0], [0.0, 4.4]]
    sf = _eventtimes(times, durs, names=["left", "right"])
    got = get_stimvol_from_event_times(sf, TR)
    want = _literal_event_times(times, TR, None, durs)
    for g, w in zip(got[0] + got[1], want[0] + want[1]):
        assert g.tolist() == w.tolist()
    assert got[0][0].tolist() == [1.0, 1.0, 2.0, 3.0, 8.0]       # 0.75/1.5 = 0.5 -> 1 -> frame 2
    assert got[1][0].tolist() == [1.0, 1.0, 2.0, 3.0, 4.0]       # 0.2 s: 1; 3.75 s: 2.5 -> 3
    # a duration given wins over the file's; none at all: one frame
    assert [x.tolist() for x in get_stimvol_from_event_times(sf, TR, 3.0)[1]] == \
        [[2.0] * 5, [2.0, 2.0]]
    assert [x.tolist() for x in get_stimvol_from_event_times(_eventtimes(times), TR)[1]] == \
        [[1.0] * 5, [1.0, 1.0]]
    # through getStimvol: 2 junk frames out (events before them dropped), the file's names
    d = get_stimvol(_dd([sf], junk=[2]), "x")
    assert [x.tolist() for x in d.stimvol] == [[1.0, 6.0], [1.0, 4.0]]      # 6.75 s: 4.5 -> 5
    assert [x.tolist() for x in d.stimDurations] == [[3.0, 4.0], [1.0, 3.0]]
    assert [str(x) for x in np.ravel(d.stimNames)] == ["left", "right"]
    assert d.designSupersampling == 1.0 and d.estimationSupersampling == 1.0
    # names missing: numbers, as for every type
    d = get_stimvol(_dd([_eventtimes(times)]), "x")
    assert [str(x) for x in np.ravel(d.stimNames)] == ["1", "2"]


def test_event_times_need_a_cell_per_condition(headless_ui):
    """mylog.stimtimes_s must be a cell array: MATLAB's viewGet indexes it with braces and stops
    on anything else -- refused here with what the file needs; an empty one is no condition;
    durations that do not pair with the times are refused (MATLAB fails later or misreads)."""
    sf = MatStruct(mylog=MatStruct(stimtimes_s=np.array([[1.5, 3.0]])), filetype="eventtimes",
                   filename="/s/Etc/bad.mat")
    with pytest.raises(ValueError, match=r"bad\.mat: mylog\.stimtimes_s is not a cell array"):
        get_stimvol(_dd([sf]), "x")
    sf = MatStruct(mylog=MatStruct(stimtimes_s=np.zeros((0, 0))), filetype="eventtimes",
                   filename="/s/Etc/none.mat")
    d = get_stimvol(_dd([sf]), "x")
    assert list(d.stimvol) == [] and np.size(d.stimNames) == 0
    with pytest.raises(ValueError, match="condition 1 has 2 event times but 1 durations"):
        get_stimvol(_dd([_eventtimes([[1.5, 3.0]], [[1.5]])]), "x")
    with pytest.raises(ValueError, match="stimdurations_s has 1 conditions, mylog.stimtimes_s 2"):
        get_stimvol(_dd([_eventtimes([[1.5], [3.0]], [[1.5]])]), "x")


def _literal_automatic(times, durations, tr):
    """getStimvol.m:193-207: the remainders over tr in steps of 0.05 s, their gcd."""
    import math
    rem = [math.fmod(t, tr) for t in times] + [math.fmod(t, tr) for t in durations] + [tr]
    rem = sorted({int(np.sign(r) * np.floor(abs(r) / 0.05 + 0.5)) for r in rem} - {0})
    g = 0
    for r in rem:
        g = math.gcd(g, r)
    return float(np.floor(tr / (g * 0.05) + 0.5))


def test_event_times_automatic_supersampling(headless_ui):
    """'Automatic' (GLM_v2) with event-times stimfiles: the design supersampling is the largest
    factor at which every onset and every duration (from the file: 'From file') falls on a
    sample -- tr over the gcd of the remainders in steps of 0.05 s --; onsets, durations, junk
    frames, run lengths and the runs' offsets in samples (getStimvol.m:252, :337, :350, :358,
    :409)."""
    run1 = _eventtimes([[6.0, 16.5, 32.25], [9.0, 21.0]], [[1.5, 3.0, 1.0], [4.5, 2.0]],
                       filename="/s/Etc/ev1.mat")
    run2 = _eventtimes([[7.5, 18.0, 33.75], [9.0]], [[1.5, 3.0, 1.0], [4.5]],
                       filename="/s/Etc/ev2.mat")
    var = MatStruct(varname="x", supersamplingMode="Automatic", stimDurationMode="From file")
    want_ss = _literal_automatic([6.0, 16.5, 32.25, 9.0, 21.0, 7.5, 18.0, 33.75, 9.0],
                                 [1.5, 3.0, 1.0, 4.5, 2.0, 1.5, 3.0, 1.0, 4.5], TR)
    d = get_stimvol(_dd([run1, run2], n_frames=76, runs=[[1, 38], [39, 76]], junk=[2, 2]), var)
    assert d.designSupersampling == d.estimationSupersampling == want_ss == 6.0
    step = TR / 6
    # run 1: round(t/step)+1 - 2*6; run 2 the same + (39-1)*6
    assert d.stimvol[0].tolist() == [13.0, 55.0, 118.0, 19.0 + 228, 61.0 + 228, 124.0 + 228]
    assert d.stimvol[1].tolist() == [25.0, 73.0, 25.0 + 228]
    assert d.stimDurations[0].tolist() == [6.0, 12.0, 4.0] * 2
    assert d.stimDurations[1].tolist() == [18.0, 8.0, 18.0]
    assert np.isclose(step, 0.25)
    # events past a run's end: runlen diff*6+1 = 223 samples, MATLAB's message names it
    late = _eventtimes([[6.0, 60.0]], filename="/s/Etc/late.mat")
    d = get_stimvol(_dd([late, late], n_frames=76, runs=[[1, 38], [39, 76]], junk=[2, 2]),
                    MatStruct(varname="x", supersamplingMode="Automatic",
                              stimDurationMode="Set value", stimDuration=0.75))
    assert d.designSupersampling == 2.0
    assert d.stimvol[0].tolist() == [5.0, 5.0 + 76]          # 60 s: sample 77 - 4 > 75
    assert "(getStimvol) Removing 1 event(s) from concatenated scan 2: since they happen after " \
           "the last volume (75) of the scan " in headless_ui.messages
    assert d.stimDurations[0].tolist() == [1.0, 1.0]           # 0.75 s at 0.75 s per sample


def test_event_times_from_file_without_durations_and_set_value(headless_ui):
    """'From file' when the file has no durations: MATLAB's message, one (sub)frame; 'Set value'
    may supersample event times (not mgl, AFNI or stimvol files: refused, mrErrorDlg's text)."""
    sf = _eventtimes([[3.0, 7.5]])
    d = get_stimvol(_dd([sf]), MatStruct(varname="x", supersamplingMode="Automatic",
                                         stimDurationMode="From file"))
    assert "(getStimvol) Field stimdurations_s missing, using stimDuration = 1 (sub)frame" in \
        headless_ui.messages
    assert d.designSupersampling == 1.0 and d.stimDurations[0].tolist() == [1.0, 1.0]
    d = get_stimvol(_dd([sf]), MatStruct(varname="x", supersamplingMode="Set value",
                                         designSupersampling=3.0, estimationSupersampling=1.0,
                                         stimDuration=1.5))
    assert d.designSupersampling == 3.0 and d.estimationSupersampling == 1.0
    assert d.stimvol[0].tolist() == [7.0, 16.0] and d.stimDurations[0].tolist() == [3.0, 3.0]
    with pytest.raises(ValueError, match="not supported for mgl or afni files"):
        get_stimvol(_dd([sf, _afni(np.zeros((40, 1)))], n_frames=80, runs=[[1, 40], [41, 80]]),
                    MatStruct(varname="x", supersamplingMode="Set value",
                              designSupersampling=3.0, estimationSupersampling=1.0))


def test_afni_stimfiles(headless_ui):
    """getStimvolFromStimTS: each column of stimts (volumes x conditions) gives the volumes where
    it is not 0 (NaN counts, as MATLAB's find), junk frames then taken out; names from the file
    or numbers; no volTrigRatio for event times only (AFNI files get it)."""
    ts = np.zeros((40, 3))
    ts[[4, 9, 30], 0] = 1
    ts[[12], 1] = 2.0
    ts[[20], 2] = np.nan
    d = get_stimvol(_dd([_afni(ts, names=["a", "b", "c"])], junk=[2]), "x")
    assert [x.tolist() for x in d.stimvol] == [[3.0, 8.0, 29.0], [11.0], [19.0]]
    assert [str(x) for x in np.ravel(d.stimNames)] == ["a", "b", "c"]
    from mrpytools.analysis.stimvol import get_stimvol_from_stim_ts
    assert [x.tolist() for x in get_stimvol_from_stim_ts(MatStruct(stimts=np.array([0, 1, 0, 1])))] \
        == [[2.0, 4.0]]                                       # (Python's 1-D: one condition)
    dd = _dd([_afni(ts)], junk=[0])
    dd.volTrigRatio = [2.0]
    # volumes 5, 10, 31 times 2 minus 1: 9, 19 and 61, which is past the run's 40 frames
    assert get_stimvol(dd, "x").stimvol[0].tolist() == [9.0, 19.0]
    de = _dd([_eventtimes([[6.0]])])
    de.volTrigRatio = [2.0]
    assert get_stimvol(de, "x").stimvol[0].tolist() == [5.0]


def test_vol_trig_ratio_messages(headless_ui):
    """getStimvol.m:291-310's two messages: a component scan's volTrigRatio that is a cell, and a
    list too short for the stimfiles."""
    files = [MatStruct(filetype="stimvol", stimvol=[np.array([3.0])], filename=f"/s/Etc/s{k}.mat")
             for k in (1, 2)]
    d = _dd(files, n_frames=60, runs=[[1, 30], [31, 60]])
    d.volTrigRatio = [np.array([[1.0, 2.0]], dtype=object)]
    get_stimvol(d, "x")
    assert "(getStimvol) !!! volTrigRatio is not a scalar for component scan: 1. Ignoring" in \
        headless_ui.messages
    assert "(getStimvol) !!! volTrigRatio missing entry for component scan: 2. Ignoring" in \
        headless_ui.messages


def test_stimvol_files_as_matlab_validates_them(headless_ui):
    """getStimvol.m:261-274: a stimvol n x 1 is turned (MATLAB's message), a matrix refused
    (mrErrorDlg's text); an empty stimvol is no condition (a run without events)."""
    sf = MatStruct(filetype="stimvol", stimvol=[np.array([[3.0], [9.0]]), np.array([[5.0, 7.0]])])
    d = get_stimvol(_dd([sf]), "x")
    assert [x.tolist() for x in d.stimvol] == [[3.0, 9.0], [5.0, 7.0]]
    assert "(getStimvol) Stimvol{1} converted from 2x1 to 1x2 array" in headless_ui.messages
    sf.stimvol = [np.ones((2, 2))]
    with pytest.raises(ValueError, match=r"Stimvol\{1\} is 2x2 must be 1xn"):
        get_stimvol(_dd([sf]), "x")
    for empty in ([], np.zeros((0, 0)), np.empty((1, 0), dtype=object)):
        d = get_stimvol(_dd([MatStruct(filetype="stimvol", stimvol=empty)]), "x")
        assert list(d.stimvol) == [] and np.size(d.stimNames) == 0
    # numbers that are not in a cell array: MATLAB's brace indexing stops at them
    # (getStimvol.m:265); refused, saying what the file needs (as a non-cell stimtimes_s)
    for numbers in (np.array([[3.0, 9.0]]), 5.0):
        with pytest.raises(ValueError, match=r"^\(getStimvol\) sv\.mat: stimvol is not a cell "
                                             r"array\. A stimvol file's stimvol needs one cell per "
                                             r"condition"):
            get_stimvol(_dd([MatStruct(filetype="stimvol", stimvol=numbers,
                                       filename="/s/Etc/sv.mat")]), "x")


def test_unknown_stimfile_type_is_refused(headless_ui):
    """MATLAB prints '(getStimvol) Unknown stimfile type: unknown' and returns no events, which
    the analysis then fits: refused here, with MATLAB's text first; matlab=True does MATLAB's --
    its line, no events (d.stimvol empty: MATLAB's d.stimvol = {}), also as a concatenation's
    later run (the earlier runs' events dropped, their names kept, as MATLAB leaves them)."""
    with pytest.raises(ValueError, match=r"^\(getStimvol\) Unknown stimfile type: unknown "
                                         r"\(odd\.mat holds none of") as e:
        get_stimvol(_dd([MatStruct(filetype="unknown", filename="/s/Etc/odd.mat")]), "x")
    assert "get_stimvol(..., matlab=True) does the same" in str(e.value)
    odd = MatStruct(filetype="unknown", filename="/s/Etc/odd.mat")
    d = get_stimvol(_dd([odd]), "x", matlab=True)
    assert list(d.stimvol) == [] and np.size(d.stimNames) == 0 and list(d.stimDurations) == []
    assert headless_ui.messages[-1] == "(getStimvol) Unknown stimfile type: unknown"
    assert d.designSupersampling == 1.0
    sv = MatStruct(filetype="stimvol", stimvol=[np.array([3.0])], stimNames=["a"])
    d = get_stimvol(_dd([sv, odd], n_frames=80, runs=[[1, 40], [41, 80]]), "x", matlab=True)
    assert list(d.stimvol) == [] and [str(x) for x in np.ravel(d.stimNames)] == ["a"]
    out = get_stimvol(_dd([odd]), "x", return_only_stimvol=True, matlab=True)
    assert out == []


def test_durations_that_do_not_pair_with_the_events(headless_ui):
    """A condition of an event-times file with another number of durations than of event
    times: refused by default; matlab=True keeps both vectors as MATLAB's
    getStimvolFromEventTimes does, and its later steps index the durations with the events'
    masks (getStimvol.m:352, :368) -- more durations than events: the first ones (silently);
    fewer, with an event kept past their end: MATLAB's index error."""
    from mrpytools.analysis.stimvol import _logical_index
    more = _eventtimes([[4.5, 9.0]], [[1.5, 3.0, 6.0]], filename="/s/Etc/more.mat")
    with pytest.raises(ValueError, match="condition 1 has 2 event times but 3 durations"):
        get_stimvol(_dd([more], junk=[2]), "x")
    d = get_stimvol(_dd([more], junk=[2]), "x", matlab=True)
    assert [x.tolist() for x in d.stimvol] == [[2.0, 5.0]]
    assert [x.tolist() for x in d.stimDurations] == [[1.0, 2.0]]
    fewer = _eventtimes([[4.5, 9.0, 13.5]], [[1.5, 3.0]], filename="/s/Etc/fewer.mat")
    with pytest.raises(ValueError, match="condition 1 has 3 event times but 2 durations"):
        get_stimvol(_dd([fewer], junk=[2]), "x")
    with pytest.raises(IndexError, match="The logical indices contain a true value outside of "
                                         "the array bounds"):
        get_stimvol(_dd([fewer], junk=[2]), "x", matlab=True)
    # MATLAB's x(mask): a shorter mask leaves the rest out, a longer one may hold false only
    assert _logical_index([1, 2, 3, 4], [True, False, True]).tolist() == [1, 3]
    assert _logical_index([1, 2], [False, True, False]).tolist() == [2]
    with pytest.raises(IndexError):
        _logical_index([1, 2], [False, True, True])


def test_block_durations_of_events_not_in_time_order(headless_ui):
    """'Block' with a condition whose events are not in time order: MATLAB's
    allDurations(logical(stimMatrix(:,iStim)))' gives the durations in sample order, so the
    events get each other's (matlab=True); by default each event its own."""
    sf = _eventtimes([[9.0, 3.0, 15.0], [10.5]])
    var = MatStruct(varname="x", stimDurationMode="Block")
    d = get_stimvol(_dd([sf], n_frames=20), var)
    assert [x.tolist() for x in d.stimvol] == [[7.0, 3.0, 11.0], [8.0]]
    assert [x.tolist() for x in d.stimDurations] == [[1.0, 4.0, 10.0], [3.0]]
    d = get_stimvol(_dd([sf], n_frames=20), var, matlab=True)
    assert [x.tolist() for x in d.stimvol] == [[7.0, 3.0, 11.0], [8.0]]
    assert [x.tolist() for x in d.stimDurations] == [[4.0, 1.0, 10.0], [3.0]]


def test_conditions_of_one_name_in_a_concatenation(headless_ui):
    """getStimvol.m:390-411 merges a concatenation's conditions by name with union, which lists
    each name once: two conditions of the first stimfile with one name become one -- MATLAB
    puts back only the last one's events (d.stimvol(whichStims) = oldStimvol; matlab=True), the
    port both (as it appends a later run's two conditions of one name, MATLAB too)."""
    run1 = MatStruct(filetype="stimvol", stimvol=[np.array([3.0]), np.array([5.0]),
                                                  np.array([7.0])], stimNames=["a", "b", "a"])
    run2 = MatStruct(filetype="stimvol", stimvol=[np.array([2.0]), np.array([4.0])],
                     stimNames=["c", "c"])
    dd = _dd([run1, run2], n_frames=80, runs=[[1, 40], [41, 80]])
    d = get_stimvol(dd.copy(deep=False), "x")
    assert [str(x) for x in np.ravel(d.stimNames)] == ["a", "b", "c"]
    assert [x.tolist() for x in d.stimvol] == [[3.0, 7.0], [5.0], [42.0, 44.0]]
    d = get_stimvol(dd.copy(deep=False), "x", matlab=True)
    assert [str(x) for x in np.ravel(d.stimNames)] == ["a", "b", "c"]
    assert [x.tolist() for x in d.stimvol] == [[7.0], [5.0], [42.0, 44.0]]
    # one stimfile (no merge): the two conditions stay two, as in MATLAB
    d = get_stimvol(_dd([run1]), "x")
    assert [str(x) for x in np.ravel(d.stimNames)] == ["a", "b", "a"]


def test_set_value_without_design_supersampling_warns_as_matlab(headless_ui):
    """getStimvol.m:210-213: MATLAB's warning() text (the port printed it with a '(getStimvol)'
    prefix); an empty designSupersampling counts as none (MATLAB goes on with [] and loses the
    events or stops)."""
    for var in (_var(supersamplingMode="Set value", estimationSupersampling=1.0),
                _var(supersamplingMode="Set value", estimationSupersampling=1.0,
                     designSupersampling=np.zeros((0, 0)))):
        headless_ui.calls.clear()
        d = get_stimvol(_dd([_eventtimes([[3.0]])]), var)
        assert d.designSupersampling == 1.0 and d.stimvol[0].tolist() == [3.0]
        assert headless_ui.messages == ["Warning: supersampleMode is Set value but no "
                                        "designSupersampling field. Recomputing old GLM result?"]
        assert not headless_ui.warnings


def test_block_durations_with_event_times_before_the_first_volume(headless_ui):
    """'Block' with event times before the first volume (sample <= 0, which MATLAB's
    stimMatrix(stimvol{iStim},iStim) cannot index): left out of the blocks, then removed with
    the junk frames; the others' blocks as getStimvol.m:312-331."""
    sf = _eventtimes([[-3.0, 6.0, 15.0], [10.5]])
    d = get_stimvol(_dd([sf], n_frames=20), MatStruct(varname="x", stimDurationMode="Block"))
    assert [x.tolist() for x in d.stimvol] == [[5.0, 11.0], [8.0]]
    assert [x.tolist() for x in d.stimDurations] == [[3.0, 10.0], [3.0]]


def test_found_one_task_message_is_matlabs(headless_ui):
    """getStimvolFromVarname.m:123: '... Found one task with multiple phases - extracting phase:
    1' (num2str of the phases; the port printed the first half only)."""
    from mrpytools.analysis.stimvol import get_stimvol_from_varname
    try:
        get_stimvol_from_varname("x", MatStruct(), MatStruct())
    except Exception:  # noqa: BLE001  (the stimfile is empty: the message comes first)
        pass
    assert "(getStimvolFromVarname) Found one task with multiple phases - extracting phase: 1" \
        in headless_ui.messages
    headless_ui.calls.clear()
    try:
        get_stimvol_from_varname(MatStruct(varname="x", phaseNum=np.array([1.0, 2.0])),
                                 MatStruct(), MatStruct())
    except Exception:  # noqa: BLE001
        pass
    assert "(getStimvolFromVarname) Found one task with multiple phases - extracting phase: " \
           "1  2" in headless_ui.messages


# ------------------------------------------- the refusals on a session (positions of the runs)
@pytest.fixture(scope="module")
def _concat_template(tmp_path_factory):
    """A session made once: Raw 1-3 (30 frames, 2 junk), MotionComp 1-3 made from them, the
    Concatenation of MotionComp 1-3; stimvol files sv1-3, an empty one, AFNI files afni1-3 in
    Etc."""
    import sys
    from mrpytools.analysis.concat import concat_tseries
    from mrpytools.core.mlr import close_session
    from mrpytools.core.view import view_set
    from mrpytools.io.matfile import savemat
    from mrpytools.io.tseries import save_new_tseries_file
    sys.path.insert(0, os.path.dirname(__file__))
    from _session_factory import make_session
    root = str(tmp_path_factory.mktemp("stimvolsession") / "s")
    rng = np.random.default_rng(0)
    try:
        v = make_session(root, [100 + rng.normal(size=(4, 4, 2, 30)) for _ in range(3)], junk=2)
        etc = os.path.join(root, "Etc")
        os.makedirs(etc, exist_ok=True)
        for k in range(1, 4):
            savemat(os.path.join(etc, f"sv{k}.mat"),
                    {"stimvol": [np.array([3.0, 10.0]) + k, np.array([6.0])],
                     "stimNames": ["a", "b"]})
            ts = np.zeros((30, 1))
            ts[[5 + k], 0] = 1
            savemat(os.path.join(etc, f"afni{k}.mat"), {"stimts": ts})
        savemat(os.path.join(etc, "empty.mat"), {"stimvol": []})
        view_set(v, "newGroup", "MotionComp")
        view_set(v, "curGroup", 2)
        for k in range(1, 4):
            save_new_tseries_file(v, os.path.join(root, "Raw", "TSeries", f"run0{k}.nii"),
                                  MatStruct(fileName=f"mc{k}.nii", description=f"mc{k}",
                                            junkFrames=0.0, originalFileName=[f"run0{k}.nii"],
                                            originalGroupName=["Raw"]))
            view_set(v, "stimFileName", f"sv{k}.mat", k, 1)
        concat_tseries(v, default_params=True)
    finally:
        close_session()
    return root


@pytest.fixture
def concat_session(_concat_template, tmp_path):
    import shutil
    from mrpytools.core.mlr import mlr, open_session
    from mrpytools.core.view import new_view, view_get
    root = str(tmp_path / "s")
    shutil.copytree(_concat_template, root)
    open_session(root)
    v = new_view()
    yield v, int(view_get(v, "groupNum", "Concatenation"))
    mlr.reset()


def _concat_d(v, g):
    from mrpytools.analysis.eventrelated import load_scan
    return load_scan(v, 1, g, 0)


def test_refusal_names_the_run_without_a_stimfile(concat_session, headless_ui):
    """A run whose original scan has no stimfile, in the middle or last: refused, the message
    naming the run, its scans, what MATLAB does with it and how to include a run without events
    on purpose; viewGet 'stimFile' with removeEmpties 0 keeps the run's position."""
    from mrpytools.core.view import view_get, view_set
    v, g = concat_session
    view_set(v, "stimFileName", "", 2, 1)
    kept = view_get(v, "stimFile", 1, g, False)
    assert len(kept) == 3 and kept[1] is None and str(kept[2].filename).endswith("sv3.mat")
    with pytest.raises(ValueError) as e:
        get_stimvol(_concat_d(v, g), "x")
    text = str(e.value)
    assert text.startswith("(getStimvol) This scan is a concatenation of 3 runs, but 2 "
                           "stimfiles (sv1.mat, sv3.mat) were found for it: run 2 (MotionComp "
                           "scan 2, made from Raw scan 2) has no stimfile. Each run needs exactly "
                           "one stimfile")
    assert "the last run would have none (MATLAB's getStimvol does that, without a word)" in text
    assert "savemat(<file>, {'stimvol': []})" in text and "stimvol = {}" in text
    view_set(v, "stimFileName", "sv2.mat", 2, 1)
    view_set(v, "stimFileName", "", 3, 1)
    with pytest.raises(ValueError) as e:
        get_stimvol(_concat_d(v, g), "x")
    assert ": run 3 (MotionComp scan 3, made from Raw scan 3) has no stimfile." in str(e.value)
    assert "Otherwise run 3 would have no events" in str(e.value)
    # a d without the scan's numbers (a script's): the count only
    d = _concat_d(v, g)
    del d.scanNum
    with pytest.raises(ValueError) as e:
        get_stimvol(d, "x")
    assert "but 2 stimfiles (sv1.mat, sv2.mat) were found for it. Each run" in str(e.value)
    # MATLAB's order with matlab=True: run 1's and run 2's events, run 3 none (the runs: 30
    # frames each, no junk frames left -- the MotionComp scans were copied whole)
    d = get_stimvol(_concat_d(v, g), "x", matlab=True)
    assert d.stimvol[0].tolist() == [4.0, 11.0, 35.0, 42.0]


def test_refusal_of_a_run_linked_to_two_stimfiles(concat_session, headless_ui):
    """A run linked to two stimfiles: viewGet nests them in the run's entry, so the count of
    entries is right; MATLAB stops at '.filetype' of the cell (getStimvol.m:236), the port
    stopped with an AttributeError: refused, naming the run -- with matlab=True too."""
    from mrpytools.core.view import view_get, view_set
    v, g = concat_session
    view_set(v, "stimFileName", ["sv2.mat", "sv3.mat"], 2, 1)
    assert len(view_get(v, "stimFile", 1, g)) == 3
    for matlab in (None, True):
        with pytest.raises(ValueError) as e:
            get_stimvol(_concat_d(v, g), "x", matlab=matlab)
        text = str(e.value)
        assert ": run 2 (MotionComp scan 2, made from Raw scan 2) has 2 (sv2.mat, sv3.mat)." \
            in text
        assert "MATLAB's getStimvol stops with an error at a run with several" in text
        assert "stimvol = {}" not in text
    # a run without one and a run with two: both named
    view_set(v, "stimFileName", "", 3, 1)
    with pytest.raises(ValueError) as e:
        get_stimvol(_concat_d(v, g), "x")
    assert str(e.value).startswith("(getStimvol) This scan is a concatenation of 3 runs, and its "
                                   "3 stimfiles (sv1.mat, sv2.mat, sv3.mat) are not one per run: "
                                   "run 2 (MotionComp scan 2, made from Raw scan 2) has 2 "
                                   "(sv2.mat, sv3.mat); run 3 (MotionComp scan 3, made from Raw "
                                   "scan 3) has no stimfile.")


def test_a_run_without_events_through_an_empty_stimvol_file(concat_session, headless_ui):
    """What the refusal advises: a stimvol file holding no events (savemat(..., {'stimvol': []}))
    linked to the run -- the run counts, without events, the others' events in their runs
    (also as run 1)."""
    from mrpytools.core.view import view_set
    v, g = concat_session
    view_set(v, "stimFileName", "empty.mat", 2, 1)
    d = get_stimvol(_concat_d(v, g), "x")
    assert [x.tolist() for x in d.stimvol] == [[4.0, 11.0, 66.0, 73.0], [6.0, 66.0]]
    view_set(v, "stimFileName", "empty.mat", 1, 1)
    view_set(v, "stimFileName", "sv2.mat", 2, 1)
    d = get_stimvol(_concat_d(v, g), "x")
    assert [x.tolist() for x in d.stimvol] == [[35.0, 42.0, 66.0, 73.0], [36.0, 66.0]]
    assert [str(x) for x in np.ravel(d.stimNames)] == ["a", "b"]


def test_an_average_with_several_stimfiles(concat_session, headless_ui):
    """An Average (no concatInfo, a stimfile per scan averaged; getStimvol.m:383-386): MATLAB says
    'No concatInfo found for multiple stimfiles' and keeps the first stimfile's events -- so does
    the port (the average's single junk total for each), saying when every stimfile gives the same,
    warning once how they differ when they don't (the user's decision of 2026-12-06: averaging is
    not refused, an average may be made for another purpose; matlab=True: MATLAB's, no comparison),
    refused when a scan has two (MATLAB stops with an error)."""
    from mrpytools.analysis.average import average_tseries
    from mrpytools.core.view import view_get, view_set
    v, g = concat_session
    view_set(v, "curGroup", 1)
    for k in (1, 2, 3):
        view_set(v, "stimFileName", "afni1.mat", k, 1)
    average_tseries(v, default_params=True)
    ga = int(view_get(v, "groupNum", "Averages"))
    assert np.ravel(view_get(v, "totalJunkedFrames", 1, ga)).tolist() == [2.0]
    d = get_stimvol(_concat_d(v, ga), "x")
    assert [x.tolist() for x in d.stimvol] == [[5.0]]
    assert headless_ui.messages[-2:] == [
        "(getStimvol) No concatInfo found for multiple stimfiles",
        "(getStimvol) The 3 stimfiles of this scan (afni1.mat, afni1.mat, afni1.mat) hold "
        "the same events: using afni1.mat's"]
    view_set(v, "stimFileName", "afni2.mat", 2, 1)
    headless_ui.calls.clear()
    n0 = len(headless_ui.warnings)
    d = get_stimvol(_concat_d(v, ga), "x")
    assert [x.tolist() for x in d.stimvol] == [[5.0]]              # (the first's: afni1.mat's)
    warned = headless_ui.warnings[n0:]
    assert len(warned) == 1 and warned[0].startswith(
        "(getStimvol) This scan has no concatInfo but 3 stimfiles (afni1.mat, afni2.mat, "
        "afni1.mat), and the events of afni2.mat are not those of afni1.mat (condition 1: 1 of 1 "
        "event at another volume, by up to 1 volume): using afni1.mat's events, as MATLAB's "
        "getStimvol does."), warned
    # the ways the warning names: a concatenation of the runs, or a stimfile linked to the
    # average itself -- viewGet reads a scan's own link before its originals', in MATLAB too
    assert "Analysis > Concatenate Time Series" in warned[0]
    assert "link the stimfile that fits this scan to the scan itself (Edit > Scan > Link " \
           "Stimfile" in warned[0]
    # once: a plot reading the events at every click warns the first time only
    d = get_stimvol(_concat_d(v, ga), "x")
    assert [x.tolist() for x in d.stimvol] == [[5.0]] and len(headless_ui.warnings) == n0 + 1
    assert get_stimvol(_concat_d(v, ga), "x", matlab=True).stimvol[0].tolist() == [5.0]
    view_set(v, "stimFileName", "afni1.mat", 1, ga)
    headless_ui.calls.clear()
    d = get_stimvol(_concat_d(v, ga), "x")
    assert [x.tolist() for x in d.stimvol] == [[5.0]] and len(d.stimfile) == 1
    assert not any("No concatInfo" in m for m in headless_ui.messages)
    view_set(v, "stimFileName", "", 1, ga)
    view_set(v, "stimFileName", ["afni2.mat", "afni3.mat"], 2, 1)
    with pytest.raises(ValueError, match=r"^\(getStimvol\) This scan was made from 3 scans, each "
                                         r"of which needs one stimfile, but Raw scan 2 has 2 "
                                         r"\(afni2\.mat, afni3\.mat\)\. MATLAB's getStimvol stops "
                                         r"with an error here") as e:
        get_stimvol(_concat_d(v, ga), "x")
    assert "Or link one stimfile to this scan itself (Edit > Scan > Link Stimfile" in str(e.value)


def test_differences_of_an_averages_stimfiles_in_a_few_words():
    """How the events of a stimfile differ from the first's, as the refusal says it: events
    moved (how many, by how much, in volumes), another number of events, other durations, other
    conditions; at most three conditions named."""
    from mrpytools.analysis.stimvol import _differences
    a = (["left", "right"], [np.array([3.0, 9.0, 15.0]), np.array([6.0])],
         [np.ones(3), np.ones(1)])
    b = (["left", "right"], [np.array([3.0, 10.0, 17.0]), np.array([6.0])],
         [np.ones(3), np.ones(1)])
    assert _differences(a, b, 1.0) == "condition left: 2 of 3 events at other volumes, by up " \
                                      "to 2 volumes"
    assert _differences(a, b, 2.0).endswith("by up to 1 volume")         # (samples of half volumes)
    b = (["left", "right"], [np.array([3.0, 9.0]), np.array([6.0])], [np.ones(2), np.full(1, 2.0)])
    assert _differences(a, b, 1.0) == "condition left: 2 events against 3; condition right: " \
                                      "other durations"
    assert _differences(a, (["up"], [np.zeros(0)], [np.zeros(0)]), 1.0) == \
        "other conditions: up against left, right"
    many = ([str(k) for k in range(5)], [np.array([1.0])] * 5, [np.ones(1)] * 5)
    moved = ([str(k) for k in range(5)], [np.array([2.0])] * 5, [np.ones(1)] * 5)
    assert _differences(many, moved, 1.0).endswith("; 2 more conditions")


def test_a_scan_made_from_one_scan_linked_to_two(concat_session, headless_ui):
    """A motion-compensated scan (one original) whose Raw scan is linked to two stimfiles:
    viewGet nests them in its one entry, MATLAB's getStimvol stops at '.filetype' of the cell
    (getStimvol.m:236); refused here, naming the scan the stimfiles come from -- not 'made from
    several scans'."""
    from mrpytools.analysis.eventrelated import load_scan
    from mrpytools.core.view import view_get, view_set
    v, g = concat_session
    view_set(v, "stimFileName", ["sv2.mat", "sv3.mat"], 2, 1)
    gm = int(view_get(v, "groupNum", "MotionComp"))
    for matlab in (None, True):
        with pytest.raises(ValueError) as e:
            get_stimvol(load_scan(v, 2, gm, 0), "x", matlab=matlab)
        assert str(e.value).startswith(
            "(getStimvol) This scan (MotionComp scan 2, made from Raw scan 2) takes its stimfile "
            "from Raw scan 2, which is linked to 2 (sv2.mat, sv3.mat); a scan needs one. MATLAB's "
            "getStimvol stops with an error here. Link one stimfile to Raw scan 2 (for scans of "
            "group Raw: mrpytools set-stimfile"), str(e.value)
        assert "made from several" not in str(e.value)


def test_prf_stimulus_needs_one_stimfile_per_run(concat_session, headless_ui):
    """pRF (v2)'s getStim takes viewGet 'stimfile''s list too: a run without a stimfile would get
    a later run's stimulus (MATLAB then stops at the run after the last entry, pRFFit.m:128):
    refused before any image is made, naming the run (StimError); matlab=True goes MATLAB's way.
    A run whose scan is linked to two stimfiles: refused (MATLAB stops at it)."""
    from mrpytools.analysis.prf.stimulus import StimError, get_stim
    from mrpytools.core.view import view_set
    v, g = concat_session
    view_set(v, "stimFileName", "", 2, 1)
    with pytest.raises(StimError) as e:
        get_stim(v, 1, MatStruct(), group_num=g)
    assert str(e.value).startswith("(pRFFit) This scan is a concatenation of 3 runs, but "
                                   "stimfiles (sv1.mat, sv3.mat) were found for 2 of them: run 2 "
                                   "(MotionComp scan 2, made from Raw scan 2) has no stimfile.")
    assert ("Otherwise the stimfiles would be taken in order: each run after a missing one would "
            "get the stimulus of a later run, and MATLAB's pRF stops with an index error at run "
            "3.") in str(e.value)
    assert "Computing stim image" not in " ".join(headless_ui.messages)
    get_stim(v, 1, MatStruct(), group_num=g, matlab=True)       # (no check: MATLAB's path)
    # the last runs missing: named, and where MATLAB's pRF stops
    view_set(v, "stimFileName", "sv2.mat", 2, 1)
    view_set(v, "stimFileName", "", 3, 1)
    with pytest.raises(StimError) as e:
        get_stim(v, 1, MatStruct(), group_num=g)
    assert "Otherwise run 3 would have no stimulus image (MATLAB's pRF stops with an index error " \
           "at run 3)." in str(e.value)
    view_set(v, "stimFileName", "", 2, 1)
    with pytest.raises(StimError) as e:
        get_stim(v, 1, MatStruct(), group_num=g)
    assert "Otherwise runs 2 and 3 would have no stimulus image (MATLAB's pRF stops with an " \
           "index error at run 2)." in str(e.value)
    # a run whose scan (one original) is linked to two: refused, also without a missing run
    view_set(v, "stimFileName", ["sv2.mat", "sv1.mat"], 2, 1)
    view_set(v, "stimFileName", "sv3.mat", 3, 1)
    with pytest.raises(StimError) as e:
        get_stim(v, 1, MatStruct(), group_num=g)
    assert str(e.value).startswith(
        "(pRFFit) This scan is a concatenation of 3 runs, and its stimfiles (sv1.mat, sv2.mat, "
        "sv1.mat, sv3.mat) do not pair with them: run 2 (MotionComp scan 2, made from Raw scan 2) "
        "has 2 (sv2.mat, sv1.mat)."), str(e.value)
    assert "MATLAB's pRF stops with an error at a run whose scan is linked to several " \
           "stimfiles." in str(e.value)
    assert "a run that is an average of scans may have one for each scan averaged" in str(e.value)


def _prf_stim(k, frames=12):
    """A pRF stimulus image (3 x 2 pixels) with one lit pixel in frame k."""
    im = np.zeros((3, 2, frames), dtype=np.float32)
    im[0, 0, k] = 1
    return MatStruct(im=im, x=np.zeros((3, 2)), y=np.zeros((3, 2)), t=np.arange(float(frames)))


@pytest.fixture(scope="module")
def _averages_template(tmp_path_factory):
    """A session made once: Raw 1-4 (12 frames, no junk frames), Averages 1 (Raw 1-2) and 2 (Raw
    3-4), Concatenation 1 = the two Averages; stimfiles p1-p6 in Etc holding a pRFStimImage --
    p1 = p2 and p3 = p4 (one sequence per average), p5 lit at another frame -- and the AFNI time
    series stimts (getStimvol's 'afni' type); Raw k linked to pk."""
    import sys
    from mrpytools.analysis.average import average_tseries
    from mrpytools.analysis.concat import concat_tseries
    from mrpytools.core.mlr import close_session
    from mrpytools.core.view import view_get, view_set
    from mrpytools.io.matfile import savemat
    sys.path.insert(0, os.path.dirname(__file__))
    from _session_factory import make_session
    root = str(tmp_path_factory.mktemp("stimvolaverages") / "s")
    rng = np.random.default_rng(1)
    try:
        v = make_session(root, [100 + rng.normal(size=(3, 3, 2, 12)) for _ in range(4)], junk=0)
        etc = os.path.join(root, "Etc")
        os.makedirs(etc)
        for k, frame in ((1, 1), (2, 1), (3, 2), (4, 2), (5, 7), (6, 1)):
            ts = np.zeros((12, 1))
            ts[frame + 2, 0] = 1
            savemat(os.path.join(etc, f"p{k}.mat"), {"pRFStimImage": _prf_stim(frame),
                                                     "stimts": ts})
        for k in range(1, 5):
            view_set(v, "stimFileName", f"p{k}.mat", k, 1)
        for scans in ([1, 2], [3, 4]):
            view_set(v, "curGroup", 1)
            average_tseries(v, default_params=True, scan_list=scans)
        view_set(v, "curGroup", int(view_get(v, "groupNum", "Averages")))
        concat_tseries(v, default_params=True, scan_list=[1, 2])
    finally:
        close_session()
    return root


@pytest.fixture
def averages_session(_averages_template, tmp_path):
    import shutil
    from mrpytools.analysis.prf.stimulus import clear_stim_cache
    from mrpytools.core.mlr import mlr, open_session
    from mrpytools.core.view import new_view, view_get
    root = str(tmp_path / "s")
    shutil.copytree(_averages_template, root)
    open_session(root)
    clear_stim_cache()
    v = new_view()
    yield v, int(view_get(v, "groupNum", "Concatenation"))
    clear_stim_cache()
    mlr.reset()


def _stims(v, g, matlab=False, **params):
    """pRF's getStim on scan 1 of group g, its cache emptied first (the stim images as stored:
    no y flip), with fitParams' stimImageDiffTolerance etc. as given."""
    from mrpytools.analysis.prf.driver import first_fit_concat_info
    from mrpytools.analysis.prf.stimulus import clear_stim_cache, get_stim
    fp = MatStruct(xFlipStimulus=0, yFlipStimulus=1, timeShiftStimulus=0, verbose=0,
                   saveStimImage=0, recomputeStimImage=0, stimImageDiffTolerance=5)
    for name, value in params.items():
        fp[name] = value
    fp.concatInfo = first_fit_concat_info(v, 1, g)
    clear_stim_cache()
    return get_stim(v, 1, fp, group_num=g, matlab=matlab)


def _lit(stims):
    """The frame lit in each stim image (_prf_stim)."""
    return [int(np.flatnonzero(s.im[0, 0])[0]) for s in stims]


def test_prf_on_a_concatenation_of_averages(averages_session, headless_ui):
    """MATLAB's pRF takes a concatenation of averages (viewGet nests each average's stimfiles in
    the run's entry, viewGet.m:437-441; pRFGetStimImageFromStimfile recurses; checkStimForAverages
    compares each average's images and keeps the first, pRFFit.m:935-1006): so does the port --
    one stim per run, each average's first, no question when they agree; images that differ ask
    MATLAB's question (or pass within stimImageDiffTolerance); getStimvol refuses the same
    concatenation (MATLAB's getStimvol stops at the nested entry, getStimvol.m:236)."""
    from mrpytools.analysis.prf.stimulus import StimError
    from mrpytools.core.view import view_get, view_set
    v, g = averages_session
    assert [len(e) for e in view_get(v, "stimFile", 1, g)] == [2, 2]
    stims = _stims(v, g)
    assert len(stims) == 2 and _lit(stims) == [1, 2]
    assert "(pRFFit) Computing stim image" in headless_ui.messages
    assert not any("does not match" in m for m in headless_ui.messages)
    assert not headless_ui.calls_to("ask_question")
    assert _lit(_stims(v, g, matlab=True)) == [1, 2]          # (matlab=True: no check, the same)
    # Raw 2 linked to p5 (lit at frame 7, not 1: 2 of 12 volumes differ, 16.7 %): MATLAB's
    # message and question (above stimImageDiffTolerance 5); at a tolerance of 20 the message
    view_set(v, "stimFileName", "p5.mat", 2, 1)
    headless_ui.calls.clear()
    assert _lit(_stims(v, g)) == [1, 2]                       # (the question answered Yes)
    assert any("Stimulus files are different at 2 of 12 vols (16.7%)" in m
               for m in headless_ui.messages)
    assert len(headless_ui.calls_to("ask_question")) == 1
    headless_ui.calls.clear()
    assert _lit(_stims(v, g, stimImageDiffTolerance=20)) == [1, 2]
    assert any("minor timing inconsistencies" in m for m in headless_ui.messages)
    assert not headless_ui.calls_to("ask_question")
    # getStimvol: refused, naming the runs (MATLAB stops at the nested entry)
    with pytest.raises(ValueError) as e:
        get_stimvol(_concat_d(v, g), "x")
    assert ": run 1 (Averages scan 1, an average of 2 scans) has 2 (p1.mat, p5.mat); run 2 " \
           "(Averages scan 2, an average of 2 scans) has 2 (p3.mat, p4.mat)." in str(e.value)
    assert "the way for a run that is an average of runs of one stimulus sequence" in str(e.value)
    # ... unless each average has a stimfile of its own (read before its scans', in MATLAB too)
    ga = int(view_get(v, "groupNum", "Averages"))
    view_set(v, "stimFileName", "p1.mat", 1, ga)
    view_set(v, "stimFileName", "p3.mat", 2, ga)
    d = get_stimvol(_concat_d(v, g), "x")
    assert [x.tolist() for x in d.stimvol] == [[4.0, 17.0]]
    view_set(v, "stimFileName", "", 1, ga)
    view_set(v, "stimFileName", "", 2, ga)
    # an averaged scan linked to two: refused for pRF too (MATLAB compares a cell's .im: stops)
    view_set(v, "stimFileName", ["p1.mat", "p6.mat"], 1, 1)
    with pytest.raises(StimError) as e:
        _stims(v, g)
    assert str(e.value).startswith(
        "(pRFFit) This scan is a concatenation of 2 runs, and its stimfiles (p1.mat, p6.mat, "
        "p5.mat, p3.mat, p4.mat) do not pair with them: run 1 (Averages scan 1, an average of 2 "
        "scans): Raw scan 1 has 2 (p1.mat, p6.mat)."), str(e.value)
    # an average without any stimfile: a run missing (viewGet leaves it out)
    view_set(v, "stimFileName", "p1.mat", 1, 1)
    view_set(v, "stimFileName", "", 3, 1)
    view_set(v, "stimFileName", "", 4, 1)
    with pytest.raises(StimError) as e:
        _stims(v, g)
    assert str(e.value).startswith(
        "(pRFFit) This scan is a concatenation of 2 runs, but stimfiles (p1.mat, p5.mat) were "
        "found for 1 of them: run 2 (Averages scan 2, an average of 2 scans) has no stimfile.")
    # one scan of an average linked: that one's image (MATLAB's averageOneLinked)
    view_set(v, "stimFileName", "p4.mat", 4, 1)
    assert _lit(_stims(v, g, stimImageDiffTolerance=20)) == [1, 2]


def test_a_concatenation_linked_itself(concat_session, headless_ui):
    """A concatenation linked itself to a stimfile (viewGet reads the scan's own link, not its
    runs'): MATLAB's getStimvol reads it as run 1's -- the events within run 1 kept, every later
    one removed with its 'Removing' line --: refused, saying so; matlab=True does MATLAB's. With
    one stimfile per run linked to it, in order: accepted (MATLAB's way too)."""
    from mrpytools.analysis.prf.stimulus import StimError, get_stim
    from mrpytools.core.view import view_get, view_set
    from mrpytools.io.matfile import savemat
    v, g = concat_session
    savemat(os.path.join(str(view_get(v, "homeDir")), "Etc", "whole.mat"),
            {"stimvol": [np.array([4.0, 40.0, 70.0])], "stimNames": ["a"]})
    view_set(v, "stimFileName", "whole.mat", 1, g)
    with pytest.raises(ValueError) as e:
        get_stimvol(_concat_d(v, g), "x")
    assert str(e.value).startswith(
        "(getStimvol) This scan is a concatenation of 3 runs, and it is linked itself to 1 "
        "stimfile (whole.mat), not its runs. MATLAB's getStimvol reads it as run 1's: the events "
        "within run 1's frames are kept and every later one removed"), str(e.value)
    assert "Unlink the concatenation's own (Edit > Scan > Unlink Stimfile on it)" in str(e.value)
    headless_ui.calls.clear()
    d = get_stimvol(_concat_d(v, g), "x", matlab=True)
    assert [x.tolist() for x in d.stimvol] == [[4.0]]
    assert any(m.startswith("(getStimvol) Removing 2 event(s) from concatenated scan 1:")
               for m in headless_ui.messages)
    with pytest.raises(StimError, match=r"MATLAB's pRF takes them as the runs' stimuli, in "
                                        r"order, and stops with an index error at run 2\."):
        get_stim(v, 1, MatStruct(), group_num=g)
    view_set(v, "stimFileName", ["sv1.mat", "sv2.mat", "sv3.mat"], 1, g)
    d = get_stimvol(_concat_d(v, g), "x")
    assert [x.tolist() for x in d.stimvol] == [[4.0, 11.0, 35.0, 42.0, 66.0, 73.0],
                                               [6.0, 36.0, 66.0]]
