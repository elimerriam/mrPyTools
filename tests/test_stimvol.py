"""getStimvol's GLM_v2 timing fields (analysis/stimvol.py get_stimvol: supersamplingMode,
stimDurationMode, stimDuration and the supersampling factors -- getStimvol.m:133-342), on
synthetic 'stimvol' stimfiles (no session needed) and the 7T session's mgl stimfiles: the
'Automatic' and 'Set value' supersampling modes, 'Block' durations, MATLAB's messages and its
getStimvol.m:181 duration quirk, and the durations' class (double, as MATLAB's)."""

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
