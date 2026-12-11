"""Edit > Scan > Edit Stimfile (plot/editstimfile.py, plot/editstimfile_car.py, io/varian.py,
io/matsplice.py): mgl's editStimfile.m and what it calls -- makeTraces, getedges,
getSmoothColor, getVolEvent, deleteVolume, makeDispStr, the figure, the dialog's callbacks, the
zoom, Export and Save (on copies in tmp_path: never in the example sessions) -- on a tiny
synthetic stimfile worked out by hand from the MATLAB code, on synthetic sessions, synthetic car /
procpar / bit files, and the 7T session's real stimfiles."""

import datetime as dt
import os
import shutil

import numpy as np
import pytest

import _example_data       # (where the real example data are: tests/_example_data.py)
from mrpytools import mlab
from mrpytools.io.matfile import MatStruct, loadmat, savemat
from mrpytools.plot import editstimfile as ES
from mrpytools.plot.editstimfile import (EditStimfile, auto_limits, datenum, delete_event,
                                         disp_str, edit_stimfile, edit_stimfile_command,
                                         get_edges, get_smooth_color, get_vol_event, make_traces,
                                         trigger_extra)


@pytest.fixture(autouse=True)
def _one_editor():
    """No editor left open between tests (the module keeps the one shown)."""
    yield
    if ES._OPEN is not None:
        ES._OPEN.close()
    ES.workspace.clear()


# ==============================================================================================
# a tiny stimfile, worked out by hand from makeTraces.m
# ==============================================================================================
def tiny_myscreen(**over):
    """Six ticks from 10 s to 15 s; events: volume 1 at tick 1 (10 s), trace 2 = 3 from tick 3
    (11 s), volume 2 at tick 4 (12.5 s), trace 2 = 1 from tick 4 (12.6 s). The event arrays are
    preallocated beyond n (as mgl's are), force n long."""
    pad = lambda v: np.array([v + [0.0, 0.0]], dtype=float)   # noqa: E731
    ms = MatStruct(tick=6.0, time=10.0, endtimeSecs=15.0, framesPerSecond=60.0, volnum=2.0,
                   starttime="02-Jan-2026 10:00:00", endtime="02-Jan-2026 10:07:55",
                   traceNames=mlab.cell_row(["volume", "other", "segment"]),
                   events=MatStruct(n=4.0, tracenum=pad([1, 2, 1, 2]), data=pad([1, 3, 1, 1]),
                                    ticknum=pad([1, 3, 4, 4]), volnum=pad([0, 0, 1, 1]),
                                    time=pad([10.0, 11.0, 12.5, 12.6]),
                                    force=np.array([[1.0, 0, 1, 0]])))
    for k, v in over.items():
        ms[k] = v
    return ms


def tiny_task():
    phase = MatStruct(taskFilename="zTask.m", segmentTrace=2.0)
    other = MatStruct(taskFilename="aTask.m")
    return mlab.cell_row([mlab.cell_row([phase]), mlab.cell_row([other, phase])])


def write_tiny(path, **over):
    savemat(str(path), {"myscreen": tiny_myscreen(**over), "task": tiny_task(),
                        "stimulus": MatStruct(width=1.0)}, compress=False)
    return str(path)


def test_make_traces_by_hand():
    ms0 = tiny_myscreen()
    ms = make_traces(ms0)
    # time: the ramp 10:1.25:15 into ticks 2-6, then 10:0.5:11 over ticks 1-3, 11:1.5:12.5 over
    # 3-4, the second event at tick 4 overwriting it with 12.6; minus time(1)
    np.testing.assert_allclose(ms.time, [[0, 0.5, 1, 2.6, 3.75, 5]], atol=1e-12)
    assert ms.time.shape == (1, 6)
    np.testing.assert_array_equal(ms.traces, [[1, 0, 0, 1, 0, 0], [0, 0, 3, 1, 1, 1]])
    for name in ("tracenum", "data", "ticknum", "volnum", "time"):
        assert ms.events[name].shape == (1, 4)            # cut to n
    assert ms0.events.tracenum.shape == (1, 6) and np.ndim(ms0.time) == 0   # not changed


def test_make_traces_nan_ticknum_and_endtime(headless_ui, tmp_path):
    """A NaN tick number (a volume spoofed after the run's end) is worked out from the last event
    that has one -- MATLAB takes the last of all events, not the last before --; a tick past
    myscreen.tick makes the time vector grow but not the traces, as MATLAB's assignments do. A
    computed tick below 1 errors (MATLAB: 'Index must be a positive integer'), which Edit
    Stimfile reports. endtimeSecs missing: datenum of endtime (days, as MATLAB)."""
    ms0 = tiny_myscreen()
    tk = ms0.events.ticknum.copy()
    tk[0, 3] = np.nan                                     # event 4: 12.6 s, trace 2 = 1
    ms0.events.ticknum = tk
    ms = make_traces(ms0)
    # last good event: event 3 (tick 4, 12.5 s): 4 + round(0.1 * 60) = 10
    assert "(makeTraces) Fixing bad ticknum for event 4: 10" in headless_ui.messages
    assert ms.traces.shape == (2, 6) and ms.time.shape == (1, 10)
    np.testing.assert_array_equal(ms.traces[1], [0, 0, 3, 3, 3, 3])
    np.testing.assert_allclose(ms.time[0, 3:], 2.5 + np.arange(7) * 0.1 / 6, atol=1e-12)
    spec_t = ES._same_length(ms.time, ms.traces[0])
    assert spec_t[0].size == spec_t[1].size == 6          # (MATLAB's plot errors)
    tk[0, 3], tk[0, 1] = 4.0, np.nan                      # event 2: 4 + round(-1.6*60) = -92
    ms0.events.ticknum = tk
    with pytest.raises(ValueError, match="event 2 has tick number -92"):
        make_traces(ms0)
    p = str(tmp_path / "bad.mat")
    savemat(p, {"myscreen": ms0})
    assert edit_stimfile(p, show=False) is None
    assert any(m.startswith("(editStimfile) Could not make the traces of ") for m in
               headless_ui.messages)
    ms1 = tiny_myscreen()
    del ms1.endtimeSecs
    out = make_traces(ms1)
    assert out.endtimeSecs == pytest.approx(datenum("02-Jan-2026 10:07:55"))


def test_datenum():
    assert datenum("02-Jan-2026 10:07:55") == pytest.approx(739984 + 36475 / 86400, abs=1e-9)
    assert datenum("01-Jan-0001") == 367.0
    with pytest.raises(ValueError):
        datenum("2026-01-02")


def test_get_edges():
    e = get_edges([1, 0, 0, 1, 1, 0, 1], 0.5)            # a first sample past the cutoff: an edge
    np.testing.assert_array_equal(e.rising, [[1, 4, 7]])
    np.testing.assert_array_equal(e.falling, [[1, 5, 7]])
    assert e.n == 3 and e.completeN == 3
    np.testing.assert_array_equal(e.len, [[0, 1, 0]])
    np.testing.assert_array_equal(e.dilated, [[1, 1, 1, 1, 1, 1, 1]])
    e = get_edges([0, -2, -3, 0, -1], -0.5)              # negative cutoff: below it
    np.testing.assert_array_equal(e.rising, [[2, 5]])
    np.testing.assert_array_equal(e.falling, [[3, 5]])
    e = get_edges([0, 0, 0], 0.5)
    assert e.n == 0 and e.rising.size == 0 and "len" not in e and "completeN" not in e


def test_get_smooth_color_and_auto_limits(headless_ui):
    assert get_smooth_color(1, 3, "hsv") == (1.0, 0.0, 0.0)
    assert get_smooth_color(2, 3, "hsv") == pytest.approx((0.0, 1.0, 0.0))
    assert get_smooth_color(3, 3, "hsv") == pytest.approx((0.0, 0.0, 1.0))
    # gray skips its top 20%: a table of ceil(10*1.2) = 12 entries, colour 10 is gray(12)(10)
    assert get_smooth_color(10, 10) == pytest.approx(tuple(mlab.gray(12)[9]))
    assert get_smooth_color(4, 3, "hsv") == (0.5, 0.5, 0.5)
    assert "(getSmoothColor) Color 4 out of bounds [1 3]" in headless_ui.messages
    assert auto_limits(0, 13) == (0.0, 15.0)
    assert auto_limits(0, 6) == (0.0, 6.0)
    assert auto_limits(0, 0) == (-1.0, 1.0)
    assert auto_limits(-400, 400, 2) == (-500.0, 500.0)
    # the seven-row figure (one interval fits): one interval is the data's own range, data across
    # zero take the fewest any step gives (two, the smallest such step) -- MATLAB R2025b's
    # [0 13], [-500 500], [-1000 1000], [0 2000] (editstimfile_check section C)
    from mrpytools.plot.editstimfile import AUTO_INTERVALS
    assert AUTO_INTERVALS == {2: 4, 7: 1}
    assert auto_limits(0, 13, 1) == (0.0, 13.0)
    assert auto_limits(-400, 400, 1) == (-500.0, 500.0)
    assert auto_limits(-1000, 1000, 1) == (-1000.0, 1000.0)
    assert auto_limits(0, 2000, 1) == (0.0, 2000.0)
    assert auto_limits(0.1, 0.30000000000000004, 2) == (0.1, 0.3)      # ticks as decimals
    assert auto_limits(-1e-12, 3e-12, 4) == (-1e-12, 3e-12)           # (not rounded to 0)
    assert auto_limits(-7, 13, 4) == (-10.0, 20.0)


def test_extra_disp_str_and_vol_event():
    ms = make_traces(tiny_myscreen())
    e = trigger_extra(ms)
    np.testing.assert_allclose(e["triggerTimes"], [0, 2.6])
    assert e["firstTriggerTime"] == 0 and e["lastTriggerTime"] == pytest.approx(2.6)
    assert e["scanEndTime"] == pytest.approx(5.2)
    assert (e["minTime"], e["maxTime"]) == (0.0, 5.0)
    assert disp_str("tiny", ms, tiny_task()) == (
        "tiny (aTask.m, zTask.m) nVols: 2 (02-Jan-2026 10:00:00 -> 02-Jan-2026 10:07:55) "
        "tr=2.600")
    # volume 2 is event 3, 2.5 s after the first event (the tick's time is 2.6: the next event
    # at that tick overwrote it -- MATLAB's red line sits at 2.5 too)
    assert get_vol_event(ms, 2) == {"num": 3, "time": pytest.approx(2.5)}
    assert get_vol_event(ms, 3) is None and get_vol_event(ms, 0) is None
    assert get_vol_event(ms, 1.5) is None                 # MATLAB errors indexing with 1.5


def test_delete_event():
    ev = make_traces(tiny_myscreen()).events
    new = delete_event(ev, 3)
    assert new.n == 3
    np.testing.assert_array_equal(new.tracenum, [[1, 2, 2]])
    np.testing.assert_array_equal(new.volnum, [[0, 0, 0]])    # later events one volume earlier
    np.testing.assert_array_equal(new.force, [[1, 0, 0]])
    np.testing.assert_array_equal(new.time, [[10.0, 11.0, 12.6]])
    assert ev.n == 4                                      # not changed


# ==============================================================================================
# the editor on the tiny stimfile
# ==============================================================================================
def _editor(tmp_path, **kw):
    path = write_tiny(tmp_path / "tiny_stim01.mat")
    ed = edit_stimfile([path], show=False, **kw)
    assert ed is not None
    return ed


def test_load_and_figure(tmp_path, headless_ui):
    ed = _editor(tmp_path)
    assert ed.n_loaded == 1 and ed.short == ["tiny_stim01"]
    assert "(editStimfile) Loading stimfile %s" % (tmp_path / "tiny_stim01.mat") \
        in headless_ui.messages
    spec = ed.show().handle.spec
    assert spec.name == ES.WINDOW and (spec.nrows, spec.ncols) == (2, 1)
    vol, seg = spec.panels
    assert vol.title.startswith("tiny_stim01 (aTask.m, zTask.m) nVols: 2")
    assert vol.ylabel == "Volume trace" and vol.ylim == (-0.1, 2.0) and vol.xlim == (0.0, 5.0)
    np.testing.assert_array_equal(vol.traces[0].y, [1, 0, 0, 1, 0, 0])
    assert vol.traces[0].color == (0, 0, 0)
    assert vol.traces[1].color == (1, 0, 0)               # volume 1 in red, at 0
    np.testing.assert_array_equal(vol.traces[1].x, [0, 0])
    assert [(t.x, t.y, t.text, t.halign) for t in vol.texts] == [
        (0.0, 1.5, "1", "center"), (pytest.approx(2.6), 1.5, "2", "center")]
    assert seg.title == "Segment trace" and seg.xlabel == "Time (sec)"
    assert seg.ylabel == "Segment num" and seg.ylim == (0.0, 3.0)
    assert len(seg.traces) == 1 and seg.traces[0].color == (1.0, 0.0, 0.0)
    np.testing.assert_array_equal(seg.traces[0].y, [0, 0, 3, 1, 1, 1])
    # the trace is 1 at three ticks but has one event of data 1: the event's time from the
    # first event, less the first pulse's time
    assert [(t.x, t.text) for t in seg.texts] == [(pytest.approx(2.6), "1")]
    call = headless_ui.calls_to("params_dialog")[-1]
    assert call.args == ("Edit Stimfile",) and call.kwargs["modal"] is False
    assert call.kwargs["defaults"] == {"stimFilename": "tiny_stim01", "volnum": 1.0}
    rows = ed.params_info()
    assert [r[0] for r in rows] == ["stimFilename", "volnum", "remove", "export", "save"]
    assert rows[0][1] == ["tiny_stim01"]
    assert rows[1][1:5] == [1.0, "incdec=[-1 1]", "minmax=[1 inf]",
                            "Current selected volume - shown in red"]
    assert [r[r.index("type=pushbutton") + 1] for r in rows[2:]] == [
        "buttonString=Delete volume", "buttonString=Export to base workspace",
        "buttonString=Save stimfile"]


def test_dialog_callback_moves_the_red_line(tmp_path, headless_ui):
    ed = _editor(tmp_path).show()
    ed.dialog_callback({"stimFilename": "tiny_stim01", "volnum": 2.0})
    red = headless_ui.figures[-1].spec.panels[0].traces[1]
    np.testing.assert_allclose(red.x, [2.5, 2.5])
    ed.dialog_callback({"stimFilename": "tiny_stim01", "volnum": 7.0})   # no such volume
    assert len(headless_ui.figures[-1].spec.panels[0].traces) == 1


def test_delete_volume_default_and_matlab(tmp_path, headless_ui):
    """Delete volume 2: one event fewer, the later event a volume earlier, nVols 1. The traces
    are made again from the file's time base; matlab=True on the time vector already made, as
    MATLAB's deleteVolume: tick 5 (after the last event) then gets 1.25 s -- a ramp from 0 to
    endtimeSecs = 15 less the first event's 10 s -- where the file's own ramp gives 3.75."""
    for matlab, tick5 in ((False, 3.75), (True, 1.25)):
        ed = _editor(tmp_path, matlab=matlab).show()
        ed.volnum = 2.0
        assert ed.delete_volume() is True
        ms = ed.stimfile[0].myscreen
        assert ms.volnum == 1.0 and ms.events.n == 3
        np.testing.assert_array_equal(ms.events.volnum, [[0, 0, 0]])
        np.testing.assert_allclose(ms.time, [[0, 0.5, 1, 2.6, tick5, 5]], atol=1e-12)
        np.testing.assert_array_equal(ms.traces, [[1, 0, 0, 0, 0, 0], [0, 0, 3, 1, 1, 1]])
        assert ed.dispstr[0].startswith("tiny_stim01 (aTask.m, zTask.m) nVols: 1 (")
        assert ed.dispstr[0].endswith("tr=NaN")
        e = ed.extra[0]
        assert e["triggerTimes"].tolist() == [0.0] and np.isnan(e["scanEndTime"])
        assert (e["minTime"], e["maxTime"]) == (0.0, 5.0)  # the old range, as MATLAB
        assert ed.base[0].volnum == 1.0 and np.ndim(ed.base[0].time) == 0
        assert headless_ui.figures[-1].spec.panels[0].title == ed.dispstr[0]
        ed.close()


def test_delete_volume_edge_cases(tmp_path, headless_ui):
    ed = _editor(tmp_path).show()
    ed.volnum = 5.0
    assert ed.delete_volume() is False
    assert "(editStimfile:deleteVolume) Volume 5 does not exist" in headless_ui.messages
    ed.volnum = 1.5
    assert ed.delete_volume() is False
    assert "(editStimfile:deleteVolume) Volume 1.500000e+00 does not exist" \
        in headless_ui.messages
    ed.volnum = 1.0
    assert ed.delete_volume() and ed.delete_volume()      # both volumes: no pulse left
    e = ed.extra[0]
    assert e["triggerTimes"].size == 0 and e["firstTriggerTime"] == 0.0   # (MATLAB errors)
    assert ed.stimfile[0].myscreen.volnum == 0.0
    spec = headless_ui.figures[-1].spec
    assert spec.panels[0].texts == [] and len(spec.panels[0].traces) == 1


def test_zoom(tmp_path):
    ed = _editor(tmp_path).show()
    spec = ed.on_click(1, 4.0, 1.0, frozenset())          # in: half the range around 4 s
    assert [p.xlim for p in spec.panels] == [(2.75, 5.25)] * 2
    spec = ed.on_click(0, 4.0, 0.5, frozenset())
    assert spec.panels[0].xlim == (3.375, 4.625)
    spec = ed.on_click(0, 1.0, 0.5, frozenset({"shift"}))  # out: twice, kept inside the run
    assert spec.panels[1].xlim == (0.0, 2.5)
    spec = ed.on_click(0, 1.0, 0.5, frozenset({"right"}))
    assert spec.panels[0].xlim == (0.0, 5.0) and ed.xlim is None
    ed.on_click(0, 2.0, 0.5, frozenset())
    spec = ed.on_click(0, 2.0, 0.5, frozenset({"double"}))
    assert spec.panels[0].xlim == (0.0, 5.0)
    ed.on_click(0, 2.0, 0.5, frozenset())
    ed.dialog_callback({"stimFilename": "tiny_stim01", "volnum": 1.0})
    assert ed.handle.spec.panels[0].xlim == (0.0, 5.0)  # MATLAB's redraw: the whole run
    ed2 = _editor(tmp_path, keep_zoom=True).show()
    ed2.on_click(0, 2.0, 0.5, frozenset())
    ed2.dialog_callback({"stimFilename": "tiny_stim01", "volnum": 2.0})
    assert ed2.handle.spec.panels[0].xlim == (0.75, 3.25)


def test_close_and_one_editor_at_a_time(tmp_path, headless_ui):
    ed = _editor(tmp_path).show()
    ed.handle.close()                                     # the figure closed: the editor ends
    assert ed.closed and ES._OPEN is None
    a = _editor(tmp_path).show()
    b = _editor(tmp_path).show()
    assert a.closed and not b.closed and ES._OPEN is b
    b.close()
    assert b.handle is None and b.dialog is None
    assert b.dialog_callback({"volnum": 2.0}) is None     # a closed editor ignores its dialog


def test_two_stimfiles_and_duplicate_names(tmp_path, headless_ui):
    p1 = write_tiny(tmp_path / "a_stim01.mat")
    os.makedirs(tmp_path / "other")
    p2 = write_tiny(tmp_path / "other" / "a_stim01.mat", volnum=9.0)
    p3 = write_tiny(tmp_path / "b_stim02.mat")
    ed = edit_stimfile([p1, p2, p3], show=False).show()
    assert ed.short == ["a_stim01", "a_stim01", "b_stim02"]
    ed.dialog_callback({"stimFilename": "b_stim02", "volnum": 1.0})
    assert ed.index == 2
    ed.dialog_callback({"stimFilename": "a_stim01", "volnum": 1.0})
    assert ed.index == 0                                  # the first of that name (MATLAB errors)


def test_load_failures(tmp_path, headless_ui):
    assert edit_stimfile([str(tmp_path / "missing")], show=False) is None
    assert "(editStimfile) Could not find stimfile: %s.mat" % (tmp_path / "missing") \
        in headless_ui.messages
    assert headless_ui.messages[-1] == "(editStimfile) Unable to load all stimfiles"
    savemat(str(tmp_path / "ev.mat"), {"mylog": MatStruct(x=1.0)})
    assert edit_stimfile([str(tmp_path / "ev.mat")], show=False) is None
    assert "(editStimfile) Stimfile %s is missing myscreen variable" % (tmp_path / "ev.mat") \
        in headless_ui.messages
    assert edit_stimfile([], show=False) is None
    assert headless_ui.messages[-1] == "(editStimfile) No stimfiles to load"
    assert edit_stimfile(MatStruct(a=1.0), show=False) is None
    assert headless_ui.messages[-1].startswith("(editStimfile) Structure passed in is not")
    # carFilename of another length: dropped after the message
    p = write_tiny(tmp_path / "s.mat")
    ed = edit_stimfile(p, car_filename=["a.car", "b.car"], show=False)
    assert ed.car_filenames is None and "(editStimfile) Length of carFilename list does not " \
        "match length of stimFilename" in headless_ui.messages


def test_without_trace_names(tmp_path):
    p = str(tmp_path / "nonames.mat")
    ms = tiny_myscreen()
    del ms.traceNames
    savemat(p, {"myscreen": ms, "task": tiny_task()})
    ed = edit_stimfile(p, show=False)
    seg = ed.spec().panels[1]
    assert seg.traces == [] and seg.ylim == (0.0, 1.0)   # (MATLAB errors)


def test_segment_numbers_when_the_time_vector_is_longer(tmp_path, headless_ui):
    """editStimfile.m:385 takes a segment number's time from the trace,
    extra.time(find(trace == 1)), whenever as many ticks are 1 as events have data 1 -- also
    when the time vector is longer than the trace (a spoofed event's NaN tick past
    myscreen.tick grows it, makeTraces.m:80). Here tick 1 holds two events (10 and 10.05 s: the
    time axis starts at the second), the segment trace is 1 at tick 4 only (12.6 s): MATLAB's
    number sits at 2.55 s; the events' times (:388) would put it at 2.6."""
    pad = lambda v: np.array([v], dtype=float)            # noqa: E731
    nan = float("nan")
    ms = MatStruct(tick=6.0, time=10.0, endtimeSecs=15.0, framesPerSecond=60.0, volnum=2.0,
                   starttime="02-Jan-2026 10:00:00", endtime="02-Jan-2026 10:07:55",
                   traceNames=mlab.cell_row(["volume", "other", "segment", "x"]),
                   events=MatStruct(n=6.0, tracenum=pad([1, 3, 2, 1, 2, 3]),
                                    data=pad([1, 0, 3, 1, 1, 1]),
                                    ticknum=pad([1, 1, 3, 4, 4, nan]),
                                    volnum=pad([0, 0, 0, 1, 1, 2]),
                                    time=pad([10.0, 10.05, 11.0, 12.5, 12.6, 15.5]),
                                    force=pad([1, 0, 0, 1, 1, 0])))
    p = str(tmp_path / "spoofed.mat")
    savemat(p, {"myscreen": ms, "task": tiny_task()})
    ed = edit_stimfile(p, show=False)
    made = ed.stimfile[0].myscreen
    assert made.traces.shape == (3, 6) and made.time.size == 4 + 174   # (tick 178)
    np.testing.assert_array_equal(made.traces[1], [0, 0, 3, 1, 3, 3])
    seg = ed.spec().panels[1]
    assert [t.text for t in seg.texts] == ["1"]
    assert seg.texts[0].x == pytest.approx(2.55, abs=1e-12)
    assert seg.traces[0].x.size == 6                       # (drawn to the trace's length)


# ==============================================================================================
# Export and Save (copies in tmp_path)
# ==============================================================================================
def test_export(tmp_path, headless_ui):
    ed = _editor(tmp_path).show()
    sf = ed.export()                                      # no GUI: no file named, memory only
    assert ES.workspace["stimfile"] is sf
    assert sf.filename == str(tmp_path / "tiny_stim01.mat")
    assert sf.myscreen.traces.shape == (2, 6)
    assert "(editStimfile) Exporting to variable: stimfile" in headless_ui.messages
    assert headless_ui.calls_to("put_file")
    out = tmp_path / "exported"
    ed.export(out)
    back = loadmat(str(out) + ".mat")
    assert list(back) == ["stimfile"] and back["stimfile"].filename == sf.filename
    ed.volnum = 1.0
    ed.delete_volume()
    assert sf.myscreen.volnum == 2.0                      # the exported copy does not change


def test_save_asks_and_keeps_the_rest(tmp_path, headless_ui):
    ed = _editor(tmp_path).show()
    path = str(tmp_path / "tiny_stim01.mat")
    before = open(path, "rb").read()
    ed.volnum = 2.0
    ed.delete_volume()
    assert ed.save() is None                              # no GUI: No, the default
    q = headless_ui.calls_to("ask_question")[-1]
    assert q.args[1] == ["Yes", "No"] and q.args[2] == "No"
    assert q.args[0].startswith("(editStimfile) Make backup of original and save this version "
                                "as tiny_stim01")
    assert path in q.args[0] and "tiny_stim01_backup_" in q.args[0]
    assert open(path, "rb").read() == before
    now = dt.datetime(2026, 11, 29, 12, 34, 56)
    os.chmod(path, 0o640)
    out = ed.save(confirm=True, now=now)
    backup = str(tmp_path / "tiny_stim01_backup_2026_11_29_12_34_56.mat")
    assert out == {"path": path, "backup": backup}
    assert os.stat(path).st_mode & 0o777 == 0o640         # the original's permissions
    assert not [f for f in os.listdir(tmp_path) if f.startswith(".")]   # no temporary left
    assert open(backup, "rb").read() == before            # the original, renamed
    saved = loadmat(path)
    assert list(saved) == ["myscreen", "task", "stimulus"]
    ms = saved["myscreen"]
    assert ms.volnum == 1.0 and ms.events.n == 3
    np.testing.assert_array_equal(ms.events.tracenum, [[1, 2, 2]])
    np.testing.assert_array_equal(ms.events.volnum, [[0, 0, 0]])
    assert ms.time == 10.0 and "traces" not in ms        # only events and volnum changed
    orig = loadmat(backup)["myscreen"]
    assert [k for k in ms.keys()] == [k for k in orig.keys()]
    for k in orig.keys():
        if k not in ("events", "volnum"):
            assert not __import__("mrpytools.io.matfile", fromlist=["x"]).mat_diff(
                orig[k], ms[k]), k
    assert "(editStimfile) Making backup of tiny_stim01.mat to " \
           "tiny_stim01_backup_2026_11_29_12_34_56.mat" in headless_ui.messages
    assert headless_ui.messages[-1] == "(editStimfile) Saving %s" % path
    # the same second again: a new backup name, the first backup kept
    out2 = ed.save(confirm=True, now=now)
    assert out2["backup"].endswith("tiny_stim01_backup_2026_11_29_12_34_56_2.mat")
    assert open(backup, "rb").read() == before


def test_save_matlab_writes_the_made_struct(tmp_path):
    ed = _editor(tmp_path, matlab=True).show()
    ed.volnum = 2.0
    ed.delete_volume()
    ed.save(confirm=True, now=dt.datetime(2026, 1, 2, 3, 4, 5))
    ms = loadmat(str(tmp_path / "tiny_stim01.mat"))["myscreen"]
    np.testing.assert_allclose(ms.time, [[0, 0.5, 1, 2.6, 1.25, 5]], atol=1e-12)
    np.testing.assert_array_equal(ms.traces, [[1, 0, 0, 0, 0, 0], [0, 0, 3, 1, 1, 1]])
    assert list(ms.keys())[-1] == "traces" and ms.volnum == 1.0


def test_save_says_when_the_file_changed(tmp_path, headless_ui):
    ed = _editor(tmp_path).show()
    write_tiny(tmp_path / "tiny_stim01.mat", volnum=5.0)  # someone else saved meanwhile
    ed.save()
    assert "changed on disk after Edit Stimfile read it" in \
        headless_ui.calls_to("ask_question")[-1].args[0]


def test_save_without_the_original(tmp_path, headless_ui):
    ed = _editor(tmp_path).show()
    os.remove(tmp_path / "tiny_stim01.mat")
    out = ed.save(confirm=True)
    assert out["backup"] is None and os.path.isfile(out["path"])
    assert "(editStimfile) Could not find original %s to make backup of" % out["path"] \
        in headless_ui.messages


def test_save_backup_is_a_link_made_before_the_replace(tmp_path, headless_ui, monkeypatch):
    """The backup is a hard link to the original, made under a name no file has (os.link fails
    on an existing name); the new file then replaces the stimfile (os.replace): the stimfile has
    its name all along. A backup name taken meanwhile gets the next number."""
    ed = _editor(tmp_path).show()
    path = str(tmp_path / "tiny_stim01.mat")
    before = open(path, "rb").read()
    inode = os.stat(path).st_ino
    now = dt.datetime(2026, 11, 29, 1, 2, 3)
    stem = str(tmp_path / "tiny_stim01_backup_2026_11_29_01_02_03")
    taken = []
    link = os.link

    def link_after_a_race(src, dst):                    # the first name appears just before
        if not taken:
            taken.append(dst)
            with open(dst, "wb") as fh:
                fh.write(b"someone else's")
        return link(src, dst)

    monkeypatch.setattr(os, "link", link_after_a_race)
    ed.volnum = 2.0
    ed.delete_volume()
    out = ed.save(confirm=True, now=now)
    assert taken == [stem + ".mat"] and open(stem + ".mat", "rb").read() == b"someone else's"
    assert out["backup"] == stem + "_2.mat"
    st = os.stat(out["backup"])
    assert st.st_ino == inode and st.st_nlink == 1        # the original's own file
    assert open(out["backup"], "rb").read() == before
    assert os.stat(path).st_ino != inode and loadmat(path)["myscreen"].volnum == 1.0
    assert "(editStimfile) Making backup of tiny_stim01.mat to " \
           "tiny_stim01_backup_2026_11_29_01_02_03_2.mat" in headless_ui.messages


def test_save_where_hard_links_fail_copies_exclusively(tmp_path, monkeypatch):
    """Without hard links (EPERM, ENOTSUP: some network and cloud file systems) the backup is a
    copy into a file opened exclusively ('xb'): the bytes, the original's permissions and times
    (shutil.copystat); an existing name is skipped as with a link."""
    ed = _editor(tmp_path).show()
    path = str(tmp_path / "tiny_stim01.mat")
    os.chmod(path, 0o640)
    os.utime(path, (1_000_000_000, 1_000_000_000))
    before = open(path, "rb").read()

    def no_links(src, dst):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(os, "link", no_links)
    now = dt.datetime(2026, 11, 29, 1, 2, 3)
    first = tmp_path / "tiny_stim01_backup_2026_11_29_01_02_03.mat"
    ed.volnum = 2.0
    ed.delete_volume()
    out = ed.save(confirm=True, now=now)
    assert out["backup"] == str(first)
    assert open(first, "rb").read() == before
    assert os.stat(first).st_mode & 0o777 == 0o640 and os.stat(first).st_mtime == 1_000_000_000
    out2 = ed.save(confirm=True, now=now)                 # the same second: '_2', copied
    assert out2["backup"].endswith("_2.mat") and open(first, "rb").read() == before
    assert not [f for f in os.listdir(tmp_path) if f.startswith(".")]


def test_save_failures_leave_the_stimfile_as_it_was(tmp_path, headless_ui, monkeypatch):
    """A failure anywhere in Save leaves the stimfile under its name with its bytes, no backup
    and no temporary file: the final os.replace failing (the backup just made is removed: the
    original still has its name), and the splice refusing the file (here: it changed on disk
    into one whose myscreen is a struct array) before a backup is made. The edit stays shown,
    so Save can be tried again."""
    ed = _editor(tmp_path).show()
    path = str(tmp_path / "tiny_stim01.mat")
    before = open(path, "rb").read()
    ed.volnum = 2.0
    ed.delete_volume()
    replace = os.replace

    def failing_replace(src, dst):
        if os.path.abspath(dst) == os.path.abspath(path):
            raise OSError(5, "Input/output error")
        return replace(src, dst)

    with monkeypatch.context() as m:
        m.setattr(os, "replace", failing_replace)
        with pytest.raises(OSError, match="Input/output error"):
            ed.save(confirm=True, now=dt.datetime(2026, 11, 29, 1, 2, 3))
    assert sorted(os.listdir(tmp_path)) == ["tiny_stim01.mat"]
    assert open(path, "rb").read() == before
    assert ed.stimfile[0].myscreen.volnum == 1.0          # the edit is still there
    from mrpytools.io.matfile import MatFileError, MatStructArray
    savemat(path, {"myscreen": MatStructArray([tiny_myscreen(), tiny_myscreen()],
                                              None, (1, 2))}, compress=False)
    changed = open(path, "rb").read()
    with pytest.raises(MatFileError, match="struct array"):
        ed.save(confirm=True)
    assert sorted(os.listdir(tmp_path)) == ["tiny_stim01.mat"]
    assert open(path, "rb").read() == changed
    savemat(path, {"myscreen": tiny_myscreen()}, compress=False)
    out = ed.save(confirm=True)                           # and once the file is a stimfile again
    assert loadmat(path)["myscreen"].volnum == 1.0 and os.path.isfile(out["backup"])


def test_drop_backup_keeps_a_lone_original(tmp_path):
    """_drop_backup removes a backup only when the stimfile still holds the original: never
    the last copy of it."""
    a, b = tmp_path / "a.mat", tmp_path / "b.mat"
    a.write_bytes(b"original")
    os.link(a, b)
    ES._drop_backup(str(a), str(b), True)                 # a link of the untouched original
    assert not b.exists() and a.read_bytes() == b"original"
    b.write_bytes(b"original")
    ES._drop_backup(str(a), str(b), False)                # an identical copy
    assert not b.exists()
    b.write_bytes(b"original")
    a.write_bytes(b"new")                                 # the stimfile already replaced
    ES._drop_backup(str(a), str(b), False)
    assert b.read_bytes() == b"original"
    os.remove(a)                                          # the stimfile gone
    ES._drop_backup(str(a), str(b), True)
    assert b.read_bytes() == b"original"


# ==============================================================================================
# a stimfile whose myscreen makeTraces made before (myscreen.makeTraces = 1, or MATLAB's Save)
# ==============================================================================================
def made_source():
    """Eight ticks from 10 s to 17 s: volume 1 at tick 1 (10 s), trace 2 = 3 from tick 3
    (11 s), volume 2 alone at tick 5 (12.5 s), trace 2 = 1 from tick 6 (13.4 s); the ticks 7
    and 8 after the last event. makeTraces from the start time 10 (worked out by hand): the ramp
    10:7/6:17 over ticks 2-8, then 10:0.5:11 over 1-3, 11:0.75:12.5 over 3-5, 12.5:0.9:13.4
    over 5-6; minus 10: [0 .5 1 1.75 2.5 3.4 5.8333 7]."""
    pad = lambda v: np.array([v + [0.0]], dtype=float)    # noqa: E731
    return MatStruct(tick=8.0, time=10.0, endtimeSecs=17.0, framesPerSecond=60.0, volnum=2.0,
                     starttime="02-Jan-2026 10:00:00", endtime="02-Jan-2026 10:07:55",
                     traceNames=mlab.cell_row(["volume", "other", "segment"]),
                     events=MatStruct(n=4.0, tracenum=pad([1, 2, 1, 2]),
                                      data=pad([1, 3, 1, 1]), ticknum=pad([1, 3, 5, 6]),
                                      volnum=pad([0, 0, 1, 1]),
                                      time=pad([10.0, 11.0, 12.5, 13.4]),
                                      force=np.array([[1.0, 0, 1, 0]])))


MADE_TIME = [0, 0.5, 1, 1.75, 2.5, 3.4, 35 / 6, 7]
#: deleting volume 2, from the start time: 11:0.8:13.4 over ticks 3-6; ticks 7-8 as before
DELETED_TIME = [0, 0.5, 1, 1.8, 2.6, 3.4, 35 / 6, 7]
#: MATLAB: makeTraces on the made vector starts its ramp at 0 -- tick 7 gets 17*5/6 - 10
MATLAB_TICK7 = 17 * 5 / 6 - 10


def write_made(path, traces=True):
    """The stimfile as mgl saves it with myscreen.makeTraces = 1 (endScreen.m:56-57): myscreen
    made -- its time the tick-time vector, its traces, its events cut to n."""
    made = make_traces(made_source())
    if not traces:
        made.rmfield("traces")
    savemat(str(path), {"myscreen": made, "task": tiny_task()}, compress=False)
    return str(path)


def test_file_tick_times():
    """The tick times of a made myscreen: its vector plus the time of tick 1 (from the last
    event); None for the start time mgl saves and for a vector that disagrees with the events."""
    made = make_traces(made_source())
    np.testing.assert_allclose(made.time, [MADE_TIME], atol=1e-12)
    t = ES.file_tick_times(made)
    np.testing.assert_allclose(t, 10 + np.array(MADE_TIME), atol=1e-12)
    assert ES.file_tick_times(made_source()) is None      # a start time
    bad = made.copy(deep=False)
    bad.time = np.linspace(0, 7, 8).reshape(1, -1)        # not makeTraces' times of these events
    assert ES.file_tick_times(bad) is None
    short = made.copy(deep=False)
    short.time = np.asarray(made.time)[:, :5]             # the last event's tick past its end
    assert ES.file_tick_times(short) is None
    # makeTraces again over these tick times gives the file's own vector back
    again = make_traces(made, tick_times=t)
    np.testing.assert_allclose(again.time, made.time, atol=1e-12)
    np.testing.assert_array_equal(again.traces, made.traces)


@pytest.mark.parametrize("matlab", [False, True])
def test_a_made_stimfile_loaded_edited_and_saved(tmp_path, headless_ui, matlab):
    """A stimfile whose myscreen makeTraces made before (time a tick-time vector, traces). At
    loading, MATLAB runs makeTraces on that vector, whose ramp then starts at 0 (makeTraces.m:33):
    the ticks after the last event get wrong times (tick 7: 4.17 s for 5.83); the port uses the
    file's tick times. Delete volume 2 makes the times between its neighbours again (11:0.8:13.4)
    and the traces from the edited events; Save writes those traces and times with the events
    and volnum -- not the stale traces that still hold the deleted pulse, which MATLAB's
    getStimvol (getStimvolFromTraces) and getTaskParameters (tracesAll) read. matlab=True: the
    times MATLAB's makeTraces gives, saved with its whole made struct."""
    path = write_made(tmp_path / "made_stim01.mat")
    ed = edit_stimfile(path, show=False, matlab=matlab)
    ms = ed.stimfile[0].myscreen
    want = list(MADE_TIME)
    if matlab:
        want[6] = MATLAB_TICK7
        assert ed.tick_times == [None]
    np.testing.assert_allclose(ms.time, [want], atol=1e-12)
    ed.volnum = 2.0
    assert ed.delete_volume()
    want = list(DELETED_TIME)
    if matlab:
        want[6] = MATLAB_TICK7
    ms = ed.stimfile[0].myscreen
    np.testing.assert_allclose(ms.time, [want], atol=1e-12)
    np.testing.assert_array_equal(ms.traces, [[1, 0, 0, 0, 0, 0, 0, 0],
                                              [0, 0, 3, 3, 3, 1, 1, 1]])
    fields = ed.saved_fields()
    assert set(fields) == {"events", "volnum", "traces", "time"}
    out = ed.save(confirm=True, now=dt.datetime(2026, 11, 29, 1, 2, 3))
    saved = loadmat(path)["myscreen"]
    orig = loadmat(out["backup"])["myscreen"]
    assert int(orig.traces[0].sum()) == 2                 # the file: two volume pulses
    assert int(saved.traces[0].sum()) == 1 and saved.volnum == 1.0     # one volume, as events
    np.testing.assert_array_equal(saved.traces, ms.traces)
    np.testing.assert_allclose(saved.time, [want], atol=1e-12)
    assert saved.events.n == 3 and list(saved.keys()) == list(orig.keys())
    for k in orig.keys():
        if k not in ("events", "volnum", "traces", "time"):
            assert not __import__("mrpytools.io.matfile", fromlist=["x"]).mat_diff(
                orig[k], saved[k]), k
    # read again: the saved times and traces are what the port shows
    again = edit_stimfile(path, show=False, matlab=matlab).stimfile[0].myscreen
    np.testing.assert_array_equal(again.traces, saved.traces)
    if not matlab:
        np.testing.assert_allclose(again.time, saved.time, atol=1e-12)
        # the same as a recording without the spurious pulse, from the start time
        src = made_source()
        src.events = delete_event(make_traces(src).events, 3)
        src.volnum = 1.0
        fresh = make_traces(src)
        np.testing.assert_array_equal(saved.traces, fresh.traces)
        np.testing.assert_allclose(saved.time, fresh.time, atol=1e-12)


def test_saved_traces_follow_the_events_whatever_the_time(tmp_path):
    """A stimfile with traces but its time the start time (one number): Save writes the traces
    made again and leaves the start time; one with a tick-time vector but no traces: Save writes
    the times made again and adds no traces; one whose vector disagrees with its events: the
    vector stays as it is (MATLAB's makeTraces is run on it for the figure), the traces are
    written."""
    p = str(tmp_path / "t1.mat")
    ms = tiny_myscreen()
    ms.traces = make_traces(tiny_myscreen()).traces           # 2 x 6, volume pulses at 1 and 4
    savemat(p, {"myscreen": ms, "task": tiny_task()}, compress=False)
    ed = edit_stimfile(p, show=False)
    ed.volnum = 2.0
    ed.delete_volume()
    assert set(ed.saved_fields()) == {"events", "volnum", "traces"}
    ed.save(confirm=True, now=dt.datetime(2026, 1, 1))
    saved = loadmat(p)["myscreen"]
    assert saved.time == 10.0
    np.testing.assert_array_equal(saved.traces, [[1, 0, 0, 0, 0, 0], [0, 0, 3, 1, 1, 1]])
    p2 = write_made(tmp_path / "t2.mat", traces=False)
    ed = edit_stimfile(p2, show=False)
    ed.volnum = 2.0
    ed.delete_volume()
    assert set(ed.saved_fields()) == {"events", "volnum", "time"}
    ed.save(confirm=True, now=dt.datetime(2026, 1, 1))
    saved = loadmat(p2)["myscreen"]
    assert "traces" not in saved
    np.testing.assert_allclose(saved.time, [DELETED_TIME], atol=1e-12)
    p3 = str(tmp_path / "t3.mat")
    made = make_traces(made_source())
    made.time = np.linspace(0, 7, 8).reshape(1, -1)
    savemat(p3, {"myscreen": made, "task": tiny_task()}, compress=False)
    ed = edit_stimfile(p3, show=False)
    assert ed.tick_times == [None]
    ed.volnum = 2.0
    ed.delete_volume()
    assert set(ed.saved_fields()) == {"events", "volnum", "traces"}


# ==============================================================================================
# loading and showing
# ==============================================================================================
def test_load_reports_a_file_it_cannot_read(tmp_path, headless_ui):
    """A damaged or a v7.3 (HDF5) stimfile: MATLAB's load errors; here a message and nothing
    shown."""
    bad = tmp_path / "bad.mat"
    bad.write_bytes(b"not a MAT file at all")
    assert edit_stimfile([str(bad)], show=False) is None
    assert any(m.startswith("(editStimfile) Could not read stimfile %s: " % bad)
               for m in headless_ui.messages)
    h5 = tmp_path / "v73.mat"
    h5.write_bytes(b"MATLAB 7.3 MAT-file, Platform: MACI64".ljust(128, b" "))
    assert edit_stimfile([str(h5)], show=False) is None
    assert "MAT v7.3 (HDF5) files are not supported" in headless_ui.messages[-2]
    assert headless_ui.messages[-1] == "(editStimfile) Unable to load all stimfiles"
    good = write_tiny(tmp_path / "good.mat")
    trunc = tmp_path / "trunc.mat"
    trunc.write_bytes(open(good, "rb").read()[:300])
    assert edit_stimfile([str(trunc)], show=False) is None


def test_show_twice_keeps_one_working_editor(tmp_path, headless_ui):
    """show() on an editor already shown draws it again (MATLAB has one editor); it neither
    closes the editor nor leaves a figure behind. A closed editor shown again works anew."""
    ed = _editor(tmp_path)
    ed.show()
    h = ed.handle
    ed.show()
    assert not ed.closed and ed.handle is h and not h.closed and ES._OPEN is ed
    ed.dialog_callback({"stimFilename": "tiny_stim01", "volnum": 2.0})
    assert ed.volnum == 2.0
    np.testing.assert_allclose(ed.handle.spec.panels[0].traces[1].x, [2.5, 2.5])
    ed.close()
    assert ed.closed and h.closed
    ed.show()
    assert not ed.closed and ed.handle is not None and not ed.handle.closed
    ed.dialog_callback({"stimFilename": "tiny_stim01", "volnum": 1.0})
    assert ed.volnum == 1.0
    # a figure shown in the window again (here: drawn anew while the old one is open) replaces
    # the old one, whose going does not end the editor
    old = ed.handle
    ed._show_figure(ed.spec())
    assert old.closed and not ed.closed and not ed.handle.closed
    ed.handle.close()                                     # the window closed: the editor ends
    assert ed.closed and ES._OPEN is None


def test_buttons_report_errors(tmp_path, headless_ui, monkeypatch):
    ed = _editor(tmp_path).show()
    rows = {r[0]: r for r in ed.params_info()}
    press = rows["remove"][rows["remove"].index("callback") + 1]
    monkeypatch.setattr(ed, "delete_volume", lambda: 1 / 0)
    press2 = ed._button(ed.delete_volume)
    assert press2() == 1 and headless_ui.errors
    headless_ui.errors.clear()
    assert press() == 1                                   # the real one works


# ==============================================================================================
# the view: getFilenamesFromView, fidFilename, the menu command
# ==============================================================================================
@pytest.fixture
def stim_session(tmp_path, monkeypatch):
    from tests._session_factory import make_session
    from mrpytools.core.view import view_set
    rng = np.random.default_rng(0)
    v = make_session(str(tmp_path), [rng.normal(size=(4, 4, 2, 6)) for _ in range(3)],
                     monkeypatch=monkeypatch)
    etc = tmp_path / "Etc"
    etc.mkdir(exist_ok=True)
    write_tiny(etc / "s1.mat")
    write_tiny(etc / "s2.mat", volnum=7.0)
    view_set(v, "auxParam", "stimFileName", "s1.mat", 1, 1)
    view_set(v, "auxParam", "stimFileName", "s2.mat", 2, 1)
    return v, tmp_path


def test_from_the_view(stim_session, headless_ui):
    from mrpytools.core.view import view_get
    v, root = stim_session
    ed = edit_stimfile(v, show=False)
    assert ed.stim_filenames == [str(root / "Etc" / "s1.mat")] and ed.car_filenames is None
    ed = edit_stimfile(v, group="Raw", show=False)
    assert ed.short == ["s1", "s2"]                       # scan 3 has none
    ed = edit_stimfile(v, scan_num=2, group_num="Raw", show=False)
    assert ed.short == ["s2"]
    assert (view_get(v, "curGroup"), view_get(v, "curScan")) == (1, 1)   # the view untouched
    assert edit_stimfile(v, group="NoSuchGroup", show=False) is None
    assert headless_ui.messages[-1] == "(editStimfile) Could not find group NoSuchGroup"
    assert edit_stimfile(v, scan_num=3, show=False) is None
    assert headless_ui.messages[-1] == "(editStimfile) No stimfiles to load"


def test_menu_command(stim_session, headless_ui):
    from mrpytools.core.view import view_set
    from mrpytools.plugins.registry import entry_enabled, menu_entry, resolve
    v, root = stim_session
    entry = menu_entry("editStimfileMenuItem")
    assert entry.path == "/Edit/Scan/Edit Stimfile" and entry.concurrent and entry.enable_if is None
    assert entry_enabled("editStimfileMenuItem", v)
    ed = resolve(entry.run)(v)
    assert isinstance(ed, EditStimfile) and ed.handle is not None and entry.done(ed) is None
    view_set(v, "curScan", 3)
    msg = edit_stimfile_command(v)
    assert msg == "(editStimfile) No stimfiles to load" and entry.done(msg) == msg


def test_fid_filename_and_car_discovery(stim_session):
    from mrpytools.core.view import view_get, view_set
    v, root = stim_session
    assert view_get(v, "fidFilename", 1) == []
    view_set(v, "auxParam", "fidFilename", "run01.fid", 1, 1)
    view_set(v, "auxParam", "fidFilename", "run02.fid", 2, 1)
    assert view_get(v, "fidFilename", 1) == [str(root / "Pre" / "run01.fid")]
    os.makedirs(root / "Pre" / "run01.fid")
    for name in ("b.CAR", "a.car", "procpar"):
        (root / "Pre" / "run01.fid" / name).write_bytes(b"")
    stim, cars = ES.filenames_from_view(v, 1, 1)
    assert cars == [str(root / "Pre" / "run01.fid" / "b.CAR")]   # the last in the listing
    stim, cars = ES.filenames_from_view(v, 2, 1)
    assert cars == [""]                                   # no fid directory: ''


# ==============================================================================================
# car files (synthetic: the same generator as validation/editstimfile_check.m)
# ==============================================================================================
def write_car(path, ns=3000, nch=17):
    """A version-2 car file of ``nch`` channels and ``ns`` samples, integer formulas only (the
    check script writes the same bytes): 5 ms acquisition pulses every 1.5 s from 2 s (1 kHz
    bits), cardio and respiration sawtooths, a 3-sample trigger pulse every 150 samples from
    sample 201 on channel 14, presses on the button channels 4 and 5."""
    k = np.arange(ns)
    raw = np.zeros((nch, ns), dtype=np.int64)
    ms = 10 * k[:, None] + np.arange(10)[None, :]
    bits = (((ms - 2000) >= 0) & (((ms - 2000) % 1500) < 5)).astype(np.int64)
    raw[0] = 0x8000 | ((nch - 1) << 10) | (bits << np.arange(10)).sum(axis=1)
    raw[1] = np.mod(k * 37, 2001) - 1000
    raw[2] = np.mod(k * 11, 801) - 400
    for c in range(1, nch - 2):
        raw[2 + c] = c * 10
    for c, values in ((14, np.where(((k - 200) >= 0) & (((k - 200) % 150) < 3), 3000, 0)),
                      (4, np.where((k >= 500) & (k <= 520), 2000, 0)),
                      (5, np.where((k >= 900) & (k <= 905), 1500, 0))):
        if 2 + c < nch:
            raw[2 + c] = values
    with open(path, "wb") as fh:
        fh.write(np.mod(raw, 65536).astype(">u2").T.tobytes())


#: The procpar of write_fid, consistent with write_car's 19 acquisition pulses: one slice, a
#: one-shot EPI petable (epi64alt1k: one pulse per volume), 2 steady-state volumes and 17 image
#: entries -- a reference (0) and 16 images: 2 + 17 = 19 volumes of one pulse.
PROCPAR = ("pss 1 1 1e+18 -1e+18 0 2 1 8 1 64\n1 0\n0\n"
           "ss 7 1 32767 -32768 1 2 1 0 1 64\n1 2\n0\n"
           "image 7 1 32767 -32768 1 2 1 0 1 64\n17 0" + " 1" * 16 + "\n0\n"
           "petable 2 2 1 0 0 2 1 0 1 64\n1 \"epi64alt1k\"\n0\n"
           "numshots 7 1 32767 -32768 1 2 1 0 1 64\n1 1\n0\n")
#: A procpar that does not fit write_car's pulses: 3 slices of a 4-shot petable (epi64alt4k) is
#: 12 pulses per volume, and ss + numel(image) = 11 volumes would need 132; with 19 pulses
#: MATLAB's editStimfile errors drawing the acquisition row (editStimfile.m:429,
#: acqTriggers((3-1)*12+1) = acqTriggers(25) of 19: 'Index exceeds the number of array
#: elements'). For the readers' test (several values a field) and the port's guard.
PROCPAR_12_PER_VOLUME = (
    "pss 1 1 1e+18 -1e+18 0 2 1 8 1 64\n3 -1.5 0 1.5\n0\n"
    "ss 7 1 32767 -32768 1 2 1 0 1 64\n1 2\n0\n"
    "image 7 1 32767 -32768 1 2 1 0 1 64\n9 0 1 1 1 1 1 1 1 1\n0\n"
    "petable 2 2 1 0 0 2 1 0 1 64\n1 \"epi64alt4k\"\n0\n"
    "numshots 7 1 32767 -32768 1 2 1 0 1 64\n1 1\n0\n")


def write_fid(fid, procpar=PROCPAR):
    os.makedirs(fid, exist_ok=True)
    write_car(os.path.join(fid, "run01.car"))
    with open(os.path.join(fid, "procpar"), "w") as fh:
        fh.write(procpar)
    for name, pat in (("acq", [0x01, 0x10]), ("cardio", [0x11, 0x01]), ("respir", [0x01, 0x00])):
        with open(os.path.join(fid, f"{name}.peak.bit"), "wb") as fh:
            fh.write(bytes(pat * 50))


def test_readers(tmp_path, headless_ui):
    from mrpytools.io.varian import readbit, readcar, readprocpar
    fid = str(tmp_path / "run01.fid")
    write_fid(fid, PROCPAR_12_PER_VOLUME)
    car = readcar(os.path.join(fid, "run01"))             # '.car' added
    assert (car.carVersion, car.numChannels) == (2.0, 17.0)
    assert car.channels.shape == (14, 3000) and car.acq.shape == (1, 30000)
    assert car.cardio[0, :3].tolist() == [-1000, -963, -926]
    assert np.flatnonzero(car.acq[0])[:6].tolist() == [2000, 2001, 2002, 2003, 2004, 3500]
    assert car.filename == os.path.join(fid, "run01")
    pp = readprocpar(str(tmp_path / "run01"))             # '.fid' added
    assert pp.ss == 2.0 and pp.pss.tolist() == [[-1.5, 0, 1.5]] and pp.petable == ["epi64alt4k"]
    assert pp.numshots == 4.0                             # from the petable's name
    assert (pp.accfactor, pp.tSenseAccfactor, pp.navecho, pp.navechoes) == (1.0, 1.0, 1.0, 4.0)
    write_fid(fid)                                        # the procpar the car tests use
    pp = readprocpar(str(tmp_path / "run01"))
    assert np.ravel(pp.pss).tolist() == [0.0] and pp.petable == ["epi64alt1k"]
    assert pp.numshots == 1.0 and np.ravel(pp.image).tolist() == [0.0] + [1.0] * 16
    assert readprocpar(str(tmp_path / "none")) is None
    assert "(readprocpar) ERROR: Could not open %s/none.fid/procpar" % tmp_path \
        in headless_ui.messages
    bit = readbit(fid, 0)
    assert bit.cardio.shape == (800, 1) and bit.cardio[:9, 0].tolist() == [1, 0, 0, 0, 1, 0,
                                                                            0, 0, 1]
    assert readbit(str(tmp_path / "nothing"), 0) is None
    # version 1: 4 acq bits and two 12-bit values scaled to +-5 (MATLAB subtracts 0xFFF)
    v1 = tmp_path / "v1.car"
    v1.write_bytes(np.array([(3 << 28) | (0x800 << 16) | 0x7FF], dtype=">u4").tobytes())
    c1 = readcar(str(v1))
    assert c1.carVersion == 1.0 and c1.acq.tolist() == [[3.0]] and "channels" not in c1
    assert c1.cardio[0, 0] == pytest.approx(5 * (0x800 - 0xFFF) / 0x7FF)
    assert c1.resp[0, 0] == pytest.approx(5.0)


def test_car_rows(tmp_path, headless_ui):
    fid = str(tmp_path / "run01.fid")
    write_fid(fid)
    p = write_tiny(tmp_path / "tiny.mat")
    ed = edit_stimfile([p], car_filename=[os.path.join(fid, "run01.car")], show=False)
    car = ed.car[0]
    tt = car.triggerTimes.ravel()
    assert tt.size == 38 and tt[0] == pytest.approx(0, abs=1e-12) and tt[2] == pytest.approx(1.5)
    assert car.acqTriggers.ravel()[:2] == pytest.approx([-0.01, 1.49])
    assert car.acqTriggerName == ["-2", "-1", "0"] + [str(k) for k in range(1, 17)]
    assert (car.acqTriggersPerVol, car.acqVols) == (1.0, 19.0)
    assert car.bit.heartrate == pytest.approx(60 * 150 / 5.2)
    assert ed.car_acq_dispstr == ["Acq (19, nVols=16.0 + ss=2 + nRef=1, nSlices=1, nShots=1)"]
    assert ed.car_cardio_dispstr == ["Cardio (heart rate: 1730.8 beats/min)"]
    assert ed.car_respir_dispstr == ["Respir (respiration rate: 576.9 breaths/min, 0.10 "
                                     "sec/breath)"]
    assert ed.car_trig_dispstr[0].startswith("run01.car nAcq: 38 (End: ")
    assert ed.car_trig_dispstr[0].endswith(") channel: 14")
    assert ed.extra[0]["minTime"] == pytest.approx(-2.0)  # widened by the car file's time
    spec = ed.spec()
    assert (spec.nrows, len(spec.panels)) == (7, 7)
    trig, acq, buttons, resp, cardio = spec.panels[2:]
    assert trig.ylim == (0.0, 6000.0) and [t.text for t in trig.texts] == ["1", "10", "20",
                                                                         "30", "38"]
    assert all(t.valign == "bottom" and t.y == 3000 for t in trig.texts)
    # unique([find(type<=0) first(find(type>0)):10:acqVols acqVols]) = [1 2 3 4 14 19] (:427):
    # acquisition pulses 1, 2, 3, 4, 14 and 19, named by acqTriggerName
    assert acq.ylim == (-0.1, 2.0) and [t.text for t in acq.texts] == ["-2", "-1", "0", "1",
                                                                       "11", "16"]
    np.testing.assert_allclose([t.x for t in acq.texts],
                               car.acqTriggers.ravel()[[0, 1, 2, 3, 13, 18]])
    assert buttons.title == "Button1: 4 Button2: 5" and len(buttons.traces) == 2
    assert cardio.xlabel == "Time (sec)" and resp.traces[0].color == (0.0, 0.0, 1.0)
    assert {p.xlim for p in spec.panels} == {ed.full_xlim()}
    assert ed.params_info()[1] == ["carFilename", "run01.car", "editable=0"]
    assert ed.defaults()["carFilename"] == "run01.car"
    assert "car" in ed.exported()


def test_car_procpar_that_does_not_fit_the_pulses(tmp_path, headless_ui):
    """A procpar of 12 pulses per volume (3 slices, 4 shots) with the car file's 19 pulses:
    acqVols = 19/12; MATLAB labels pulses 1 and 13 ('-2', '-1') and then errors at
    editStimfile.m:429 -- acqTriggers(25) of 19 ('Index exceeds the number of array elements.
    Index must not exceed 19.') -- so its figure stops there and the dialog never opens. The
    port writes the labels it can and draws the rest."""
    fid = str(tmp_path / "run01.fid")
    write_fid(fid, PROCPAR_12_PER_VOLUME)
    p = write_tiny(tmp_path / "tiny.mat")
    ed = edit_stimfile([p], car_filename=[os.path.join(fid, "run01.car")], show=False)
    car = ed.car[0]
    assert (car.acqTriggersPerVol, car.acqVols) == (12.0, pytest.approx(19 / 12))
    assert car.acqTriggerName == ["-2", "-1", "0", "1", "2", "3", "4", "5", "6", "7", "8"]
    assert ed.car_acq_dispstr == ["Acq (19, nVols=-1.4 + ss=2 + nRef=1, nSlices=3, nShots=4)"]
    acq = ed.spec().panels[3]
    assert [t.text for t in acq.texts] == ["-2", "-1"]
    np.testing.assert_allclose([t.x for t in acq.texts], car.acqTriggers.ravel()[[0, 12]])


def test_car_files_it_cannot_use(tmp_path, headless_ui):
    p = write_tiny(tmp_path / "tiny.mat")
    ed = edit_stimfile([p], car_filename=[str(tmp_path / "none.car")], show=False)
    assert ed.car_filenames is None and ed.spec().nrows == 2
    assert "(editStimfile) Could not find carfile: %s" % (tmp_path / "none.car") \
        in headless_ui.messages
    short = tmp_path / "short.car"
    write_car(str(short), nch=8)                          # fewer than 14 channels
    ed = edit_stimfile([p], car_filename=[str(short)], show=False)
    assert ed.car_filenames is None
    assert "has 5 channels: the trigger is channel 14" in headless_ui.messages[-1]


# ==============================================================================================
# the 7T session's stimfiles (read; edits on copies)
# ==============================================================================================
def _real_stimfile(er_session_dir, number):
    """The 7T event-related session's stimfile ``number``, the one Etc/*_stimNN.mat: its path."""
    return _example_data.find_one(os.path.join(er_session_dir, "Etc"), f"*_stim{number:02d}.mat")


def _stem(path):
    return os.path.splitext(os.path.basename(path))[0]


def test_real_stimfiles(er_session_dir, headless_ui, tmp_path):
    from mrpytools.core.mlr import open_session
    from mrpytools.core.view import new_view, view_get
    # the concatenation's first and last stimfiles (17 and 26): their names, and the first one's
    # start and end times as its myscreen holds them
    first_file, last_file = _real_stimfile(er_session_dir, 17), _real_stimfile(er_session_dir, 26)
    ms17 = loadmat(first_file, variable_names=["myscreen"])["myscreen"]
    open_session(er_session_dir)
    v = new_view()
    g = view_get(v, "groupNum", "Concatenation")
    ed = edit_stimfile(v, scan_num=1, group_num=g, show=False)
    assert ed.n == 10 and ed.short[0] == _stem(first_file) and ed.short[-1] == _stem(last_file)
    assert ed.dispstr[0] == (f"{_stem(first_file)} (evOriSF_2Ori_1SF_easy.m, fixStairInitTask.m) "
                             f"nVols: 168 ({ms17.starttime} -> {ms17.endtime}) tr=1.500")
    ms = ed.stimfile[0].myscreen
    assert ms.traces.shape == (13, 15986) and int(ms.traces[0].sum()) == 168
    # every event's tick has the time of the last event at that tick (makeTraces.m:70-80), on
    # an axis whose 0 is tick 1's last event -- 36 ms after the first event, which the red line
    # and the segment numbers' fallback times count from (a kept quirk)
    tk = ms.events.ticknum.ravel().astype(int)
    t_ev = ms.events.time.ravel()
    ticks, first_from_end = np.unique(tk[::-1], return_index=True)
    last = tk.size - 1 - first_from_end                   # the last event at each tick
    t0 = t_ev[np.flatnonzero(tk == 1)[-1]]
    assert t0 - t_ev[0] == pytest.approx(0.0362, abs=5e-4)
    np.testing.assert_allclose(ms.time.ravel()[ticks - 1], t_ev[last] - t0, rtol=0, atol=1e-9)
    assert ed.segment_trace_nums() == [1, 7, 11]          # 'segmentTime' matches too (MATLAB)
    e = ed.extra[0]
    assert e["triggerTimes"].size == 168 and e["triggerTimes"][1] == pytest.approx(1.5, abs=0.01)
    spec = ed.spec()
    assert [len(p.traces) for p in spec.panels] == [2, 3]
    assert [t.color for t in spec.panels[1].traces] == [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0),
                                                        (0.0, 0.0, 1.0)]


def test_real_stimfile_save_round_trip(er_session_dir, headless_ui, tmp_path):
    """Delete volume 50 of a copy of a real stimfile and save: the function handles of
    myscreen.eyetracker.callback survive (io/matsplice.py), every other variable keeps its bytes,
    and getTaskParameters gives every trial after volume 50 one volume earlier."""
    from mrpytools.analysis.stimvol import get_task_parameters
    from mrpytools.io.matsplice import top_level_elements
    from mrpytools.io.matfile import _Reader, _read_header
    src = _real_stimfile(er_session_dir, 17)
    path = str(tmp_path / os.path.basename(src))
    shutil.copyfile(src, path)
    ed = edit_stimfile(path, show=False).show()
    ed.volnum = 50.0
    assert ed.delete_volume()
    out = ed.save(confirm=True)
    new, info_new = loadmat(path, return_info=True)
    old, info_old = loadmat(out["backup"], return_info=True)
    assert info_new["n_opaque"] == info_old["n_opaque"] == 8
    buf_old, e, _ = _read_header(out["backup"])
    buf_new, _, _ = _read_header(path)
    el_old = top_level_elements(buf_old, _Reader(buf_old, e))
    el_new = top_level_elements(buf_new, _Reader(buf_new, e))
    for (a0, a1, _, na), (b0, b1, _, nb) in zip(el_old, el_new):
        assert na == nb
        if na != "myscreen":
            assert buf_old[a0:a1] == buf_new[b0:b1], na
    assert new["myscreen"].volnum == 167.0
    e_old = get_task_parameters(old["myscreen"], old["task"])[0][0]
    e_new = get_task_parameters(new["myscreen"], new["task"])[0][0]
    v_old = np.ravel(e_old.trialVolume)
    v_new = np.ravel(e_new.trialVolume)
    assert v_old.size == v_new.size
    np.testing.assert_array_equal(v_new[v_old < 50], v_old[v_old < 50])
    np.testing.assert_array_equal(v_new[v_old > 50], v_old[v_old > 50] - 1)
