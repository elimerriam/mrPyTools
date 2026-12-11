"""Compare Edit > Scan > Edit Stimfile with MATLAB: validation/editstimfile_check.m (suite
'editstimfile' of tests/_reference.py; the tests skip while validation/reference_editstimfile.mat
is missing). The script ran mgl's own editStimfile on a copy of the 7T event-related session's
stimfile 17 (the one Etc/*_stim17.mat; needs the session: er_session_dir) and harvested its
figure, its dialog and its global while the dialog waited.

A. makeTraces and getedges: traces, tick times and events equal; the volume trace's edges.
B. The figure (the volume row's limits, title, lines and numbers; the segment row's lines, numbers
   and -- modelled -- automatic y limits), gEditStimfile (short names, title, times), the
   dialog's rows; volnum 5's red line; after Delete volume 5 the made myscreen -- MATLAB's equal to
   the port's with ``matlab=True``, the default's equal but for the ticks after the last event --,
   the title and the times; Export's fields; Save's file -- its events and volnum the port's (both
   ways), its time vector and traces the port's ``matlab=True`` ones -- and the backup's name.
C. The car rows (when MATLAB had gru/riken's readcar): the car file's time base, pulses, volume
   names, procpar, rates (when MATLAB had jgMatlab's readbit) and the rows' titles and limits.
D. getSmoothColor's hsv colours, the gray table's skip, datenum."""

import dataclasses
import os
import re
import shutil

import numpy as np
import pytest

import _example_data       # (where the real example data are: tests/_example_data.py)
from _reference import SUITES, reference
from mrpytools import mlab
from mrpytools.io.matfile import loadmat
from mrpytools.plot import editstimfile as ES
from mrpytools.plot.editstimfile import edit_stimfile, get_edges, make_traces

pytestmark = pytest.mark.matlab_reference("editstimfile")
if "editstimfile" not in SUITES:          # (until tests/_reference.py registers the suite)
    pytest.skip("MATLAB reference suite 'editstimfile' is not registered in "
                "tests/_reference.py yet", allow_module_level=True)


@pytest.fixture(scope="module")
def ref():
    return reference("editstimfile")


@pytest.fixture(autouse=True)
def _one_editor():
    yield
    if ES._OPEN is not None:
        ES._OPEN.close()
    ES.workspace.clear()


def _cells(x):
    return mlab.as_cell_items(x)


def _section(ref, name):
    s = ref[name]
    err = s.get("error", "")
    if err:
        pytest.skip(f"MATLAB could not run section {name.upper()}: {str(err).splitlines()[0]}")
    if s.get("skipped", ""):
        pytest.skip(f"section {name.upper()} skipped in MATLAB: {s.skipped}")
    return s


def _stimfile17(er_session_dir):
    """The 7T event-related session's stimfile 17, the one Etc/*_stim17.mat: its path."""
    return _example_data.find_one(os.path.join(er_session_dir, "Etc"), "*_stim17.mat")


def _copy(er_session_dir, tmp_path, sub="x"):
    """A copy of stimfile 17 under its own name (MATLAB's copy had it too) in tmp_path/sub."""
    src = _stimfile17(er_session_dir)
    os.makedirs(tmp_path / sub, exist_ok=True)
    dst = str(tmp_path / sub / os.path.basename(src))
    shutil.copyfile(src, dst)
    return dst


def _vec(x):
    return np.ravel(np.asarray(x, dtype=float))


def _same_events(port, matlab):
    for f in ("n", "tracenum", "data", "ticknum", "volnum", "time", "force"):
        np.testing.assert_array_equal(_vec(port[f]), _vec(matlab[f]), err_msg=f)


# ==============================================================================================
# A. makeTraces, getedges
# ==============================================================================================
def test_make_traces_and_edges(ref, er_session_dir, tmp_path):
    a = _section(ref, "a")
    ms = loadmat(_copy(er_session_dir, tmp_path))["myscreen"]
    m = make_traces(ms)
    np.testing.assert_array_equal(m.traces, a.traces)
    np.testing.assert_allclose(_vec(m.time), _vec(a.time), rtol=0, atol=1e-9)
    assert np.max(np.abs(_vec(m.time) - _vec(a.time))) == 0.0, "makeTraces' time is MATLAB's " \
        "colon arithmetic: expected bit for bit"
    _same_events(m.events, a.events)
    assert m.endtimeSecs == a.endtimeSecs
    if "edges" in a:
        e = get_edges(m.traces[0], 0.5)
        for f in ("rising", "falling", "n", "completeN", "len"):
            np.testing.assert_array_equal(_vec(e[f]), _vec(a.edges[f]), err_msg=f)
        np.testing.assert_array_equal(_vec(e.dilated), _vec(a.edges.dilated))


# ==============================================================================================
# B. editStimfile's figure, global and dialog
# ==============================================================================================
@pytest.fixture
def editor(ref, er_session_dir, tmp_path):
    _section(ref, "b")
    path = _copy(er_session_dir, tmp_path, "b")
    return edit_stimfile(path, show=False).show(), path


def _axes(fig):
    return _cells(fig.axes)


def _texts(ax):
    strings = [str(s) for s in _cells(ax.textStrings)]
    pos = np.asarray(ax.textPositions, dtype=float).reshape(-1, 3)
    col = np.asarray(ax.textColors, dtype=float).reshape(-1, 3)
    return strings, pos, col, [str(s) for s in _cells(ax.textHAlign)], \
        [str(s) for s in _cells(ax.textVAlign)]


def _compare_panel(panel, ax, *, ylim=True):
    """A FigureSpec panel against MATLAB's axes: limits (``ylim``: also the y limits -- those
    editStimfile sets with axis(); the automatic ones are modelled: test_automatic_y_limits),
    title, labels, lines, texts."""
    np.testing.assert_allclose(panel.xlim, _vec(ax.XLim), rtol=0, atol=1e-12)
    if ylim:
        np.testing.assert_allclose(panel.ylim, _vec(ax.YLim), rtol=0, atol=1e-12)
    assert panel.title == str(ax.title)
    assert panel.xlabel == str(ax.xlabel) and panel.ylabel == str(ax.ylabel)
    lines = _cells(ax.lines)
    assert len(panel.traces) == len(lines)
    for tr, ln in zip(panel.traces, lines):
        np.testing.assert_allclose(_vec(tr.x), _vec(ln.XData), rtol=0, atol=1e-9)
        np.testing.assert_array_equal(_vec(tr.y), _vec(ln.YData))
        np.testing.assert_allclose(tr.color, _vec(ln.Color), atol=1e-4)
    strings, pos, col, ha, va = _texts(ax)
    assert [t.text for t in panel.texts] == strings
    if strings:
        np.testing.assert_allclose([[t.x, t.y] for t in panel.texts], pos[:, :2], rtol=0,
                                   atol=1e-9)
        np.testing.assert_allclose([t.color for t in panel.texts], col, atol=1e-4)
        assert [t.halign for t in panel.texts] == ha
        assert [t.valign for t in panel.texts] == va


def test_figure_global_and_dialog(ref, editor):
    """The figure and the dialog. The figure's size: the script asked for 560 x 420 (mlrSmartfig
    sets the position editstimfile_check put into mrDEFAULTS.figloc), but MATLAB R2025b placed
    the figure itself -- 559 x 481 in both sections of the 2026-11-30 run (R2025a+ settles a
    figure's Position when it renders it). The y-limit model does not need the size; it needs
    the two-row (B) and seven-row (C) figures to be the same size (test_automatic_y_limits)."""
    b = ref.b
    ed, _ = editor
    size = _vec(b.figPosition)[2:].tolist()
    assert len(size) == 2 and min(size) > 0
    c = ref.c
    if not c.get("error", "") and not c.get("skipped", "") and "figPosition" in c:
        assert _vec(c.figPosition)[2:].tolist() == size, \
            "sections B and C drew the figure at different sizes: their y limits do not compare"
    g = b.g
    assert ed.short == [str(s) for s in _cells(g.stimFilenameShort)]
    assert ed.dispstr == [str(s) for s in _cells(g.dispstr)]
    e = ed.extra[0]
    for f in ("triggerTimes", "time"):
        np.testing.assert_allclose(e[f], _vec(g.extra[f]), rtol=0, atol=1e-9)
    for f in ("firstTriggerTime", "lastTriggerTime", "scanEndTime", "minTime", "maxTime"):
        assert e[f] == pytest.approx(float(g.extra[f]), abs=1e-9), f
    spec = ed.spec()
    axes = _axes(b.figure)
    assert len(axes) == len(spec.panels) == 2
    _compare_panel(spec.panels[0], axes[0])
    _compare_panel(spec.panels[1], axes[1], ylim=False)
    dlg = b.dialog
    rows = ed.params_info()
    assert [r[0] for r in rows] == [str(s) for s in _cells(dlg.names)]
    assert [str(s) for s in _cells(dlg.types)] == ["popupmenu", "numeric", "pushbutton",
                                                   "pushbutton", "pushbutton"]
    assert [str(s) if isinstance(s, str) else "" for s in _cells(dlg.buttonStrings)][2:] == [
        r[r.index("type=pushbutton") + 1].split("=", 1)[1] for r in rows[2:]]
    vn = [str(s) for s in _cells(dlg.names)].index("volnum")
    assert _vec(_cells(dlg.minmax)[vn]).tolist() == [1.0, np.inf]
    assert _vec(_cells(dlg.incdec)[vn]).tolist() == [-1.0, 1.0]


def test_volnum_moves_the_red_line(ref, editor):
    b = ref.b
    ed, _ = editor
    ed.dialog_callback({"stimFilename": ed.short[0], "volnum": 5.0})
    assert float(b.afterVolnum.volnum) == ed.volnum == 5.0
    spec = ed.handle.spec
    axes = _axes(b.afterVolnum.figure)
    _compare_panel(spec.panels[0], axes[0])
    _compare_panel(spec.panels[1], axes[1], ylim=False)


@pytest.mark.parametrize("matlab", [True, False])
def test_delete_volume(ref, editor, matlab):
    """MATLAB's made myscreen after Delete volume 5 is the port's with matlab=True; the default
    makes the traces from the file's time base: the same but for the ticks after the run's last
    event (MATLAB's come from a ramp that starts at 0)."""
    b = ref.b
    ed, _ = editor
    ed.matlab = matlab
    ed.volnum = 5.0
    assert ed.delete_volume()
    after = b.afterDelete.g
    ms = ed.stimfile[0].myscreen
    _same_events(ms.events, after.myscreen.events)
    assert ms.volnum == float(after.myscreen.volnum)
    np.testing.assert_array_equal(ms.traces, after.myscreen.traces)
    t_port, t_matlab = _vec(ms.time), _vec(after.myscreen.time)
    last_tick = int(np.max(_vec(ms.events.ticknum)))
    if matlab:
        assert np.max(np.abs(t_port - t_matlab)) == 0.0
    else:
        np.testing.assert_array_equal(t_port[:last_tick], t_matlab[:last_tick])
        assert not np.array_equal(t_port[last_tick:], t_matlab[last_tick:])
    assert ed.dispstr == [str(s) for s in _cells(after.dispstr)]
    e = ed.extra[0]
    for f in ("firstTriggerTime", "lastTriggerTime", "scanEndTime", "minTime", "maxTime"):
        assert e[f] == pytest.approx(float(after.extra[f]), abs=1e-9), f
    np.testing.assert_allclose(e["triggerTimes"], _vec(after.extra.triggerTimes), atol=1e-9)
    if matlab:
        spec = ed.handle.spec
        axes = _axes(b.afterDelete.figure)
        _compare_panel(spec.panels[0], axes[0])
        _compare_panel(spec.panels[1], axes[1], ylim=False)


def test_export_and_save(ref, editor, tmp_path):
    """Export: the struct MATLAB assigns (the stimfile's variables and filename). Save: MATLAB's
    file holds the whole made myscreen (its fields, then 'traces'); the port's default writes the
    same events and volnum into the original fields, ``matlab=True`` MATLAB's time and traces too;
    the backup is named '<stimfile>_backup_<YYYY_mm_DD_HH_MM_SS>.mat'."""
    b = ref.b
    ed, path = editor
    ed.volnum = 5.0
    ed.delete_volume()
    ex = ed.exported()
    assert sorted(ex.keys()) == sorted(str(s) for s in _cells(b.export.fields))
    assert ex.myscreen.volnum == float(b.export.volnum)
    saved = b.saved
    out = ed.save(confirm=True)
    port = loadmat(path)
    assert list(port) == [str(s) for s in _cells(saved.variables)]
    mfields = [str(s) for s in _cells(saved.myscreenFields)]
    assert mfields == list(port["myscreen"].keys()) + ["traces"]
    _same_events(port["myscreen"].events, saved.myscreen.events)
    assert port["myscreen"].volnum == float(saved.myscreen.volnum)
    backups = [str(s) for s in _cells(b.backups)]
    assert len(backups) == 1
    # '<the stimfile's name>_backup_<YYYY_mm_DD_HH_MM_SS>.mat', MATLAB's and the port's
    backup = (re.escape(os.path.splitext(os.path.basename(path))[0])
              + r"_backup_\d{4}_\d{2}_\d{2}_\d{2}_\d{2}_\d{2}\.mat")
    assert re.fullmatch(backup, backups[0])
    assert re.fullmatch(backup, os.path.basename(out["backup"]))
    # matlab=True: MATLAB's time vector and traces as well
    os.replace(out["backup"], path)                       # (the original back)
    ed2 = edit_stimfile(path, show=False, matlab=True)
    ed2.volnum = 5.0
    ed2.delete_volume()
    ed2.save(confirm=True)
    port2 = loadmat(path)["myscreen"]
    np.testing.assert_array_equal(port2.traces, saved.myscreen.traces)
    assert np.max(np.abs(_vec(port2.time) - _vec(saved.myscreen.time))) == 0.0
    assert list(port2.keys()) == mfields


def test_reading_the_stimfile_matlab_saved(ref, er_session_dir, tmp_path):
    """The stimfile MATLAB's Save wrote in section B holds makeTraces' traces and tick-time
    vector (with the stray tail of its Delete volume). The port takes that vector as the ticks'
    times (editstimfile.file_tick_times agrees with MATLAB's arithmetic to 1e-6 s) and makes the
    same traces and times from it. (So does MATLAB's makeTraces at loading that file again: its
    ramp from 0 puts the tail where it put it before -- a stray tail stays as it is; on a
    stimfile recorded with myscreen.makeTraces = 1 the ramp from 0 makes one,
    tests/test_editstimfile.py test_a_made_stimfile_loaded_edited_and_saved.)"""
    b = _section(ref, "b")
    saved = b.saved.myscreen
    ms = loadmat(_copy(er_session_dir, tmp_path, "m"))["myscreen"]
    for f in ("volnum", "events", "time", "traces"):
        ms[f] = saved[f]
    t = ES.file_tick_times(ms)
    assert t is not None
    m = make_traces(ms, tick_times=t)
    np.testing.assert_array_equal(m.traces, saved.traces)
    np.testing.assert_allclose(_vec(m.time), _vec(saved.time), rtol=0, atol=1e-9)
    again = make_traces(ms)                               # MATLAB's makeTraces on that file
    np.testing.assert_allclose(_vec(again.time), _vec(saved.time), rtol=0, atol=1e-9)


# ==============================================================================================
# C. the car rows
# ==============================================================================================
def test_car_rows(ref, er_session_dir, tmp_path):
    from test_editstimfile import write_fid
    c = _section(ref, "c")
    fid = str(tmp_path / "C" / "run01.fid")
    write_fid(fid)
    path = _copy(er_session_dir, tmp_path, "C")
    ed = edit_stimfile(path, car_filename=[os.path.join(fid, "run01.car")], show=False)
    assert ed.car_filenames is not None
    car, mc = ed.car[0], c.car
    for f in ("time", "triggerTimes", "acqTime", "acqTriggers"):
        np.testing.assert_allclose(_vec(car[f]), _vec(mc[f]), rtol=0, atol=1e-12, err_msg=f)
    np.testing.assert_array_equal(_vec(car.acqTriggerType), _vec(mc.acqTriggerType))
    assert car.acqTriggersPerVol == float(mc.acqTriggersPerVol)
    assert car.acqVols == pytest.approx(float(mc.acqVols))
    assert car.acqTriggerName == [str(s) for s in _cells(mc.acqTriggerName)]
    for f in ("ss", "numshots", "accfactor", "tSenseAccfactor", "navecho", "navechoes"):
        assert float(_vec(car.procpar[f])[0]) == float(_vec(mc.procpar[f])[0]), f
    np.testing.assert_array_equal(_vec(car.procpar.pss), _vec(mc.procpar.pss))
    np.testing.assert_array_equal(_vec(car.procpar.image), _vec(mc.procpar.image))
    if bool(ref.hasReadbit):
        assert car.bit.heartrate == pytest.approx(float(mc.bit.heartrate))
        assert car.bit.respirrate == pytest.approx(float(mc.bit.respirrate))
        assert ed.car_cardio_dispstr[0] == str(mc.carCardioDispstr)
        assert ed.car_respir_dispstr[0] == str(mc.carRespirDispstr)
    assert ed.car_acq_dispstr[0] == str(mc.carAcqDispstr)
    mask = lambda s: re.sub(r"\(End: [^)]*\)", "(End: ...)", s)   # noqa: E731  (the file's date)
    assert mask(ed.car_trig_dispstr[0]) == mask(str(mc.carTrigDispstr))
    assert ed.car_short[0] == str(mc.carFilenameShort)
    assert (ed.extra[0]["minTime"], ed.extra[0]["maxTime"]) == pytest.approx(
        (float(mc.minTime), float(mc.maxTime)))
    spec = ed.spec()
    axes = _axes(c.figure)
    assert len(axes) == len(spec.panels) == 7
    for i, (panel, ax) in enumerate(zip(spec.panels, axes)):
        if i == 2:                                       # (the title holds the file's date)
            panel = dataclasses.replace(panel, title=mask(panel.title))
            ax.title = mask(str(ax.title))
        _compare_panel(panel, ax, ylim=i in (0, 2, 3))   # axis() with numbers; else automatic


def test_automatic_y_limits(ref, er_session_dir, tmp_path):
    """The rows whose y limits MATLAB chooses itself (thisAxis = axis(a) after plotting) -- the
    segment row, and the button, respiration and cardiac rows of a car file -- against the
    port's model of MATLAB's tick-aligned limits (editstimfile.auto_limits with AUTO_INTERVALS:
    at most 4 intervals of 1, 2 or 5 times a power of ten in a row of the two-row figure, 1 in
    the seven-row one, whose axes are a quarter as high; the fewest any step gives when none
    gives so few; the data's own range when that is one interval). MATLAB R2025b, 559 x 481:
    segment 0..13 -> [0 15] in B, [0 13] in C; buttons 0..2000 -> [0 2000]; respiration
    -400..400 -> [-500 500]; cardio -1000..1000 -> [-1000 1000]. A failure here changes no number
    in the figure, only its y range."""
    from test_editstimfile import write_fid
    b = _section(ref, "b")
    ed = edit_stimfile(_copy(er_session_dir, tmp_path, "y"), show=False)
    got = {"segment (B)": (ed.spec().panels[1].ylim, _vec(_axes(b.figure)[1].YLim))}
    c = ref.c
    if not c.get("error", "") and not c.get("skipped", ""):
        fid = str(tmp_path / "yc" / "run01.fid")
        write_fid(fid)
        edc = edit_stimfile(_copy(er_session_dir, tmp_path, "yc"),
                            car_filename=[os.path.join(fid, "run01.car")], show=False)
        spec, axes = edc.spec(), _axes(c.figure)
        for i, name in ((1, "segment (C)"), (4, "buttons"), (5, "respiration"), (6, "cardio")):
            got[name] = (spec.panels[i].ylim, _vec(axes[i].YLim))
    bad = {k: (tuple(m), tuple(v)) for k, (m, v) in got.items() if tuple(m) != tuple(v)}
    assert not bad, "model != MATLAB: " + "; ".join(f"{k}: {m} != {v}" for k, (m, v) in
                                                     bad.items())


# ==============================================================================================
# D. getSmoothColor, datenum
# ==============================================================================================
def test_smooth_colors_and_datenum(ref):
    """getSmoothColor's hsv colours and gray table; datenum of the probe editstimfile_check gave
    it -- stimfile 17's myscreen.endtime, read here from the 7T event-related session (the
    datenum alone is skipped without it)."""
    d = _section(ref, "d")
    for n, cols in enumerate(_cells(d.hsv), 1):
        mine = np.array([ES.get_smooth_color(k, n, "hsv") for k in range(1, n + 1)])
        np.testing.assert_allclose(mine, np.asarray(cols, dtype=float).reshape(n, 3),
                                   rtol=0, atol=1e-15)
    np.testing.assert_allclose(ES.get_smooth_color(10, 10), _vec(d.gray10), atol=1e-15)
    er_session = _example_data.data_path("MRPY_TEST_ER_SESSION")
    if er_session is None:
        pytest.skip("datenum's probe is stimfile 17's end time: the 7T event-related session is "
                    "not available (MRPY_TEST_ER_SESSION: tests/_example_data.py)")
    endtime = loadmat(_stimfile17(er_session), variable_names=["myscreen"])["myscreen"].endtime
    assert ES.datenum(endtime) == pytest.approx(float(d.datenum), abs=1e-9)
