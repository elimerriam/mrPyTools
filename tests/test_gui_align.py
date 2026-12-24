"""GUI tests of the mrAlign window (gui/alignwindow.py, align/app.py) with PySide6 and pytest-qt.
Marked ``gui``: run on a desktop machine:

    python -m pytest -m gui tests/test_gui_align.py -rs

A synthetic destination / source pair with a known rigid transform is written into tmp_path (the
headers' sforms give the starting alignment); everything the commands write goes there, and the
window's position (File > Quit) into the isolated preferences file of tests/conftest.py. Error
dialogs must not block: they are recorded, and a test that leaves any fails; MATLAB's questions
are answered from ``win.answers`` (else the default button) and recorded in ``win.asked``."""

import os
import shutil
import sys
import threading
import time

import numpy as np
import pytest

pytestmark = pytest.mark.gui
pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")
pytest.importorskip("pyqtgraph")         # the graph windows (Talairach, Check Alignment)

from PySide6 import QtCore, QtWidgets  # noqa: E402

from mrpytools.align import checkfig, compute as C, fileops, numerics as nm  # noqa: E402
from mrpytools.align import runner as R, talairach as T  # noqa: E402
from mrpytools.gui.dialogs import QtUI  # noqa: E402
from mrpytools.io import matfile, nifti  # noqa: E402
from mrpytools.io.matfile import MatStruct  # noqa: E402

VSHAPE, ISHAPE = (64, 68, 56), (44, 48, 36)
Key = QtCore.Qt.Key
Mod = QtCore.Qt.KeyboardModifier
LEFT = QtCore.Qt.MouseButton.LeftButton


# ----------------------------------------------------------------------------------------------
# a synthetic pair (as tests/test_align_compute.py makes them), written as NIfTI files
# ----------------------------------------------------------------------------------------------
def _blur(v, n):
    k = np.array([1, 4, 6, 4, 1]) / 16.0
    for _ in range(n):
        v = nm.conv_xyz_sep(v, k, k, k, "repeat", "same")
    return v


def _brain(shape, seed=0):
    rng = np.random.default_rng(seed)
    pattern = _blur(rng.random(shape), 3)
    X, Y, Z = np.meshgrid(*[np.linspace(-1, 1, n) for n in shape], indexing="ij")
    head = (X ** 2 + Y ** 2 / 1.1 + Z ** 2 / 0.9) < 0.8
    v = np.where(head, np.where(pattern > np.median(pattern[head]), 140.0, 100.0), 15.0)
    return np.abs(_blur(v, 1) + 4.0 * rng.normal(size=shape))


def _rigid(angle_deg, trans):
    th = np.deg2rad(angle_deg)
    M = np.eye(4)
    M[0, 0], M[0, 1], M[1, 0], M[1, 1] = np.cos(th), -np.sin(th), np.sin(th), np.cos(th)
    T_ = np.eye(4)
    T_[:3, 3] = trans
    return T_ @ M


def corner_error(a, b, size):
    corners = np.array([[x, y, z, 1] for x in (0, size[0] - 1) for y in (0, size[1] - 1)
                        for z in (0, size[2] - 1)], dtype=float).T
    return float(np.max(np.linalg.norm((np.asarray(a) @ corners - np.asarray(b) @ corners)[:3],
                                       axis=0)))


@pytest.fixture(scope="module")
def volumes():
    vol = _brain(VSHAPE)
    start = np.eye(4)
    start[:3, 3] = (np.array(VSHAPE) - np.array(ISHAPE)) / 2
    truth = _rigid(4.0, (2.0, -1.5, 1.2)) @ start
    inpl = nm.interp_volume(vol, truth, ISHAPE)
    inpl[np.isnan(inpl)] = 0
    inpl = np.abs(inpl + 2.0 * np.random.default_rng(100).normal(size=ISHAPE))
    return vol, inpl, truth, start


def _write(path, data, sform):
    pd = np.ones((8, 1))
    h = MatStruct(pixdim=pd, xyzt_units=10.0, qform44=sform, qform_code=1.0, sform44=sform,
                  sform_code=1.0)
    nifti.write_nifti(os.fspath(path), data, h, "float32")


@pytest.fixture
def pair(tmp_path, volumes):
    """vol.nii (1 mm, canonical: qform = sform) and inp.nii, whose sforms give xform = start."""
    vol, inpl, truth, start = volumes
    vs = np.eye(4)
    vs[:3, 3] = [-32, -34, -28]
    paths = {"vol": tmp_path / "vol.nii", "inp": tmp_path / "inp.nii"}
    _write(paths["vol"], vol, vs)
    _write(paths["inp"], inpl, vs @ start)
    return {"paths": paths, "truth": truth, "start": start, "vol_sform": vs}


def _record_errors(monkeypatch):
    dialogs = []
    monkeypatch.setattr(QtUI, "_exec_error_dialog",
                        lambda self, box: dialogs.append((box.windowTitle(), box.text(),
                                                          box.detailedText())))
    return dialogs


def _make_window(qtbot, monkeypatch, read_only=False):
    from mrpytools.core.mlr import mlr
    from mrpytools.gui.alignwindow import AlignUI, AlignWindow
    dialogs = _record_errors(monkeypatch)
    w = AlignWindow(read_only=read_only)
    qtbot.addWidget(w)
    w.show()
    w.warnings = []
    monkeypatch.setattr(mlr, "warn", w.warnings.append)
    w.answers, w.asked = [], []

    def ask(self, question, choices, default=None, *, title=None):
        w.asked.append((title, question))
        return w.answers.pop(0) if w.answers else default
    monkeypatch.setattr(AlignUI, "ask_question", ask)
    w.error_dialogs = dialogs
    return w


def _check_no_errors(w):
    if w.error_dialogs:
        pytest.fail("error dialog(s) shown during the test:\n\n"
                    + "\n\n".join(f"[{t}] {x}\n{d}" for t, x, d in w.error_dialogs),
                    pytrace=False)


@pytest.fixture
def win(qtbot, monkeypatch):
    """An open mrAlign window (no file loaded)."""
    w = _make_window(qtbot, monkeypatch)
    yield w
    if not w._closed:
        w.close()
    _check_no_errors(w)


@pytest.fixture
def loaded(win, pair, qtbot):
    """The window with the pair loaded (File > Load Destination, then Load Source)."""
    assert win.load_destination(pair["paths"]["vol"])
    assert win.load_source(pair["paths"]["inp"])
    qtbot.waitUntil(lambda: win.imageView.image() is not None, timeout=5000)
    return win


def _image(win, qtbot):
    """The image once the pending redraw is done."""
    qtbot.waitUntil(lambda: not win._refresh_timer.isActive(), timeout=5000)
    return win.imageView.image()


def _wait_run(win, qtbot, timeout=120000):
    qtbot.waitUntil(lambda: not win.runner.busy, timeout=timeout)


def _endless_run(win, monkeypatch, axis=0):
    """est_motion3 that never converges (0.3 voxel a step, 50 ms each): a run that goes on until
    it is stopped."""
    def slow(*args, **kwargs):
        time.sleep(0.05)
        M = np.eye(4)
        M[axis, 3] = 0.3
        return M
    monkeypatch.setattr(C, "est_motion3", slow)
    win.state.n_iter = 10000


def _top(title):
    return [w for w in QtWidgets.QApplication.topLevelWidgets()
            if w.windowTitle() == title and w.isVisible()]


# ----------------------------------------------------------------------------------------------
# the window as mrAlignGUI.fig has it
# ----------------------------------------------------------------------------------------------
def test_window_as_the_fig(win):
    from mrpytools.align.state import MENU_BAR, MENU_TAGS
    assert win.windowTitle() == "mrAlignGUI"
    assert [win.top_menus[t].title() for t in MENU_BAR] == [
        "File", "Edit", "Manual Alignment", "Compute Alignment", "Check Alignment", "Talairach"]
    # each menu's items, separators and submenus in the .fig's order
    for top in MENU_BAR:
        labels = [a.text() for a in win.top_menus[top].actions()
                  if not a.isSeparator() and a.menuRole() != a.MenuRole.QuitRole]
        want = [label for tag, label, sep, en in MENU_TAGS[top][1] if tag != "quitMenuItem"]
        assert labels == want, top
    assert [a.text() for a in win.sub_menus["importMenu"].actions()] == [
        "Import Alignment", "Import and Compose Alignments",
        "Import from mrAlign-4.2 (or earlier)", "import from FLIRT alignment text file"]
    assert win.menu_actions["setTalXform"].text() == "Set Talairach Tranform"
    # (not in the .fig: the alignment computed by an external program)
    assert [a.text() for a in win.sub_menus["externalAlignmentMenu"].actions()] == [
        "ANTs", "AFNI", "FSL FLIRT", "FreeSurfer bbregister (boundary-based)"]
    # Enable as the .fig and the OpeningFcn leave it
    for tag in ("loadSourceAsDestination", "setBaseCoordinateFrameMenuItem", "setTalXform",
                "exportTal2Session"):
        assert not win.menu_actions[tag].isEnabled(), tag
    assert win.menu_actions["loadVolMenuItem"].isEnabled()
    assert win.menu_actions["quitMenuItem"].menuRole() == win.menu_actions[
        "quitMenuItem"].MenuRole.QuitRole
    # the controls
    assert [b.text() for b in win.radioButtons.values()] == ["sagittal", "coronal", "axial"]
    assert win.radioButtons["sagittal"].isChecked()
    assert (win.sliceText.text(), win.transparencyText.text()) == ("Slice", "Alpha")
    assert (win.transText.text(), win.rotText.text()) == ("Translation", "Rotation")
    assert [win.toggleButtons[k].text() for k in ("transpose", "flip", "overlay")] == [
        "Transpose", "Flip", "Overlay"]
    assert win.overlayButton.isChecked() and not win.transposeButton.isChecked()
    assert sorted(win.fields) == sorted(["transX", "transY", "transZ", "rotX", "rotY", "rotZ"])
    assert all(f.widget.text() == "0" for f in win.fields.values())
    assert sorted(win.arrows) == sorted(R.CONTROLS[i][0] for i in range(len(R.CONTROLS))
                                        if R.CONTROLS[i][1] == "pushbutton")
    assert {a.text() for a in win.arrows.values()} == {"<", ">"}
    # the slice slider as setAlignGUI 'nSlices' of [64 64 64]: 1..64, at 1; alpha at 1
    assert (win.sliceSlider.scale.lo, win.sliceSlider.scale.hi) == (1.0, 64.0)
    assert win.sliceSlider.widget.value() == 0
    assert win.alphaSlider.widget.value() == win.alphaSlider.widget.maximum()
    # the empty axes: a square
    assert win.imageView.image() is None
    r = win.imageView.image_rect()
    assert abs(r.width() - r.height()) < 1e-6 and r.width() > 0


def test_loading_draws_and_names_the_window(loaded, pair, qtbot):
    win = loaded
    assert win.windowTitle() == "mrAlign: inp.nii -> vol.nii"
    np.testing.assert_allclose(win.state.xform, pair["start"], atol=1e-5)
    img = _image(win, qtbot)
    assert img.shape == (VSHAPE[1], VSHAPE[2], 3) and img.dtype == np.uint8   # sagittal slice
    assert (win.sliceSlider.scale.lo, win.sliceSlider.scale.hi) == (1.0, float(VSHAPE[0]))
    win.top_menus["fileMenu"].aboutToShow.emit()
    for tag in ("loadSourceAsDestination", "setBaseCoordinateFrameMenuItem"):
        assert win.menu_actions[tag].isEnabled(), tag
    win.top_menus["talMenu"].aboutToShow.emit()
    assert win.menu_actions["setTalXform"].isEnabled()
    assert not win.menu_actions["exportTal2Session"].isEnabled()
    # square pixels, centred
    r = win.imageView.image_rect()
    assert abs(r.width() / r.height() - VSHAPE[2] / VSHAPE[1]) < 1e-6


# ----------------------------------------------------------------------------------------------
# the controls
# ----------------------------------------------------------------------------------------------
def test_sliders_toggles_and_orientation_redraw(loaded, qtbot):
    win = loaded
    # the slice slider: a trough step (Page Up: SliderStep(2) = 10 slices), an arrow step
    qtbot.keyClick(win.sliceSlider.widget, Key.Key_PageUp)
    assert win.state.coords[0] == 11
    qtbot.keyClick(win.sliceSlider.widget, Key.Key_PageUp)
    qtbot.keyClick(win.sliceSlider.widget, Key.Key_PageUp)
    qtbot.keyClick(win.sliceSlider.widget, Key.Key_Right)
    assert win.state.coords[0] == 32
    img = _image(win, qtbot)
    # alpha: an arrow step down (SliderStep(1) = 0.01), then a trough step (0.1)
    qtbot.keyClick(win.alphaSlider.widget, Key.Key_Left)
    assert abs(win.state.gui.alpha - 0.99) < 1e-12
    qtbot.keyClick(win.alphaSlider.widget, Key.Key_PageDown)
    assert abs(win.state.gui.alpha - 0.89) < 1e-12
    img_alpha = _image(win, qtbot)
    assert not np.array_equal(img, img_alpha)
    # Overlay off: the destination alone
    win.overlayButton.click()
    assert win.state.gui.overlay is False and not win.overlayButton.isChecked()
    img_base = _image(win, qtbot)
    assert not np.array_equal(img_base, img_alpha)
    win.overlayButton.click()
    assert np.array_equal(_image(win, qtbot), img_alpha)
    # Transpose, then Flip (flipdim(img, 1) after the transpose)
    win.transposeButton.click()
    img_t = _image(win, qtbot)
    assert np.array_equal(img_t, np.transpose(img_alpha, (1, 0, 2)))
    win.flipButton.click()
    assert np.array_equal(_image(win, qtbot), img_t[::-1])
    win.flipButton.click()
    win.transposeButton.click()
    # coronal: the slider follows the volume's second dimension
    win.radioButtons["coronal"].click()
    assert win.state.gui.orientation == "coronal" and win.state.slice_orientation == 2
    assert win.radioButtons["coronal"].isChecked() and not win.radioButtons["sagittal"].isChecked()
    assert win.sliceSlider.scale.hi == VSHAPE[1]
    assert _image(win, qtbot).shape == (VSHAPE[0], VSHAPE[2], 3)
    win.radioButtons["axial"].click()
    assert _image(win, qtbot).shape == (VSHAPE[0], VSHAPE[1], 3)


def test_fields_and_arrows(loaded, qtbot):
    win = loaded
    qtbot.keyClick(win.sliceSlider.widget, Key.Key_PageUp)        # (a slice the source covers)
    qtbot.keyClick(win.sliceSlider.widget, Key.Key_PageUp)
    qtbot.keyClick(win.sliceSlider.widget, Key.Key_PageUp)
    img0 = _image(win, qtbot)
    edit = win.fields["transX"].widget
    # Return runs transX_Callback
    edit.clear()
    qtbot.keyClicks(edit, "2.5")
    qtbot.keyClick(edit, Key.Key_Return)
    assert win.state.gui.trans[0] == "2.5"
    assert win.state.gui_xform[0, 3] == pytest.approx(2.5)
    assert not np.array_equal(_image(win, qtbot), img0)
    # Esc does nothing; leaving the field after a change runs the callback
    edit.clear()
    qtbot.keyClicks(edit, "3")
    qtbot.keyClick(edit, Key.Key_Escape)
    assert win.state.gui.trans[0] == "2.5"
    edit.editingFinished.emit()                                    # (the focus left it)
    assert win.state.gui.trans[0] == "3"
    # leaving it unchanged runs nothing; text that is no number counts as 0 (str2double)
    edit.editingFinished.emit()
    rot = win.fields["rotZ"].widget
    rot.clear()
    qtbot.keyClicks(rot, "abc")
    qtbot.keyClick(rot, Key.Key_Return)
    assert win.state.gui.rot[2] == "abc" and rot.text() == "abc"
    # the arrows: 1, 10 with Shift, 0.1 with the Command key (macOS: Qt's Control modifier)
    qtbot.mouseClick(win.arrows["Trans1R"], LEFT)
    assert win.state.gui.trans[0] == "4" and edit.text() == "4"
    qtbot.mouseClick(win.arrows["Trans1L"], LEFT, Mod.ShiftModifier)
    assert win.state.gui.trans[0] == "-6"
    qtbot.mouseClick(win.arrows["pushbutton5"], LEFT)              # rotation 2's '>'
    assert win.state.gui.rot[1] == "1"
    qtbot.mouseClick(win.arrows["Rot3L"], LEFT)                    # 'abc' read as 0
    assert win.state.gui.rot[2] == "-1"
    qtbot.mouseClick(win.arrows["Trans3R"], LEFT, Mod.ControlModifier)
    if sys.platform == "darwin":
        assert win.state.gui.trans[2] == "0.1"
    else:
        assert win.state.gui.trans[2] == "1"                       # (Ctrl is not 'command')
    from mrpytools.align.manual import get_gui_xform
    np.testing.assert_array_equal(win.state.gui_xform, get_gui_xform(win.state))


def test_a_typed_field_is_taken_before_a_menu_command(loaded, pair, qtbot, monkeypatch):
    """A field typed into but not left (a menu item takes no focus) is committed first, as
    MATLAB's edit box commits when the focus leaves it."""
    from mrpytools.gui import alignwindow as AW
    win = loaded
    edit = win.fields["transY"].widget
    edit.clear()
    qtbot.keyClicks(edit, "5")
    monkeypatch.setattr(AW, "_focus_widget", lambda: edit)
    win.menu_actions["flipXMenuItem"].trigger()
    assert win.state.gui.trans == ["0", "0", "0"]                  # (Flip X folded it in)
    # xform = (guiXform * xform) * flip: the 5 mm of the field are in it
    assert win.state.xform[1, 3] == pytest.approx(pair["start"][1, 3] + 5)


# ----------------------------------------------------------------------------------------------
# the menus
# ----------------------------------------------------------------------------------------------
def test_manual_alignment_menu(loaded, pair):
    win = loaded
    win.menu_actions["initializeIdentityMenuItem"].trigger()
    np.testing.assert_allclose(win.state.xform, np.eye(4))         # 1 mm both: the identity
    assert all(f.widget.text() == "0" for f in win.fields.values())
    win.menu_actions["flipXMenuItem"].trigger()
    assert win.state.xform[0, 0] == -1 and win.state.xform[0, 3] == ISHAPE[0]
    win.menu_actions["initializeFromQformMenuItem"].trigger()
    np.testing.assert_allclose(win.state.xform, pair["start"], atol=1e-5)


def test_coarse_alignment_in_the_background_and_save(loaded, pair, qtbot):
    win = loaded
    e0 = corner_error(win.state.xform, pair["truth"], ISHAPE)
    win.menu_actions["coarseAlignmentMenuItem"].trigger()
    assert win.runner.busy
    # the window stays usable; what would change the alignment waits for the run's end
    win.top_menus["fileMenu"].aboutToShow.emit()
    assert not win.menu_actions["saveAlignMenuItem"].isEnabled()
    assert not win.sub_menus["importMenu"].menuAction().isEnabled()
    assert win.menu_actions["stopComputingMenuItem"].isEnabled()
    assert not win.fields["transX"].widget.isEnabled() and not win.arrows["Rot1L"].isEnabled()
    win.radioButtons["coronal"].click()                            # (a view control works)
    win.menu_actions["fineAlignmentMenuItem"].trigger()            # one at a time
    assert R.ALREADY_COMPUTING in win.warnings
    _wait_run(win, qtbot)
    e1 = corner_error(win.state.xform, pair["truth"], ISHAPE)
    assert e1 < e0 / 2, (e0, e1)
    assert win.fields["transX"].widget.isEnabled() and win.menu_actions[
        "saveAlignMenuItem"].isEnabled()
    assert not [w for w in QtWidgets.QApplication.topLevelWidgets()
                if isinstance(w, QtWidgets.QProgressDialog) and w.isVisible()]
    # File > Save Alignment writes the source's sform: volume sform * guiXform * xform
    win.menu_actions["saveAlignMenuItem"].trigger()
    hdr = nifti.read_header(os.fspath(pair["paths"]["inp"]))
    np.testing.assert_allclose(hdr.sform44, pair["vol_sform"] @ win.state.composed_xform,
                               atol=1e-4)
    assert os.path.isfile(pair["paths"]["inp"].with_suffix(".mat"))


def test_stop_computing(loaded, pair, qtbot, monkeypatch):
    win = loaded

    def slow(*args, **kwargs):                       # never converges: 0.3 voxel a step
        time.sleep(0.05)
        M = np.eye(4)
        M[0, 3] = 0.3
        return M
    monkeypatch.setattr(C, "est_motion3", slow)
    win.state.n_iter = 10000
    win.answers = ["No"]                             # Keep Computed Xform ? No
    win.menu_actions["fineAlignmentMenuItem"].trigger()
    qtbot.waitUntil(lambda: win.runner._loop_started, timeout=30000)
    qtbot.wait(200)
    win.menu_actions["stopComputingMenuItem"].trigger()
    assert R.CANCELLING in win.warnings
    _wait_run(win, qtbot, 30000)
    assert win.asked[-1] == ("Keep Computed Xform ?",
                             "Do you want to keep the newly computed xform ?")
    np.testing.assert_allclose(win.state.xform, pair["start"], atol=1e-5)
    assert not win.state.currently_computing_alignment


def test_the_wait_bars_cancel_stops_the_run(loaded, pair, qtbot, monkeypatch):
    win = loaded
    _endless_run(win, monkeypatch)
    win.answers = ["No"]
    win.menu_actions["fineAlignmentMenuItem"].trigger()
    qtbot.waitUntil(lambda: win.runner._loop_started, timeout=30000)
    (bar,) = [w for w in QtWidgets.QApplication.topLevelWidgets()
              if isinstance(w, QtWidgets.QProgressDialog) and w.isVisible()]
    assert bar.labelText() == R.PROGRESS_TEXT
    bar.canceled.emit()                              # (what its Cancel button emits)
    assert R.CANCELLING in win.warnings
    _wait_run(win, qtbot, 30000)
    assert win.asked[-1][0] == "Keep Computed Xform ?"
    np.testing.assert_allclose(win.state.xform, pair["start"], atol=1e-5)


def test_saving_and_loading_are_refused_during_a_run(loaded, pair, qtbot, monkeypatch):
    """Not only disabled in the menus: File > Save Alignment run anyway (a script) and the
    program's loads refuse while an alignment computes -- nothing is written or loaded."""
    win = loaded
    inp = pair["paths"]["inp"]
    before = open(inp, "rb").read()
    _endless_run(win, monkeypatch)
    win.menu_actions["fineAlignmentMenuItem"].trigger()
    qtbot.waitUntil(lambda: win.runner._loop_started, timeout=30000)
    assert win.run_menu_item("saveAlignMenuItem") is None
    assert "wait until the alignment is computed" in win.statusBar().currentMessage()
    assert win.load_destination(pair["paths"]["vol"]) is False
    assert win.load_source(inp) is False
    assert win.runner.busy
    win.answers = ["No"]
    win.run_menu_item("stopComputingMenuItem")
    _wait_run(win, qtbot, 30000)
    assert open(inp, "rb").read() == before and not inp.with_suffix(".mat").exists()


def test_the_runs_question_waits_while_a_modal_dialog_is_open(loaded, pair, qtbot,
                                                              monkeypatch):
    """MATLAB's 'Keep Computed Xform ?' does not open inside another modal dialog's event loop
    (the 'Stop it and close?' question, Preferences, a file dialog): it waits until that is
    closed."""
    win = loaded
    _endless_run(win, monkeypatch)
    win.menu_actions["fineAlignmentMenuItem"].trigger()
    qtbot.waitUntil(lambda: win.runner._loop_started, timeout=30000)
    other = QtWidgets.QDialog()
    with monkeypatch.context() as m:
        m.setattr(QtWidgets.QApplication, "activeModalWidget", staticmethod(lambda: other))
        win.run_menu_item("stopComputingMenuItem")
        worker = win.runner._thread
        qtbot.waitUntil(lambda: not worker.is_alive(), timeout=30000)    # (at the question)
        qtbot.wait(700)                                                  # (tried again)
        assert win.asked == [] and win.runner.busy
    win.answers = ["No"]
    _wait_run(win, qtbot, 30000)
    assert win.asked == [("Keep Computed Xform ?",
                          "Do you want to keep the newly computed xform ?")]
    np.testing.assert_allclose(win.state.xform, pair["start"], atol=1e-5)
    other.deleteLater()


def test_advanced_alignment_menu(loaded, pair, qtbot):
    win = loaded
    win.menu_actions["advancedAlignmentMenuItem"].trigger()
    (d,) = _top("Advanced Alignment Menu")
    assert not d.isModal()
    win.menu_actions["advancedAlignmentMenuItem"].trigger()        # the open one again
    assert _top("Advanced Alignment Menu") == [d]
    buttons = {b.text(): b for b in d.findChildren(QtWidgets.QPushButton)}
    buttons["Stop Computing"].click()
    assert win.warnings[-1] == "(mrAlignGUI) No Alignment Computation is running"
    d._set("robust", 0)                                            # a checkbox: at once
    assert win.state.robust_alignment is False
    d._set("robust", 1)
    buttons["Compute Coarse Alignment"].click()
    assert win.runner.busy and not buttons["Undo Last Alignment"].isEnabled()
    assert buttons["Stop Computing"].isEnabled()
    _wait_run(win, qtbot)
    assert buttons["Undo Last Alignment"].isEnabled()
    assert not np.allclose(win.state.xform, pair["start"], atol=1e-3)
    buttons["Undo Last Alignment"].click()
    np.testing.assert_allclose(win.state.xform, pair["start"], atol=1e-5)
    # a button's change shows in the window too (its refreshAlignDisplay: the fields, the image)
    edit = win.fields["transX"].widget
    edit.clear()
    qtbot.keyClicks(edit, "3")
    qtbot.keyClick(edit, Key.Key_Return)
    assert edit.text() == "3"
    buttons["Set Alignment to Identity"].click()
    qtbot.waitUntil(lambda: edit.text() == "0", timeout=5000)
    np.testing.assert_allclose(win.state.xform, np.eye(4))
    win.close()
    assert not _top("Advanced Alignment Menu")                     # closed with the window


# ----------------------------------------------------------------------------------------------
# Compute Alignment with > a program (align/external.py; not in mrAlignGUI.fig)
# ----------------------------------------------------------------------------------------------
_STAND_IN_FLIRT = '''\
import os, sys, time
args = sys.argv[1:]
if "-version" in args:
    print("FLIRT version 6.0 (a stand-in)")
    sys.exit(0)
if os.environ.get("MRPY_TEST_FLIRT") == "sleep":
    time.sleep(600)
value = lambda flag: args[args.index(flag) + 1]
rows = [[float(w) for w in line.split()] for line in open(value("-init")) if line.strip()]
rows[0][3] += 2.0                       # 2 mm along x, in FLIRT's own mm of the reference
with open(value("-omat"), "w") as f:
    for row in rows:
        f.write("  ".join(repr(v) for v in row) + "\\n")
'''


@pytest.fixture
def stand_in_fsl(tmp_path, monkeypatch):
    """An FSL installation under tmp_path that align/external.py finds through MRPY_FSLDIR. Its
    bin/flirt answers -version; a run writes the -init matrix shifted by 2 mm along x as its
    -omat -- or, with MRPY_TEST_FLIRT=sleep, does not end. Also the program's dialog: answered
    with its rows' defaults (``dialogs`` records title and rows), or cancelled when
    ``dialogs.cancel`` is set."""
    from types import SimpleNamespace

    from mrpytools.align import external as E
    from mrpytools.core.mlr import mlr
    from mrpytools.core.paramsinfo import defaults_of, parse_params_info
    from mrpytools.gui.alignwindow import AlignUI
    bin_dir = tmp_path / "fsl" / "bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "flirt").write_text(f"#!{sys.executable}\n" + _STAND_IN_FLIRT)
    (bin_dir / "flirt").chmod(0o755)
    monkeypatch.setenv("MRPY_FSLDIR", str(tmp_path / "fsl"))
    monkeypatch.delenv("MRPY_TEST_FLIRT", raising=False)
    E.clear_tool_cache()
    dialogs = SimpleNamespace(shown=[], cancel=False, said=[])

    def params_dialog(self, title, params_info, defaults=None, **kwargs):
        dialogs.shown.append((title, [row[0] for row in params_info], kwargs.get("modal")))
        return None if dialogs.cancel else defaults_of(parse_params_info(params_info))
    monkeypatch.setattr(AlignUI, "params_dialog", params_dialog)
    monkeypatch.setattr(mlr, "disp", lambda msg, *a, **k: dialogs.said.append(str(msg)))
    yield dialogs
    E.clear_tool_cache()


def _wait_bars():
    return [w for w in QtWidgets.QApplication.topLevelWidgets()
            if isinstance(w, QtWidgets.QProgressDialog) and w.isVisible()]


def test_compute_alignment_with_a_program(loaded, pair, qtbot, stand_in_fsl):
    """Compute Alignment with > FSL FLIRT: the program's dialog, the program run in the
    background from the alignment shown, its result in the alignment with Undo."""
    win = loaded
    start = pair["start"]
    warned = len(win.warnings)
    stand_in_fsl.cancel = True                       # the dialog cancelled: nothing runs
    win.menu_actions["flirtAlignmentMenuItem"].trigger()
    assert stand_in_fsl.shown == [("Compute Alignment with FSL FLIRT",
                                   ["dof", "cost", "search", "extraOptions", "keepFiles"], True)]
    assert not win.runner.busy
    np.testing.assert_allclose(win.state.xform, start, atol=1e-12)
    stand_in_fsl.cancel = False
    win.menu_actions["flirtAlignmentMenuItem"].trigger()
    assert win.runner.busy and len(stand_in_fsl.shown) == 2
    win.top_menus["fileMenu"].aboutToShow.emit()     # what would change the alignment waits
    assert not win.menu_actions["saveAlignMenuItem"].isEnabled()
    assert not win.fields["transX"].widget.isEnabled()
    _wait_run(win, qtbot, 60000)
    # the stand-in moved the source 2 mm along the reference's x, which FLIRT counts from the
    # other end of this destination (a positive determinant): 2 voxels of 1 mm towards -x
    want = start.copy()
    want[0, 3] -= 2.0
    np.testing.assert_allclose(win.state.xform, want, atol=1e-4)
    np.testing.assert_allclose(win.state.old_xform, start, atol=1e-12)
    assert win.state.xform_is_rigid_body and not win.state.currently_computing_alignment
    assert [win.fields[t].widget.text() for t in ("transX", "rotX")] == ["0", "0"]
    assert win.fields["transX"].widget.isEnabled() and not _wait_bars()
    said = " | ".join(stand_in_fsl.said)
    assert "FLIRT version 6.0 (a stand-in)" in said                  # the program found
    assert "Command (run in" in said and "-in source.nii -ref destination.nii" in said
    assert "at most 2.00 mm away from the previous one" in said
    # the program's last word stays in the status bar after the run (its other messages go)
    assert "at most 2.00 mm away from the previous one" in win.statusBar().currentMessage()
    assert len(win.warnings) == warned               # (no warning on the way)
    win.menu_actions["undoLastAlignmentMenuItem"].trigger()
    np.testing.assert_allclose(win.state.xform, start, atol=1e-12)


def test_stop_computing_ends_the_program(loaded, pair, qtbot, monkeypatch, stand_in_fsl):
    """Stop Computing while the program runs: the program is ended, the alignment is as it was,
    no question is asked; meanwhile another Compute refuses as MATLAB's does."""
    win = loaded
    monkeypatch.setenv("MRPY_TEST_FLIRT", "sleep")
    win.menu_actions["flirtAlignmentMenuItem"].trigger()
    qtbot.waitUntil(lambda: any(b.labelText().startswith("FSL FLIRT is running (0:")
                                for b in _wait_bars()), timeout=30000)
    assert win.state.currently_computing_alignment
    win.menu_actions["antsAlignmentMenuItem"].trigger()             # one at a time: no dialog
    assert win.warnings[-1] == R.ALREADY_COMPUTING and len(stand_in_fsl.shown) == 1
    win.menu_actions["stopComputingMenuItem"].trigger()
    assert win.warnings[-1] == R.CANCELLING
    _wait_run(win, qtbot, 30000)
    np.testing.assert_allclose(win.state.xform, pair["start"], atol=1e-12)
    assert win.state.old_xform is None and win.asked == []
    assert not win.state.currently_computing_alignment and not _wait_bars()
    assert any("was stopped: the alignment is unchanged" in t for t in stand_in_fsl.said)


def test_a_program_that_is_not_installed_says_where_it_looked(loaded, qtbot, monkeypatch,
                                                              stand_in_fsl):
    from mrpytools.align import external as E
    win = loaded
    warned = len(win.warnings)
    monkeypatch.setattr(E, "find_tool", lambda method: None)
    win.menu_actions["bbregisterAlignmentMenuItem"].trigger()
    assert not win.runner.busy and stand_in_fsl.shown == []         # no dialog
    assert len(win.warnings) == warned + 1
    text = win.warnings[-1]
    # what to do comes first: the status bar shows only a warning's beginning
    assert text.startswith("(externalAlignment) FreeSurfer bbregister: bbregister (FreeSurfer) "
                           "was not found -- set MRPY_FREESURFER_HOME to the folder that holds "
                           "bin/bbregister")


def test_check_alignment_windows(loaded, qtbot):
    win = loaded
    win.menu_actions["showMosaicMenuItem"].trigger()
    g = checkfig.open_check_alignment()
    assert g is not None and g.handle.window.isVisible()
    assert g.title.startswith("Check Alignment")
    g.dialog.accept()                                              # its OK
    assert g.closed and checkfig.open_check_alignment() is None
    win.menu_actions["jointHistogramMenuItem"].trigger()
    (gw,) = _top("Joint Histogram")
    handle = gw.handle
    qtbot.keyClick(gw.layout_widget, Key.Key_A)                    # 'Press a key to continue'
    qtbot.waitUntil(lambda: handle.closed, timeout=5000)


def test_check_alignments_buttons_wait_for_a_run(loaded, qtbot, monkeypatch):
    """An open Check Alignment window's three recompute buttons (checkAlignment in the window's
    thread, keeping corrected volumes) are disabled while an alignment computes."""
    win = loaded
    win.menu_actions["showMosaicMenuItem"].trigger()
    g = checkfig.open_check_alignment()
    labels = {label for _name, label, _c in checkfig.BUTTONS}

    def buttons():
        return [b for b in g.dialog.findChildren(QtWidgets.QPushButton) if b.text() in labels]
    assert len(buttons()) == 3 and all(b.isEnabled() for b in buttons())
    _endless_run(win, monkeypatch)
    win.menu_actions["fineAlignmentMenuItem"].trigger()
    assert win.runner.busy and not any(b.isEnabled() for b in buttons())
    win.answers = ["No"]
    win.run_menu_item("stopComputingMenuItem")
    _wait_run(win, qtbot, 30000)
    assert all(b.isEnabled() for b in buttons())
    g.close()


def test_talairach_tool(loaded, pair, qtbot):
    win = loaded
    win.menu_actions["setTalXform"].trigger()
    tool = T.current_tool()
    assert tool is not None and len([h for h in tool.handles if not h.closed]) == 3
    assert _top("Set Talairach Points")
    win.top_menus["talMenu"].aboutToShow.emit()
    assert not win.menu_actions["exportTal2Session"].isEnabled()
    tool.ok_pressed()
    assert T.current_tool() is None and all(h.closed for h in tool.handles)
    base = matfile.loadmat(os.fspath(pair["paths"]["vol"].with_suffix(".mat")))["base"]
    assert np.shape(base.vol2tal) == (4, 4)
    win.top_menus["talMenu"].aboutToShow.emit()
    assert win.menu_actions["exportTal2Session"].isEnabled()
    # Cancel closes its windows and saves nothing
    win.menu_actions["setTalXform"].trigger()
    tool = T.current_tool()
    tool.cancel()
    assert all(h.closed for h in tool.handles) and not _top("Set Talairach Points")


def test_a_new_destination_cancels_the_talairach_tool(loaded, pair, qtbot, monkeypatch):
    """The tool belongs to the destination it started on: loading another one cancels it
    (nothing saved); a cancelled file dialog, or the same destination loaded again, leaves it
    open."""
    win = loaded
    vol = pair["paths"]["vol"]
    win.menu_actions["setTalXform"].trigger()
    tool = T.current_tool()
    assert tool is not None
    monkeypatch.setattr(fileops, "get_path_str_dialog", lambda *a, **k: None)
    win.menu_actions["loadVolMenuItem"].trigger()                  # its dialog cancelled
    assert T.current_tool() is tool and not tool.ended
    assert win.load_destination(vol)                               # the same one again
    assert T.current_tool() is tool and not tool.ended
    other = vol.with_name("vol2.nii")
    shutil.copyfile(vol, other)
    assert win.load_destination(other)
    assert tool.ended and T.current_tool() is None and all(h.closed for h in tool.handles)
    assert not other.with_suffix(".mat").exists() and not vol.with_suffix(".mat").exists()


def test_read_only_refuses(qtbot, monkeypatch, pair):
    win = _make_window(qtbot, monkeypatch, read_only=True)
    try:
        assert win.load_destination(pair["paths"]["vol"])
        assert win.load_source(pair["paths"]["inp"])
        before = open(pair["paths"]["inp"], "rb").read()
        win.menu_actions["saveAlignMenuItem"].trigger()
        assert "Read-only" in win.warnings[-1]
        win.menu_actions["setBaseCoordinateFrameMenuItem"].trigger()
        assert "Read-only" in win.warnings[-1]
        win.menu_actions["setTalXform"].trigger()
        assert "Read-only" in win.warnings[-1] and T.current_tool() is None
        assert open(pair["paths"]["inp"], "rb").read() == before
        assert sorted(os.listdir(pair["paths"]["vol"].parent)) == ["inp.nii", "vol.nii"]
    finally:
        win.close()
    _check_no_errors(win)


# ----------------------------------------------------------------------------------------------
# closing
# ----------------------------------------------------------------------------------------------
def test_quit_saves_the_window_position(win, qtbot):
    from mrpytools.core import prefs
    from mrpytools.core.mlr import mlr
    ui = win.ui
    position = win.saved_position()
    cw, ch = win.fig_char
    own = win.fig_position()
    assert own[2] == pytest.approx(win.width() / cw)                # MATLAB's characters
    win.menu_actions["quitMenuItem"].trigger()
    assert win._closed and not win.isVisible() and mlr.ui is not ui
    prefs.reload_prefs()
    np.testing.assert_allclose(fileops.get_fig_loc("mrAlignGUI"), position)
    # the window's own width -- or the .fig's, when it is wider only because of its controls
    assert position[2] == pytest.approx(own[2]) or position[2] == pytest.approx(
        R.FIGURE_POSITION[2])


def test_quit_keeps_the_figs_size_when_the_window_is_only_at_its_least(win):
    """With MATLAB's character (~5 pixels wide) the .fig's 99.8 characters are narrower than the
    window's controls need: placed at the .fig's Position the window is wider than asked, and
    Quit saves the .fig's width (MATLAB's mrAlign keeps its size) unless the user widened it."""
    from mrpytools.core import prefs
    cw, ch = win.fig_char
    win.place(list(R.FIGURE_POSITION))
    saved = win.saved_position()
    if win.width() > R.FIGURE_POSITION[2] * cw + 2:                 # (held at its least width)
        assert saved[2] == pytest.approx(R.FIGURE_POSITION[2])
    else:
        assert saved[2] == pytest.approx(win.width() / cw)
    win.menu_actions["quitMenuItem"].trigger()
    prefs.reload_prefs()
    np.testing.assert_allclose(fileops.get_fig_loc("mrAlignGUI"), saved)


def test_the_applications_quit_is_file_quit(win, qtbot):
    """The application's Quit event (the Dock's Quit, Cmd-Q in a graph window) is File > Quit
    -- refused while a dialog waits for its answer."""
    from mrpytools.core import prefs
    app = QtWidgets.QApplication.instance()
    win._commands_running += 1                       # (a command's dialog waits for its answer)
    try:
        ev = QtCore.QEvent(QtCore.QEvent.Type.Quit)
        QtWidgets.QApplication.sendEvent(app, ev)
        assert not win._closed and win.isVisible() and not ev.isAccepted()
        assert "answer the dialog first" in win.statusBar().currentMessage()
    finally:
        win._commands_running -= 1
    position = win.saved_position()
    ev = QtCore.QEvent(QtCore.QEvent.Type.Quit)
    QtWidgets.QApplication.sendEvent(app, ev)
    assert win._closed and ev.isAccepted() and not win.isVisible()
    prefs.reload_prefs()
    np.testing.assert_allclose(fileops.get_fig_loc("mrAlignGUI"), position)


def test_quit_and_close_wait_for_any_modal_dialog(win, qtbot, monkeypatch):
    """A modal dialog runs its own event loop (another window's file dialog, an error box):
    neither File > Quit nor closing pulls the window out from under it."""
    other = QtWidgets.QDialog()
    with monkeypatch.context() as m:
        m.setattr(QtWidgets.QApplication, "activeModalWidget", staticmethod(lambda: other))
        assert win.run_menu_item("quitMenuItem") is False
        assert "answer the dialog first" in win.statusBar().currentMessage()
        win.close()
        assert not win._closed and win.isVisible()
    win.close()
    assert win._closed
    other.deleteLater()


def test_close_button_saves_nothing(win):
    from mrpytools.core import prefs
    win.close()
    prefs.reload_prefs()
    assert fileops.get_fig_loc("mrAlignGUI") is None


def test_closing_gives_mlr_ui_back_even_when_a_figure_fails_to_close(win, monkeypatch):
    """Whatever fails while the window closes, it gives back ``mlr.ui`` and its refresh hook
    (and removes its application event filter): nothing keeps pointing at a closed window."""
    from mrpytools.core.mlr import mlr
    ui = win.ui

    def broken():
        raise RuntimeError("a figure would not close")
    monkeypatch.setattr(ui, "close_figures", broken)
    win.close()
    assert win._closed and not win.isVisible()
    assert mlr.ui is not ui and win.state.refresh_hook is None


def test_closing_during_a_run_stops_it(loaded, pair, qtbot, monkeypatch):
    win = loaded

    def slow(*args, **kwargs):
        time.sleep(0.05)
        M = np.eye(4)
        M[1, 3] = 0.3
        return M
    monkeypatch.setattr(C, "est_motion3", slow)
    win.state.n_iter = 10000
    win.menu_actions["fineAlignmentMenuItem"].trigger()
    qtbot.waitUntil(lambda: win.runner._loop_started, timeout=30000)
    win.close()                                      # (not the user's click: no question)
    assert win._closed and not win.runner.busy and win.asked == []
    np.testing.assert_allclose(win.state.xform, pair["start"], atol=1e-5)
    qtbot.wait(200)                                  # what the worker still posted: ignored


def test_closing_in_the_runs_last_phase_keeps_its_alignment(loaded, pair, qtbot, monkeypatch):
    """Closed while the run corrects the volume at its new alignment (the iterations ended, the
    alignment kept): that alignment stays in the state (align/compute.py AlignmentRun.close),
    without the corrected volumes."""
    win = loaded
    M = np.eye(4)
    M[0, 3] = 0.05                                   # one iteration (displacement < 0.1)
    monkeypatch.setattr(C, "est_motion3", lambda *a, **k: M.copy())
    real_icc = nm.intensity_contrast_correction
    entered = threading.Event()
    runner = win.runner

    def icc(*args, **kwargs):                        # the last phase waits for the closing
        out = real_icc(*args, **kwargs)
        run = runner.run
        if run is not None and run._kept is not None and not entered.is_set():
            gen = runner._gen
            entered.set()
            t0 = time.monotonic()
            while runner._gen == gen and time.monotonic() - t0 < 30:
                time.sleep(0.005)
            if kwargs.get("disp") is not None:
                kwargs["disp"]("(the last correction's line)")
        return out
    monkeypatch.setattr(nm, "intensity_contrast_correction", icc)
    x0 = np.array(win.state.xform)
    want = x0 @ C.PERMUTE_M @ M @ C.PERMUTE_M
    win.menu_actions["fineAlignmentMenuItem"].trigger()
    qtbot.waitUntil(entered.is_set, timeout=60000)
    win.close()
    assert win._closed and not win.runner.busy and win.asked == []
    np.testing.assert_allclose(win.state.xform, want, atol=1e-9)
    np.testing.assert_allclose(win.runner.result, want, atol=1e-9)
    assert win.state.corrected_volume is None
    qtbot.wait(200)


def test_place_uses_the_figloc_in_characters(win):
    cw, ch = win.fig_char                           # MATLAB's character (align/runner.py)
    hint = win.minimumSizeHint()
    least_w = max(win.minimumWidth(), hint.width())
    least_h = max(win.minimumHeight(), hint.height())
    want = [10, 5, (least_w + 40) / cw, max(30.0, (least_h + 40) / ch)]   # (above its least)
    win.place(want)
    assert win.width() == pytest.approx(want[2] * cw, abs=2)
    assert win.height() == pytest.approx(want[3] * ch, abs=2)
    np.testing.assert_allclose(win.fig_position()[2:], want[2:], atol=0.5)
    np.testing.assert_allclose(win.saved_position(), win.fig_position())   # (not at its least)


# ----------------------------------------------------------------------------------------------
# the program
# ----------------------------------------------------------------------------------------------
def test_main_loads_the_files_given(qtbot, monkeypatch, pair):
    from mrpytools.align import app as A
    from mrpytools.core.ui import reset_logging
    from mrpytools.gui.alignwindow import AlignWindow
    _record_errors(monkeypatch)
    seen = {}

    def fake_exec(*args):
        (w,) = [x for x in QtWidgets.QApplication.topLevelWidgets()
                if isinstance(x, AlignWindow) and x.isVisible()]
        seen["title"] = w.windowTitle()
        seen["read_only"] = w.state.read_only
        seen["image"] = w.imageView.image() is not None or w._refresh_timer.isActive()
        w.close()
        return 0
    monkeypatch.setattr(A, "_exec", fake_exec)
    app = QtWidgets.QApplication.instance()
    name = app.applicationName()
    previous = QtCore.qInstallMessageHandler(None)
    try:
        assert A.main(["--read-only", os.fspath(pair["paths"]["vol"]),
                       os.fspath(pair["paths"]["inp"])]) == 0
    finally:
        QtCore.qInstallMessageHandler(previous)
        reset_logging()
        app.setApplicationName(name)
        for w in QtWidgets.QApplication.topLevelWidgets():     # (closed even if main failed)
            if isinstance(w, AlignWindow) and not w._closed:
                w.close()
    assert seen == {"title": "mrAlign: inp.nii -> vol.nii", "read_only": True, "image": True}
