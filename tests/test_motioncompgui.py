"""Tests for the dedicated dialogs of Analysis > Motion Compensation and Average Time Series, Qt-free:
selectCropRegion's steps (plot/cropregion.py), the per-scan rows and the crop button of
motionCompGUImrParams (analysis/motioncompgui.py through analysis/motioncomp.py's dialog), and
averageTSeriesGUI's handles and callbacks (analysis/averagegui.py). The Qt views are in
tests/test_gui.py (the last tests)."""

import math

import numpy as np
import pytest

from _session_factory import make_session
from mrpytools.analysis import average as avg
from mrpytools.analysis import motioncomp as mc
from mrpytools.analysis.average import average_tseries
from mrpytools.analysis.averagegui import NEW_GROUP, AverageGuiModel
from mrpytools.analysis.motioncompgui import MotionCompDialogState
from mrpytools.core.mlr import mlr
from mrpytools.core.ui import FieldCallbacks
from mrpytools.core.view import view_get
from mrpytools.io.tseries import load_tseries
from mrpytools.plot import cropregion as CR
from mrpytools.plot.cropregion import CropSelector, crop_region, get_array_dimensions, slice_image


# ==================================================================== selectCropRegion
def test_get_array_dimensions_is_matlabs():
    """getArrayDimensions.m: the first i whose ratio i / ceil(n / i) exceeds maxRatio gives
    [i - 1, ceil(n / (i - 1))] (at least one row); no such i gives [n, 1]."""
    assert get_array_dimensions(30, 0.75) == (4, 8)          # 5/6 > .75 at i = 5
    assert get_array_dimensions(4, 0.75) == (1, 4)           # 2/2 > .75 at i = 2
    assert get_array_dimensions(1, 0.75) == (1, 1)
    assert get_array_dimensions(9, 0.75) == (2, 5)           # 3/3 > .75 at i = 3
    assert get_array_dimensions(5, 5.0) == (5, 1)            # none exceeds 5: [n, 1]
    m, n = get_array_dimensions(84, 0.4)
    assert m * n >= 84 and m / n < 0.4 * 1.5


@pytest.mark.parametrize("slice_dim, first, last, dims, expect", [
    # clicks (x column, y row) (7.4, 8.7) and (2.6, 2.2): rounded 7, 9 / 3, 2 and sorted: x 3..7, y 2..9
    (2, 2, 4, (12, 10, 5), [[2, 3, 2], [9, 7, 4]]),          # [y0 x0 first; y1 x1 last]
    (1, 1, 3, (12, 4, 10), [[2, 1, 3], [9, 3, 7]]),          # [y0 first x0; y1 last x1]
    (0, 2, 2, (4, 12, 10), [[2, 2, 3], [2, 9, 7]]),          # [first y0 x0; last y1 x1]
])
def test_crop_region_orders_the_dimensions(slice_dim, first, last, dims, expect):
    out = crop_region(dims, slice_dim, first, last, [7.4, 2.6], [8.7, 2.2])
    assert out.tolist() == expect and out.shape == (2, 3)


def test_crop_region_clamps_to_the_image():
    out = crop_region((12, 10, 5), 2, 1, 5, [-3.0, 99.0], [0.2, 40.0])
    assert out.tolist() == [[1, 1, 1], [12, 10, 5]]           # y -> rows (12), x -> columns (10)


def _volume(dims, seed=0):
    return np.random.default_rng(seed).random(dims) + 1.0


def _centre(sel, k):
    """The display coordinates (x, y) of the middle of montage tile ``k`` (1-based)."""
    geo = sel._geo
    r, c = divmod(k - 1, geo["n"])
    return c * geo["cell_w"] + (geo["tw"] + 1) / 2, r * geo["cell_h"] + (geo["th"] + 1) / 2


def _last_figure(ui):
    return ui.figures[-1]


def test_the_same_tile_twice_writes_last_then_first_on_it(headless_ui):
    """selectCropRegion.m:85-87: the first text becomes 'Last slice' and 'First slice' is written
    over it at the same place."""
    sel = CropSelector(_volume((12, 10, 5)))
    h = sel.start()
    h.click(0, *_centre(sel, 3))
    spec = h.click(0, *_centre(sel, 3))
    assert (sel.first, sel.last) == (3, 3)
    texts = spec.panels[0].texts
    assert [t.text for t in texts] == ["Last", "slice", "First", "slice"]
    assert (texts[0].x, texts[0].y) == (texts[2].x, texts[2].y)


def test_the_steps_of_selectcropregion(headless_ui):
    """First slice, last slice, an image, the two corners, Yes: the crop region MATLAB's
    selectCropRegion returns -- [y0 x0 first; y1 x1 last] on a volume whose smallest dimension is
    the third."""
    vol = _volume((12, 10, 5))
    done = []
    sel = CropSelector(vol, on_done=done.append)
    assert sel.slice_dim == 2 and sel.n_images == 5 and sel.a_size == (12, 10)
    h = sel.start()
    assert h.spec.name == "Click on the first slice." and h.name == CR.WINDOW_NAME
    (panel,) = h.spec.panels
    assert panel.tag == "montage" and panel.equal and panel.axis_off and not panel.texts
    geo = sel._geo
    assert geo["m"] * geo["n"] >= 5 and panel.image.data.shape == (geo["m"] * geo["cell_h"],
                                                                   geo["n"] * geo["cell_w"])
    # the tiles are scaled one by one (imagesc each): the data of a tile reaches 0 and 1
    x, y = _centre(sel, 2)
    t = panel.image.data[int(y) - geo["th"] // 2:int(y) + geo["th"] // 2, int(x) - geo["tw"] // 2:int(x) + geo["tw"] // 2]
    assert np.nanmin(t) < 0.2 and np.nanmax(t) > 0.8
    # a click in the gap between two tiles does nothing
    assert sel.tile_at(geo["tw"] + 1, 1.0) is None and h.click(0, geo["tw"] + 1, 1.0) is None
    # a click on slice 4: the first slice; the window's name asks for the last one, 'First slice'
    spec = h.click(0, *_centre(sel, 4))
    assert spec.name == "Click on the last slice." and sel.first == 4
    assert [t.text for t in spec.panels[0].texts] == ["First", "slice"]
    assert all(t.color == (0.0, 1.0, 0.0) for t in spec.panels[0].texts)
    # a click before the first one makes it the first and the earlier first the last
    spec = h.click(0, *_centre(sel, 2))
    assert (sel.first, sel.last) == (2, 4) and spec.name == "Click on an image to crop."
    assert [t.text for t in spec.panels[0].texts] == ["First", "slice", "Last", "slice"]
    spec = h.click(0, *_centre(sel, 3))
    assert sel.slice_num == 3 and spec.name == "Crop the image." and spec.panels[0].tag == "slice"
    # the slice shown whole, 12 rows x 10 columns, clicks in its own coordinates
    assert spec.panels[0].image.data.shape == (12, 10)
    spec = h.click(0, 7.4, 8.7)                                   # (x column, y row)
    assert [t.style for t in spec.panels[0].traces] == ["circles"]
    spec = h.click(0, 2.6, 2.2)
    assert sel.stage == "confirm" and spec.name == "Confirm crop"
    assert sel.crop.tolist() == [[2, 3, 2], [9, 7, 4]]            # y 2..9, x 3..7, slices 2..4
    assert spec.panels[0].title == "Does this look OK?"
    assert [p.tag for p in spec.panels] == ["montage", "yes", "no", "cancel"]
    # the montage shows the cropped volume: 3 slices of 8 x 5
    assert sel._geo["th"] == 8 and sel._geo["tw"] == 5 and sel._geo["m"] * sel._geo["n"] >= 3
    assert done == []
    assert h.click(1, 0.5, 0.5) is None                           # Yes
    assert done and done[0].tolist() == [[2, 3, 2], [9, 7, 4]] and h.closed and sel.finished
    assert sel.result.dtype == float
    # a click after the end does nothing
    assert sel.click(0, 1, 1) is None


def test_a_click_beyond_the_last_tile_does_nothing(headless_ui):
    sel = CropSelector(_volume((12, 10, 7)))       # 7 slices in a 2 x 4 grid: the eighth tile is empty
    sel.start()
    assert (sel._geo["m"], sel._geo["n"]) == (2, 4)
    assert sel.tile_at(*_centre(sel, 7)) == 7 and sel.tile_at(*_centre(sel, 8)) is None


def test_no_starts_again_and_cancel_gives_the_whole_volume(headless_ui):
    vol = _volume((4, 9, 8))                      # the smallest dimension is the first
    done = []
    sel = CropSelector(vol, on_done=done.append)
    assert sel.slice_dim == 0 and sel.a_size == (9, 8)
    h = sel.start()
    for k in (1, 3):
        h.click(0, *_centre(sel, k))
    h.click(0, *_centre(sel, 2))
    assert sel.slice_num == 2
    h.click(0, 2.0, 3.0)
    h.click(0, 6.0, 7.0)
    assert sel.crop.tolist() == [[1, 3, 2], [3, 7, 6]]            # [first y0 x0; last y1 x1]
    # No: 'Repeating crop', back to the first slice with nothing chosen
    spec = h.click(2, 0.5, 0.5)
    assert "Repeating crop" in headless_ui.messages
    assert spec.name == "Click on the first slice." and sel.first == 0 and sel.crop is None
    assert not done and not h.closed
    for k in (2, 4):
        h.click(0, *_centre(sel, k))
    h.click(0, *_centre(sel, 4))
    h.click(0, 1.0, 1.0)
    h.click(0, 8.0, 9.0)                                          # the whole image: x -> 8, y -> 9
    assert sel.crop.tolist() == [[2, 1, 1], [4, 9, 8]]
    # Cancel: the whole volume, as MATLAB returns it ('Crop aborted')
    assert h.click(3, 0.5, 0.5) is None
    assert "Crop aborted" in headless_ui.messages
    assert done[0].tolist() == [[1, 1, 1], [4, 9, 8]] and h.closed


def test_closing_the_window_ends_with_no_result(headless_ui):
    done = []
    sel = CropSelector(_volume((6, 6, 3)), on_done=done.append)
    h = sel.start()
    h.window_closed()
    assert done == [None] and sel.finished and sel.result is None
    # closing the selector (the dialog it belongs to ended) closes its window, once
    done.clear()
    sel2 = CropSelector(_volume((6, 6, 3)), on_done=done.append)
    h2 = sel2.start()
    sel2.close()
    assert h2.closed and done == [None]
    sel2.close()
    assert done == [None]


def test_a_new_selector_replaces_the_one_in_the_named_window(headless_ui):
    first, second = [], []
    a = CropSelector(_volume((6, 6, 3)), on_done=first.append)
    a.start()
    b = CropSelector(_volume((6, 6, 3)), on_done=second.append)
    b.start()
    assert first == [None] and second == [] and a.finished and not b.finished


def test_decimated_tiles_still_map_to_their_slices(headless_ui):
    """A big volume's tiles are decimated (a 256-slice volume would be 65536 pixels wide): the
    image stays within max_pixels and a click in the middle of a tile finds its slice."""
    vol = _volume((40, 36, 9))
    sel = CropSelector(vol, max_pixels=40)
    h = sel.start()
    geo = sel._geo
    assert geo["stride"] > 1 and max(h.spec.panels[0].image.data.shape) <= 40
    for k in (1, 5, 9):
        assert sel.tile_at(*_centre(sel, k)) == k
    assert sel.tile_at(0.0, 0.0) is None


def test_the_volume_must_be_3d(headless_ui, monkeypatch):
    warned, done = [], []
    monkeypatch.setattr(mlr, "warn", warned.append)
    with pytest.raises(ValueError, match="3-D"):
        CropSelector(np.zeros((4, 4)))
    assert CR.select_crop_region(None, done.append) is None
    assert warned == ["(selectCropRegion) The source volume is empty"] and done == [None]


def test_slice_image_is_the_squeezed_slice():
    v = np.arange(24.0).reshape(2, 3, 4)
    assert slice_image(v, 0, 1).shape == (3, 4) and slice_image(v, 1, 2).shape == (2, 4)
    assert slice_image(v, 2, 3).shape == (2, 3)
    np.testing.assert_array_equal(slice_image(v, 1, 2), v[:, 2, :])


# ==================================================================== a session
DIMS = (24, 26, 10)
T = 6


@pytest.fixture
def sess3(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    base = rng.standard_normal(DIMS + (T,)).astype(np.float32)
    datas = [base * (k + 1) + 10 * k for k in range(3)]
    v = make_session(str(tmp_path / "s"), datas, junk=1, monkeypatch=monkeypatch)
    yield v, datas
    mlr.reset()


# ==================================================================== averageTSeriesGUI
def test_the_model_starts_as_averagetseriesguis_openingfcn(sess3):
    m = AverageGuiModel("Raw")
    assert m.n_scans == 3 and m.scan == 1 and m.scan_text == "1" and m.description_text == "scan1"
    assert m.ave_groups == [NEW_GROUP, "Raw", "Averages"] and m.ave_group_name == "Averages"
    assert m.interp_method == "nearest" and m.interp_methods[:2] == ["nearest", "linear"]
    assert m.base_scans == ["1", "2", "3"] and m.base_scan == 1
    assert m.include.tolist() == [1, 1, 1] and m.shift.tolist() == [0, 0, 0]
    assert m.include_checked and m.shift_text == "0" and not m.reverse_checked
    # seeded from params: a scan list of 2 and 3 with their shifts, an own group
    p = avg.average_reconcile_params("Raw", None, scan_list=[2, 3])
    p.shiftList = np.array([[4.0, -2.0]])
    p.reverseList = np.array([[0.0, 1.0]])
    p.aveGroupName, p.interpMethod, p.baseScan = "Mine", "linear", 3.0
    m = AverageGuiModel("Raw", p)
    assert m.include.tolist() == [0, 1, 1] and m.shift.tolist() == [0, 4, -2]
    assert m.reverse.tolist() == [0, 0, 1] and m.ave_groups[-1] == "Mine" and m.ave_group_name == "Mine"
    assert m.interp_method == "linear" and m.base_scan == 3
    assert m.description == "Average from Raw of scans: 2  3"
    with pytest.raises(ValueError, match="group Nope not found"):
        AverageGuiModel("Nope")
    with pytest.raises(ValueError, match="either params or groupName"):
        AverageGuiModel(None)


def test_the_scan_controls(sess3):
    m = AverageGuiModel("Raw")
    assert m.backward() == 1 and m.forward() == 2 and m.forward() == 3 and m.forward() == 3
    assert m.scan_text_edited("2.6") == 3 and m.scan_text_edited("0") == 1
    assert m.scan_text_edited("7") == 3
    # text that is no number: scan 1 (min(max(1, NaN), nScans))
    m.set_scan(2)
    assert m.scan_text_edited("abc") == 1
    # include / shift / reverse belong to the scan shown
    m.set_scan(2)
    m.include_toggled(False)
    m.reverse_toggled(True)
    assert m.shift_text_edited(" 3.4 ") == "3" and m.shift[1] == 3
    assert m.shift_text_edited("2.5") == "3"                     # round: halves away from zero
    assert m.shift_text_edited("-2.5") == "-3"
    # text that is no number puts the old shift back (MATLAB stores NaN)
    assert m.shift_text_edited("oops") == "-3" and m.shift[1] == -3
    assert m.include.tolist() == [1, 0, 1] and m.reverse.tolist() == [0, 1, 0]
    m.set_scan(1)
    assert m.include_checked and m.shift_text == "0" and not m.reverse_checked
    m.set_scan(2)
    assert not m.include_checked and m.shift_text == "-3" and m.reverse_checked
    # Copy: this scan's settings for every scan
    m.copy()
    assert m.include.tolist() == [0, 0, 0] and m.shift.tolist() == [-3, -3, -3]
    assert m.reverse.tolist() == [1, 1, 1]


def test_the_ave_group_popup(sess3):
    m = AverageGuiModel("Raw")
    assert m.select_ave_group(1) == 1 and m.ave_group_name == "Raw"
    # 'New' with Cancel, or an empty name, leaves the group selected before (MATLAB keeps 'New')
    assert m.select_ave_group(0, lambda: None) == 1
    assert m.select_ave_group(0, lambda: "   ") == 1 and m.select_ave_group(0) == 1
    assert m.ave_groups == [NEW_GROUP, "Raw", "Averages"]
    # a name: added to the list and selected
    assert m.select_ave_group(0, lambda: "Mean2") == 3 and m.ave_group_name == "Mean2"
    assert m.ave_groups == [NEW_GROUP, "Raw", "Averages", "Mean2"]
    # a name of a group in the list selects that one
    assert m.select_ave_group(0, lambda: "Averages") == 2 and len(m.ave_groups) == 4
    m.select_ave_group(3)
    assert m.params().aveGroupName == "Mean2"


def test_params_are_the_outputfcn(sess3):
    m = AverageGuiModel("Raw")
    m.set_scan(2)
    m.include_toggled(False)
    m.set_scan(3)
    m.shift_text_edited("2")
    m.reverse_toggled(True)
    m.select_base_scan(3)
    m.select_interp_method("linear")
    p = m.params()
    np.testing.assert_array_equal(p.scanList, [[1, 3]])
    np.testing.assert_array_equal(p.shiftList, [[0, 2]])
    np.testing.assert_array_equal(p.reverseList, [[0, 1]])
    assert list(np.ravel(p.tseriesfiles)) == ["run01.nii", "run03.nii"]
    assert p.baseScan == 3 and p.groupName == "Raw" and p.aveGroupName == "Averages"
    assert p.interpMethod == "linear" and p.fileName is None
    assert p.description == "Average from Raw of scans: 1  3"     # the default description follows the list
    # an own description stays
    m2 = AverageGuiModel("Raw", avg.average_reconcile_params("Raw", None))
    m2.description = "mine"
    assert m2.params().description == "mine"
    m.cancel()
    assert m.params() is None
    # nothing included: an empty list (the driver says so)
    m3 = AverageGuiModel("Raw")
    for s in (1, 2, 3):
        m3.set_scan(s)
        m3.include_toggled(False)
    assert np.size(m3.params().scanList) == 0


def test_average_dialog_runs_the_window_and_the_driver_the_params(sess3, headless_ui, monkeypatch):
    v, datas = sess3
    seen = {}

    def gui(model):
        seen["model"] = model
        model.set_scan(2)
        model.include_toggled(False)                      # the average of scans 1 and 3
        return True
    monkeypatch.setattr(headless_ui, "average_gui", gui, raising=False)
    p = average_tseries(v)
    np.testing.assert_array_equal(p.scanList, [[1, 3]])
    g = view_get(v, "groupNum", "Averages")
    ave = load_tseries(v, 1, None, None, None, None, "double", g)
    ts = [d[..., 1:].astype(float) for d in datas]
    np.testing.assert_allclose(ave, (ts[0] + ts[2]) / 2, rtol=1e-6)
    assert seen["model"].group_name == "Raw"


def test_average_dialog_cancel_and_nothing_selected(sess3, headless_ui, monkeypatch):
    v, _ = sess3
    monkeypatch.setattr(headless_ui, "average_gui", lambda model: False, raising=False)
    assert average_tseries(v) is None
    assert "averageTSeries cancelled" in headless_ui.messages
    assert view_get(v, "groupNames") == ["Raw"]

    def none_selected(model):
        for s in (1, 2, 3):
            model.set_scan(s)
            model.include_toggled(False)
        return True
    monkeypatch.setattr(headless_ui, "average_gui", none_selected, raising=False)
    warned = []
    monkeypatch.setattr(mlr, "warn", warned.append)
    assert average_tseries(v) is None
    assert warned == ["(averageTSeries) No scans selected to average"]
    assert view_get(v, "groupNames") == ["Raw"]               # nothing made, nothing saved


def test_the_popup_offers_the_methods_that_warp(monkeypatch):
    assert avg.warp_methods()[:2] == ["nearest", "linear"]
    real = avg.warp_affine3

    def partial(inp, A, bad, B, method, *a):
        if method in ("cubic", "spline"):
            raise NotImplementedError(method)
        return real(inp, A, bad, B, method, *a)
    monkeypatch.setattr(avg, "warp_affine3", partial)
    assert avg.warp_methods() == ["nearest", "linear"]


# ==================================================================== motionCompGUImrParams
class FakeParamsDialog:
    """What QtUI's modal parameter dialog does with the callbacks of a paramsInfo (gui/dialogs.py
    params_dialog -> core/ui.py FieldCallbacks + QtUI.params_set -> ParamsDialog.set_values): the
    values start at ``defaults``; ``edit(name, value)`` is a user edit that runs the field
    callbacks of what changed; ``push(name)`` presses a push button; ``mlr.ui.params_set`` (a
    callback's mrParamsSet) changes the values without a callback."""

    def __init__(self, info, defaults, monkeypatch):
        from mrpytools.core.paramsinfo import defaults_of, parse_params_info
        self.params = parse_params_info(info)
        self.values = defaults_of(self.params)
        self.values.update(defaults)
        self.fields = FieldCallbacks(info, self.values)
        self.set_calls = []
        monkeypatch.setattr(mlr.ui, "params_set", self._params_set, raising=False)

    def _params_set(self, values):
        self.set_calls.append(dict(values))
        self.values.update({k: v for k, v in values.items() if k in self.values})
        self.fields.seen(self.values)

    def edit(self, name, value):
        self.values[name] = value
        self.fields(self.values)

    def push(self, name):
        p = next(p for p in self.params if p.name == name)
        assert p.kind == "pushbutton"
        return p.callback(dict(self.values)) if p.pass_params else p.callback()


def _run_dialog(v, monkeypatch, script, **kw):
    """motion_comp_dialog with ``script(dialog)`` for the user; returns (params, dialog)."""
    box = {}

    def params_dialog(title, info, defaults=None, **kwargs):
        box["info"], box["title"] = info, title
        dlg = FakeParamsDialog(info, defaults or {}, monkeypatch)
        box["dlg"] = dlg
        script(dlg)
        return dict(dlg.values)
    monkeypatch.setattr(mlr, "params_dialog", params_dialog)
    p = mc.motion_comp_dialog(v, "Raw", None, **kw)
    return p, box


def test_the_rows_are_motioncompguimrparams(sess3, monkeypatch):
    v, _ = sess3
    p, box = _run_dialog(v, monkeypatch, lambda dlg: None)
    names = [e[0] for e in box["info"]]
    assert names == ["motionCompGroupName", "interpMethod", "baseScan", "baseFrame", "niters",
                     "sliceTimeCorrection", "sliceTimeString", "driftCorrection", "tSmooth",
                     "gradIntensityCorrection", "crop", "robust", "include", "scanNum",
                     "tseriesfiles", "descriptions"]
    assert box["title"] == "Set motionComp parameters"
    from mrpytools.core.paramsinfo import parse_params_info
    rows = {q.name: q for q in parse_params_info(box["info"])}
    assert rows["crop"].kind == "pushbutton" and rows["crop"].button_string == "Set crop region"
    assert rows["crop"].contingent == "gradIntensityCorrection" and rows["crop"].pass_params
    assert rows["robust"].contingent == "gradIntensityCorrection" and rows["robust"].kind == "checkbox"
    assert all(rows[n].grouped and rows[n].contingent == "scanNum"
               for n in ("include", "tseriesfiles", "descriptions"))
    assert rows["scanNum"].minmax == (1.0, 3.0) and rows["scanNum"].incdec == (-1.0, 1.0)
    assert rows["tseriesfiles"].editable is False and rows["descriptions"].editable is False
    # untouched: every scan, no crop, MATLAB's reconcile defaults
    np.testing.assert_array_equal(p.targetScans, [[1, 2, 3]])
    assert p.crop is None and p.baseFrame == "first" and p.motionCompGroupName == "MotionComp"
    assert list(np.ravel(p.tseriesfiles)) == ["run01.nii", "run02.nii", "run03.nii"]
    assert list(np.ravel(p.descriptions)) == [f"motion comp of Raw scan {s}: scan{s}" for s in (1, 2, 3)]
    # the interpolation popup offers what warps
    interp = next(e for e in box["info"] if e[0] == "interpMethod")
    assert interp[1][0] == "linear" and set(interp[1]) <= set(mc.INTERP_METHODS)


def test_the_scan_selector_shows_each_scans_rows(sess3, monkeypatch):
    v, _ = sess3

    def script(dlg):
        assert dlg.values["include"] and dlg.values["tseriesfiles"] == "run01.nii"
        dlg.edit("scanNum", 2.0)                     # shows scan 2's rows ...
        assert dlg.set_calls[-1] == {"include": 1, "tseriesfiles": "run02.nii",
                                     "descriptions": "motion comp of Raw scan 2: scan2"}
        dlg.edit("include", 0)                       # ... clear its include box
        dlg.edit("scanNum", 3.0)
        assert dlg.values["tseriesfiles"] == "run03.nii" and dlg.values["include"] == 1
        dlg.edit("scanNum", 1.0)
        dlg.edit("include", 0)                       # scan 1 out, too
        dlg.edit("scanNum", 2.0)
        assert dlg.values["include"] == 0            # (scan 2 is still out)
        dlg.edit("include", 1)                       # and back in
        dlg.edit("scanNum", 3.0)
    p, _ = _run_dialog(v, monkeypatch, script)
    np.testing.assert_array_equal(p.targetScans, [[2, 3]])
    assert list(np.ravel(p.tseriesfiles)) == ["run02.nii", "run03.nii"]
    assert list(np.ravel(p.descriptions)) == ["motion comp of Raw scan 2: scan2",
                                              "motion comp of Raw scan 3: scan3"]


def test_the_include_box_of_the_scan_left_on_is_kept(sess3, monkeypatch):
    """OK with the include box of the scan shown edited: that edit counts (the dialog's values)."""
    v, _ = sess3
    p, _ = _run_dialog(v, monkeypatch, lambda dlg: dlg.edit("include", 0))
    np.testing.assert_array_equal(p.targetScans, [[2, 3]])
    # a dialog that answers without running callbacks (a script's stand-in): the values rule
    monkeypatch.setattr(mlr, "params_dialog", lambda t, i, d=None, **k: dict(d, scanNum=3.0, include=0))
    p = mc.motion_comp_dialog(v, "Raw", None)
    np.testing.assert_array_equal(p.targetScans, [[1, 2]])


def test_the_scan_list_seeds_the_includes_and_is_checked(sess3, monkeypatch):
    v, _ = sess3
    p = mc.motion_comp_dialog(v, "Raw", None, default_params=True, scan_list=[2])
    np.testing.assert_array_equal(p.targetScans, [[2]])
    assert list(np.ravel(p.tseriesfiles)) == ["run02.nii"]
    with pytest.raises(ValueError, match="scanList include scans that do not exist"):
        mc.motion_comp_dialog(v, "Raw", None, default_params=True, scan_list=[0, 4])
    # a dialog seeded from params with some targets: the others show MATLAB's own description
    q = mc.motion_comp_reconcile_params("Raw")
    q.targetScans = np.array([[1.0, 3.0]])
    q.tseriesfiles = np.array([["run01.nii", "run03.nii"]], dtype=object)
    q.descriptions = np.array([["d1", "d3"]], dtype=object)
    state = MotionCompDialogState("Raw", 1, 3, q)
    assert state.include.tolist() == [1, 0, 1]
    assert state.descriptions == ["d1", "Motion compensation of Raw scan 2", "d3"]


def test_set_crop_region_picks_on_the_base_scans_first_frame(sess3, monkeypatch, headless_ui):
    v, datas = sess3
    box = {}

    def script(dlg):
        dlg.edit("gradIntensityCorrection", 1)
        dlg.edit("baseScan", 2.0)
        dlg.push("crop")                               # the picker opens on scan 2's first frame
        h = headless_ui.current_figure(CR.WINDOW_NAME)
        box["h"] = h
        assert h.spec.name == "Click on the first slice."
        sel = h.spec.on_click.__self__
        assert isinstance(sel, CropSelector) and sel.dims == DIMS[:3] and sel.slice_dim == 2
        np.testing.assert_allclose(sel.volume, datas[1][..., 0], rtol=1e-6)    # (loadTSeries: frame 1)
        for k in (2, 7):
            h.click(0, *_centre(sel, k))
        h.click(0, *_centre(sel, 4))
        h.click(0, 4.0, 5.0)
        h.click(0, 20.0, 18.0)
        h.click(1, 0.5, 0.5)                           # Yes
        assert h.closed
    p, _ = _run_dialog(v, monkeypatch, script)
    assert p.gradIntensityCorrection == 1 and p.baseScan == 2
    assert p.crop.tolist() == [[5, 4, 2], [18, 20, 7]]          # [y0 x0 first; y1 x1 last]
    assert p.crop.shape == (2, 3)


def test_a_picker_still_open_at_ok_is_closed_and_the_old_crop_kept(sess3, monkeypatch, headless_ui):
    v, _ = sess3
    q = mc.motion_comp_reconcile_params("Raw")
    q.crop = np.array([[3.0, 3, 3], [20, 20, 8]])
    box = {}

    def params_dialog(title, info, defaults=None, **kw):
        dlg = FakeParamsDialog(info, defaults or {}, monkeypatch)
        dlg.push("crop")                               # (the user never finishes the picker)
        box["h"] = headless_ui.current_figure(CR.WINDOW_NAME)
        return dict(dlg.values)                        # OK
    monkeypatch.setattr(mlr, "params_dialog", params_dialog)
    p = mc.motion_comp_dialog(v, "Raw", q)
    assert box["h"].closed and p.crop.tolist() == [[3, 3, 3], [20, 20, 8]]


def test_a_failed_volume_load_is_reported_and_the_dialog_goes_on(sess3, monkeypatch):
    v, _ = sess3
    from mrpytools.analysis import motioncompgui as mcg
    reported = []
    monkeypatch.setattr(mcg, "report_error", lambda e, ctx=None, **kw: reported.append((e, ctx)))

    def boom(*a, **k):
        raise OSError("cannot read the scan")
    monkeypatch.setattr(mcg, "load_tseries", boom)
    q = mc.motion_comp_reconcile_params("Raw")
    q.crop = np.array([[3.0, 3, 3], [20, 20, 8]])
    box = {}

    def params_dialog(title, info, defaults=None, **kw):
        dlg = FakeParamsDialog(info, defaults or {}, monkeypatch)
        box["ret"] = dlg.push("crop")                  # does not raise
        return dict(dlg.values)
    monkeypatch.setattr(mlr, "params_dialog", params_dialog)
    p = mc.motion_comp_dialog(v, "Raw", q)
    assert len(reported) == 1 and isinstance(reported[0][0], OSError)
    assert p.crop.tolist() == [[3, 3, 3], [20, 20, 8]]     # the crop it had


def test_the_crop_aborted_by_cancel_is_the_whole_volume(sess3, monkeypatch, headless_ui):
    v, _ = sess3

    def script(dlg):
        dlg.push("crop")
        h = headless_ui.current_figure(CR.WINDOW_NAME)
        sel = h.spec.on_click.__self__
        for k in (1, 2):
            h.click(0, *_centre(sel, k))
        h.click(0, *_centre(sel, 1))
        h.click(0, 3.0, 3.0)
        h.click(0, 5.0, 5.0)
        h.click(3, 0.5, 0.5)                           # Cancel in 'Does this look OK?'
    p, _ = _run_dialog(v, monkeypatch, script)
    assert p.crop.tolist() == [[1, 1, 1], list(DIMS)]


def test_cancel_returns_none_and_closes_the_picker(sess3, monkeypatch, headless_ui):
    v, _ = sess3
    box = {}

    def params_dialog(title, info, defaults=None, **kw):
        dlg = FakeParamsDialog(info, defaults or {}, monkeypatch)
        dlg.push("crop")
        box["h"] = headless_ui.current_figure(CR.WINDOW_NAME)
        return None                                    # Cancel
    monkeypatch.setattr(mlr, "params_dialog", params_dialog)
    assert mc.motion_comp_dialog(v, "Raw", None) is None
    assert box["h"].closed


def test_the_drivers_get_the_dialogs_params(sess3, monkeypatch):
    """just_get_params through the three drivers; sliceTimeCorrect (no just_get_params) gets the
    same dialog's params (motionCompGUI.m, which MATLAB's sliceTimeCorrect calls, cannot start)."""
    v, _ = sess3

    def params_dialog(title, info, defaults=None, **kw):
        dlg = FakeParamsDialog(info, defaults or {}, monkeypatch)
        dlg.edit("scanNum", 3.0)
        dlg.edit("include", 0)
        dlg.edit("niters", 3.0)
        return dict(dlg.values)
    monkeypatch.setattr(mlr, "params_dialog", params_dialog)
    for fn in (mc.motion_comp, mc.motion_comp_within_scan, mc.motion_comp_between_scans):
        p = fn(v, just_get_params=True)
        np.testing.assert_array_equal(p.targetScans, [[1, 2]])
        assert p.niters == 3 and p.crop is None

    # sliceTimeCorrect: stopped (by a sentinel) at the session-file check, before any view is made,
    # anything computed or written; the params are those _get_params got from the dialog
    class Stop(Exception):
        pass
    got = {}
    real = mc._get_params

    def spy(*a, **k):
        got["p"] = real(*a, **k)
        return got["p"]

    def stop(*a, **k):
        raise Stop
    monkeypatch.setattr(mc, "_get_params", spy)
    monkeypatch.setattr(mc, "check_session_file", stop)
    with pytest.raises(Stop):
        mc.slice_time_correct(v)
    p = got["p"]
    np.testing.assert_array_equal(p.targetScans, [[1, 2]])
    assert p.niters == 3 and p.crop is None and p.sliceTimeCorrection
