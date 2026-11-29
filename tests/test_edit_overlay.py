"""Tests for edit/overlay.py (Edit Overlay) with a scripted dialog hook."""

import numpy as np
import pytest

from mrpytools.core import prefs
from mrpytools.core.mlr import mlr
from mrpytools.core.view import view_get
from mrpytools.edit import overlay as EO

from test_interrogators import sess  # noqa: F401


class Dialog:
    """Stand-in for mlr.params_dialog: records the entries and lets the test 'edit' values."""

    def __init__(self, monkeypatch):
        self.refreshes = []
        monkeypatch.setattr(mlr, "params_dialog", self)
        monkeypatch.setattr(mlr, "refresh_display", lambda n=None: self.refreshes.append(n))

    def __call__(self, title, info, defaults=None, *, callback=None, callback_arg=None, ok_callback=None,
                 cancel_callback=None, modal=None):
        self.title, self.info, self.defaults = title, info, dict(defaults)
        self.callback, self.cancel = callback, cancel_callback
        self.modal = modal
        return self

    def edit(self, **kw):
        self.defaults.update(kw)
        self.callback(dict(self.defaults))


@pytest.fixture
def dlg(sess, monkeypatch):  # noqa: F811
    v, _ = sess
    d = Dialog(monkeypatch)
    old = prefs.get_pref("overlayRangeBehaviour")
    yield v, d
    prefs.set_pref("overlayRangeBehaviour", old)


def test_dialog_entries_and_defaults(dlg):
    v, d = dlg
    prefs.set_pref("overlayRangeBehaviour", "Classic")
    EO.edit_overlay(v)
    assert d.title == "Edit overlay parameters" and d.modal is False
    names = [e[0] for e in d.info]
    assert names[:7] == ["overlayCmap", "userDefinedCmap", "numColors", "numGrays", "flipColormap", "shiftColormap",
                         "overlayColormapType"]
    assert "overlayRange" in names and "overlayClip" in names and "overlaySlidersRange" not in names
    assert names[-5:] == ["overlayType", "interrogator", "alphaOverlay", "alphaOverlayExponent", "setManyOverlays"]
    assert d.defaults["numColors"] == 256 and d.defaults["overlayCmap"] == "default"
    assert d.defaults["alphaOverlay"] == "none" and d.defaults["overlayColormapType"] == "normal"
    prefs.set_pref("overlayRangeBehaviour", "New")
    EO.edit_overlay(v)
    names = [e[0] for e in d.info]
    assert "overlaySlidersRange" in names and "overlayColorRange" in names and "setOverlaySlidersRange" in names


def test_live_apply_changes_the_overlay(dlg):
    v, d = dlg
    prefs.set_pref("overlayRangeBehaviour", "Classic")
    EO.edit_overlay(v)
    before = np.array(view_get(v, "overlay").colormap)
    d.edit(overlayCmap="cool", numColors=64.0)
    o = view_get(v, "overlay")
    assert o.colormap.shape == (64, 3) and view_get(v, "curOverlay") == 3 and d.refreshes
    d.edit(overlayCmap="default", flipColormap=1)
    np.testing.assert_allclose(view_get(v, "overlay").colormap, np.flipud(before))
    d.edit(flipColormap=0, shiftColormap=4.0, overlayColormapType="setRangeToMax")
    o = view_get(v, "overlay")
    np.testing.assert_allclose(o.colormap, np.roll(before, 4, axis=0))
    assert view_get(v, "overlayctype") == "setRangeToMax"
    d.edit(shiftColormap=0.0, overlayRange=np.array([[0.0, 2.0]]), overlayClip=np.array([[0.5, 1.5]]),
           interrogator="timecoursePlot", overlayType="phase", alphaOverlayExponent=0.5)
    o = view_get(v, "overlay")
    np.testing.assert_allclose(o.range, [[0, 2]]); np.testing.assert_allclose(o.clip, [[0.5, 1.5]])
    np.testing.assert_allclose(o.colorRange, [[0, 2]])                  # Classic: the colour range follows
    assert o.interrogator == "timecoursePlot" and o.type == "phase" and o.alphaOverlayExponent == 0.5
    d.edit(alphaOverlay="co")
    assert view_get(v, "alphaOverlay") == "co"
    d.edit(alphaOverlay="none")
    assert view_get(v, "alphaOverlay") in (None, "")


def test_invalid_ranges_are_not_applied(dlg, monkeypatch):
    v, d = dlg
    warned = []
    monkeypatch.setattr(mlr, "warn", warned.append)
    prefs.set_pref("overlayRangeBehaviour", "Classic")
    EO.edit_overlay(v)
    d.edit(overlayRange=np.array([[2.0, 1.0]]))
    assert "cannot be equal or decreasing" in warned[-1] and not d.refreshes
    prefs.set_pref("overlayRangeBehaviour", "New")
    EO.edit_overlay(v)
    d.edit(overlayClipRange=np.array([[-5.0, 5.0]]), overlaySlidersRange=np.array([[0.0, 1.0]]))
    assert "within sliders range" in warned[-1]
    d.edit(overlayClipRange=np.array([[0.2, 0.8]]), overlaySlidersRange=np.array([[0.0, 1.0]]),
           overlayColorRange=np.array([[0.0, 0.5]]))
    o = view_get(v, "overlay")
    np.testing.assert_allclose(o.colorRange, [[0, 0.5]]); np.testing.assert_allclose(o.clip, [[0.2, 0.8]])


def test_cancel_restores_the_overlay(dlg):
    v, d = dlg
    prefs.set_pref("overlayRangeBehaviour", "Classic")
    EO.edit_overlay(v)
    before = np.array(view_get(v, "overlay").colormap)
    d.edit(overlayCmap="jet", flipColormap=1, overlayClip=np.array([[0.1, 0.9]]))
    assert not np.allclose(view_get(v, "overlay").colormap, before)
    d.cancel()
    np.testing.assert_allclose(view_get(v, "overlay").colormap, before)
    np.testing.assert_allclose(view_get(v, "overlay").clip, [[0.0, 1.0]])


def test_set_many_overlays(dlg, monkeypatch):
    """Set many overlays: selectInList(thisView,'overlays','Select overlays to modify')
    (editOverlayGUImrParams.m:355) -- 'All' last, the current overlay ticked --; the current
    overlay's display settings go to those chosen ('All': every one), the current overlay is
    set back; Cancel changes nothing."""
    v, d = dlg
    prefs.set_pref("overlayRangeBehaviour", "Classic")
    EO.edit_overlay(v)
    d.edit(overlayCmap="hot", numColors=32.0, overlayClip=np.array([[0.3, 0.6]]))
    seen, answers = [], [[4], None]

    def select(title, items, preselected=None, *, default=None):
        seen.append((title, list(items), list(preselected or [])))
        return answers.pop(0)
    monkeypatch.setattr(mlr.ui, "select_from_list", select)
    assert EO.set_many_overlays(v)
    assert seen[-1] == ("Select overlays to modify", ["co", "amp", "ph", "All"], [3])
    for n in (1, 2, 3):
        o = view_get(v, "overlay", n)
        np.testing.assert_allclose(o.clip, [[0.3, 0.6]])
        assert o.colormap.shape == (32, 3)
    assert view_get(v, "curOverlay") == 3
    assert not EO.set_many_overlays(v) and len(seen) == 2


def test_no_analysis_or_several_overlays(dlg, monkeypatch):
    from mrpytools.core.view import view_set
    v, d = dlg
    warned = []
    monkeypatch.setattr(mlr, "warn", warned.append)
    view_set(v, "curOverlay", np.array([[1.0, 2.0]]))
    assert EO.edit_overlay(v) is None and "several overlays" in warned[-1]
