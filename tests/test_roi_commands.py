"""Tests for roi/commands.py (the ROI menu commands) with scripted dialog answers."""

import os

import numpy as np
import pytest

from mrpytools.core.mlr import mlr
from mrpytools.core.view import view_get
from mrpytools.roi import commands as C, draw, ops

from test_interrogators import sess  # noqa: F401  (fixture used by rv)
from test_roi import rv, vox  # noqa: F401


class Ask:
    """Scripted mlr.ask: answers[title-or-dialog] is a dict (merged over the defaults), None or a callable."""

    def __init__(self, monkeypatch, answers):
        self.log = []
        self.answers = answers
        monkeypatch.setattr(mlr, "ask", self)

    def __call__(self, question, choices=None, default=None):
        key = choices["dialog"] if isinstance(choices, dict) else question
        self.log.append((key, choices, default))
        a = self.answers.get(key, "default")
        if a == "default":
            return default
        if callable(a):
            return a(question, choices, default)
        if isinstance(a, dict) and isinstance(default, dict):
            return {**default, **a}
        return a


def test_new_roi_dialog_defaults_and_answers(rv, monkeypatch):  # noqa: F811
    v = rv
    ask = Ask(monkeypatch, {})
    assert C.cmd_new_roi(v) == 1 and view_get(v, "roiName") == "ROI1" and view_get(v, "roiColor") == "black"
    info = ask.log[0][1]
    assert [p[0] for p in info] == ["name", "color", "notes"] and info[1][1][0] == "black"
    Ask(monkeypatch, {"Create a new ROI": {"name": "lV1", "color": "red", "notes": "hi"}})
    assert C.cmd_new_roi(v) == 2
    assert (view_get(v, "roiName"), view_get(v, "roiColor"), view_get(v, "roiNotes")) == ("lV1", "red", "hi")
    Ask(monkeypatch, {"Create a new ROI": None})                       # cancel
    assert C.cmd_new_roi(v) is None and view_get(v, "nROIs") == 2


def test_edit_rois(rv, monkeypatch):  # noqa: F811
    v = rv
    Ask(monkeypatch, {})
    C.cmd_new_roi(v); C.cmd_new_roi(v)
    ask = Ask(monkeypatch, {"Edit Many ROIs": {"ROI1Name": "left", "ROI2Color": "cyan", "ROI2Notes": "n2"}})
    assert C.cmd_edit_rois(v, [1, 2])
    assert view_get(v, "roiNames") == ["left", "ROI2"]
    assert view_get(v, "roiColor", 2) == "cyan" and view_get(v, "roiNotes", 2) == "n2"
    assert [p[0] for p in ask.log[0][1]][:4] == ["ROI1Name", "ROI1Color", "ROI1Notes", "ROI1DisplayOnBase"]
    assert view_get(v, "roiDisplayOnBase", 1) == "b"
    assert not C.cmd_edit_rois(v, [])
    Ask(monkeypatch, {"Edit All ROIs": {"changeColor": 1, "color": "green"}})
    assert C.cmd_edit_all_rois(v)
    assert [view_get(v, "roiColor", r) for r in (1, 2)] == ["green", "green"] and view_get(v, "roiNotes", 2) == "n2"


def test_combine_command(rv, monkeypatch):  # noqa: F811
    v = rv
    Ask(monkeypatch, {})
    C.cmd_new_roi(v)
    draw.draw_roi(v, "rectangle", 1, region=[(1, 1), (3, 2)])
    C.cmd_new_roi(v)
    draw.draw_roi(v, "rectangle", 1, region=[(3, 2), (4, 3)])
    ask = Ask(monkeypatch, {"Combine ROIs": {"combineROI": "ROI1", "otherROI": "ROI2", "action": "Union"}})
    assert C.cmd_combine(v)
    assert len(vox(v, 1)) == 9 and ask.log[0][1][0][1][0] == "ROI2"        # current ROI on top of the first popup
    Ask(monkeypatch, {"Combine ROIs": {"combineROI": "ROI1", "otherROI": "ROI2", "action": "XOR", "newName": "x"}})
    assert C.cmd_combine(v) and view_get(v, "roiNames") == ["ROI1", "ROI2", "x"] and view_get(v, "roiName") == "x"
    Ask(monkeypatch, {"Combine ROIs": None})
    assert not C.cmd_combine(v)


def test_remove_and_save_commands(rv, monkeypatch):  # noqa: F811
    v = rv
    Ask(monkeypatch, {})
    for _ in range(4):
        C.cmd_new_roi(v)
        draw.draw_roi(v, "rectangle", 1, region=[(1, 1), (2, 2)])
    files = C.cmd_save_rois(v, "selected")
    assert [os.path.basename(f) for f in files] == ["ROI4.mat"]
    lists = []

    def answer(pick):                     # selectInList's dialog (core/selectinlist.py)
        def select(title, items, pre=None, **k):
            lists.append((title, list(items), list(pre or [])))
            return pick
        monkeypatch.setattr(mlr.ui, "select_from_list", select)
    answer([1, 3])
    assert sorted(os.path.basename(f) for f in C.cmd_save_rois(v, "many")) == ["ROI1.mat", "ROI3.mat"]
    # selectInList(view,'rois','Select ROI(s) to save'): 'All', the current ROI ticked
    assert lists[-1] == ("Select ROI(s) to save", ["ROI1", "ROI2", "ROI3", "ROI4", "All"], [4])
    answer([2])
    assert C.cmd_remove_rois(v, "many") and view_get(v, "roiNames") == ["ROI1", "ROI3", "ROI4"]
    assert lists[-1][0] == "Select ROIs to remove" and lists[-1][1][-1] == "All"
    assert C.cmd_remove_rois(v, "selected") and view_get(v, "nROIs") == 2
    assert C.cmd_save_rois(v, "all") == []                              # files exist: asks, default answer No
    answer(None)
    assert not C.cmd_remove_rois(v, "many")
    assert C.cmd_remove_rois(v, "all") and view_get(v, "nROIs") == 0
    assert not C.cmd_remove_rois(v, "selected")


def test_info_text(rv, monkeypatch):  # noqa: F811
    v = rv
    assert C.roi_info_text(v) == "No ROI selected"
    Ask(monkeypatch, {})
    C.cmd_new_roi(v)
    draw.draw_roi(v, "rectangle", 1, region=[(1, 1), (2, 2)])
    t = C.roi_info_text(v)
    assert "Name: ROI1" in t and "Voxels: 4" in t and "Volume: 48 mm^3" in t
