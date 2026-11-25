"""Tests for edit/objects.py (edit base/analysis/session/group, copy/paste, remove many)."""

import numpy as np
import pytest

from mrpytools.core.mlr import mlr
from mrpytools.core.view import view_get, view_set
from mrpytools.edit import objects as O

from test_interrogators import sess  # noqa: F401
from test_roi import rv  # noqa: F401


class Dialog:
    def __init__(self, monkeypatch, answers=None):
        self.answers = answers or {}
        self.calls = []
        monkeypatch.setattr(mlr, "params_dialog", self)
        monkeypatch.setattr(mlr, "refresh_display", lambda n=None: self.calls.append(("refresh", n)))

    def __call__(self, title, info, defaults=None, *, callback=None, cancel_callback=None, modal=None, **kw):
        self.title, self.info, self.defaults = title, info, dict(defaults or {})
        self.callback, self.cancel, self.modal = callback, cancel_callback, modal
        a = self.answers.get(title, "default")
        if modal:
            return dict(self.defaults) if a == "default" else (None if a is None else {**self.defaults, **a})
        return self


def test_edit_analysis(sess, monkeypatch):  # noqa: F811
    v, _ = sess
    Dialog(monkeypatch, {"Edit analysis": {"name": "renamed", "type": "corAnal2", "clipAcrossOverlays": 1}})
    assert O.edit_analysis(v)
    assert view_get(v, "analysisName") == "renamed" and view_get(v, "analysisType") == "corAnal2"
    assert view_get(v, "clipAcrossOverlays")
    Dialog(monkeypatch, {"Edit analysis": None})
    assert not O.edit_analysis(v) and view_get(v, "analysisName") == "renamed"


def test_new_analysis_copy_paste(sess, monkeypatch):  # noqa: F811
    v, _ = sess
    Dialog(monkeypatch, {"New analysis": {"name": "empty1"}})
    n0 = view_get(v, "numberofAnalyses")
    assert O.new_analysis(v)
    assert view_get(v, "numberofAnalyses") == n0 + 1 and view_get(v, "analysisName") == "empty1"
    view_set(v, "curAnalysis", 1)
    O.copy_analysis(v)
    assert len(mlr.clipboard) == 1
    mlr.clipboard[0].name = "pasted"
    assert O.paste_analysis(v) and "pasted" in view_get(v, "analysisNames")
    mlr.clipboard = []
    with pytest.raises(RuntimeError, match="Cannot paste"):
        O.paste_analysis(v)
    monkeypatch.setattr(mlr, "params_dialog", lambda *a, **k: None)
    assert not O.new_analysis(v)


def test_copy_paste_overlays_and_remove_many(sess, monkeypatch):  # noqa: F811
    v, _ = sess
    monkeypatch.setattr(mlr, "ask", lambda q, c=None, d=None: [1, 2])
    assert O.copy_overlays(v) and [o.name for o in mlr.clipboard] == ["co", "amp"]
    assert O.remove_many(v, "overlay", "many") and view_get(v, "overlayNames") == ["ph"]
    assert O.paste_overlays(v)
    assert sorted(view_get(v, "overlayNames")) == ["amp", "co", "ph"]
    assert O.remove_many(v, "overlay", "all") and not view_get(v, "overlayNames")
    mlr.clipboard = [1]
    with pytest.raises(RuntimeError):
        O.paste_overlays(v)
    monkeypatch.setattr(mlr, "ask", lambda q, c=None, d=None: None)
    assert not O.remove_many(v, "analysis", "many")


def test_edit_session_and_group(sess, monkeypatch):  # noqa: F811
    v, _ = sess
    saved = []
    monkeypatch.setattr(O, "save_session", lambda *a, **k: saved.append(1))
    Dialog(monkeypatch, {"Edit mrSession": {"subject": "s99", "description": "hello", "coil": "other"}})
    assert O.edit_session(v)
    assert mlr.session.subject == "s99" and mlr.session.description == "hello" and mlr.session.coil == "other"
    Dialog(monkeypatch, {"Edit group Raw": {"description1": "new text", "junkFrames1": 4.0}})
    assert O.edit_group(v)
    sp = mlr.groups[0].scanParams
    sp = sp[0] if hasattr(sp, "__getitem__") and not hasattr(sp, "description") else sp
    assert sp.description == "new text" and sp.junkFrames == 4 and sp.nFrames == 14      # 18 total - 4 junk
    Dialog(monkeypatch, {"Edit group Raw": {"nFrames1": 10.0}})
    O.edit_group(v)
    assert sp.junkFrames == 4 and sp.nFrames == 10
    Dialog(monkeypatch, {"Edit group Raw": None})
    assert not O.edit_group(v) and len(saved) == 3


def test_edit_group_with_empty_values(tmp_path, monkeypatch):
    """Add Scan opens Edit Group's dialog on the whole group, old scans included: a description,
    junk frames or frames that is [] in mrSession.mat is shown as '', 0 and total - junk and
    stays [] unless edited, as editGroupGUI leaves a field it was not asked to change (before:
    str([]) wrote the text 'None' into mrSession.mat, and an empty number raised after Add Scan
    had already added and saved the scan). An empty totalFrames leaves the frames unbounded."""
    from _session_factory import make_session
    from mrpytools.io import matfile
    rng = np.random.default_rng(0)
    try:
        v = make_session(str(tmp_path), [rng.normal(size=(3, 3, 2, 8)).astype(np.float32)
                                         for _ in range(2)], monkeypatch=monkeypatch)
        sp1, sp2 = mlr.groups[0].scanParams[0], mlr.groups[0].scanParams[1]
        sp1.description = sp1.junkFrames = sp1.nFrames = None
        sp2.totalFrames = None
        d = Dialog(monkeypatch, {"Edit group Raw": {"description2": "two"}})
        assert O.edit_group(v)
        assert (d.defaults["description1"], d.defaults["junkFrames1"], d.defaults["nFrames1"]) == \
            ("", 0.0, 8.0)
        info = {e[0]: e for e in d.info}
        assert "minmax=[0 8]" in info["junkFrames1"] and "minmax=[0 inf]" in info["nFrames2"]
        saved = matfile.as_list(matfile.loadmat(str(tmp_path / "mrSession.mat"))["groups"].scanParams)
        assert saved[0].description is None and saved[0].junkFrames is None \
            and saved[0].nFrames is None                              # untouched: still []
        assert saved[1].description == "two" and saved[1].totalFrames is None
        # edited: written; the junk frames reset nFrames = total - junk
        Dialog(monkeypatch, {"Edit group Raw": {"description1": "one", "junkFrames1": 2.0,
                                                "junkFrames2": 3.0}})
        assert O.edit_group(v)
        assert (sp1.description, sp1.junkFrames, sp1.nFrames) == ("one", 2.0, 6.0)
        assert sp2.junkFrames == 3.0 and sp2.nFrames == 7.0           # (no total: as it was)
        Dialog(monkeypatch, {"Edit group Raw": {"nFrames2": 50.0}})
        assert O.edit_group(v) and sp2.nFrames == 50.0
    finally:
        mlr.reset()


def test_edit_base_live_apply_and_cancel(rv, monkeypatch):  # noqa: F811
    v = rv
    d = Dialog(monkeypatch)
    dlg = O.edit_base(v)
    assert d.title == "Edit base info" and d.modal is False
    assert [e[0] for e in d.info] == ["baseName", "baseRange", "baseMin", "baseMax", "baseGamma", "setDefaults"]
    d.callback(dict(d.defaults, baseName="renamed", baseMin=0.25, baseMax=0.75, baseGamma=0.5))
    assert view_get(v, "baseName") == "renamed" and view_get(v, "baseGamma") == 0.5
    np.testing.assert_allclose(np.ravel(view_get(v, "baseClip")), [0.25, 0.75])
    d.cancel()
    assert view_get(v, "baseName") == "b" and view_get(v, "baseGamma") == 1.0
    lo, hi, rng = O.default_base_clip(v)
    assert lo == hi and abs(lo) < 0.01 and rng.tolist() == [[0.0, 0.0]]          # constant (all zero) base
