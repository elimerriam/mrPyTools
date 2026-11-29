"""Tests for edit/objects.py (edit base/analysis/session/group, copy/paste, remove many)."""

import os

import numpy as np
import pytest

from mrpytools.core.mlr import mlr
from mrpytools.core.view import view_get, view_set
from mrpytools.edit import objects as O
from mrpytools.io.matfile import is_empty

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


class Lists:
    """``mlr.ui.select_from_list`` answering in turn (numbers, or None: Cancel); records each
    list as (title, items, preselected)."""

    def __init__(self, monkeypatch, *answers):
        self.answers = list(answers)
        self.seen = []
        monkeypatch.setattr(mlr.ui, "select_from_list", self)

    def __call__(self, title, items, preselected=None, *, default=None):
        self.seen.append((title, list(items), list(preselected or [])))
        a = self.answers.pop(0)
        return None if a is None else list(a)


def test_copy_paste_overlays_and_remove_many(sess, monkeypatch, headless_ui):  # noqa: F811
    """Copy overlay(s)... with one scan: only MATLAB's overlay list (selectInList(thisView,
    'overlays'): 'Choose Overlays', 'All', the current overlay ticked); View > Remove Many
    Overlays: selectInList(view,'overlays','Select overlays to remove'); Paste Overlay (GLM_v2's
    pasteOverlay) names the pasted overlays '<name> (from <group>)'."""
    v, _ = sess
    lists = Lists(monkeypatch, [1, 2], [1, 2], None)
    assert O.copy_overlays(v) and [o.name for o in mlr.clipboard] == ["co", "amp"]
    assert lists.seen[-1] == ("Choose Overlays", ["co", "amp", "ph", "All"], [3])
    assert headless_ui.messages[-1] == "(copyOverlay) 2 overlays from 1 scans have been copied"
    assert O.remove_many(v, "overlay", "many") and view_get(v, "overlayNames") == ["ph"]
    assert lists.seen[-1] == ("Select overlays to remove", ["co", "amp", "ph", "All"], [3])
    assert O.paste_overlays(v)
    assert view_get(v, "overlayNames") == ["ph", "co (from Raw)", "amp (from Raw)"]
    assert O.remove_many(v, "overlay", "all") and not view_get(v, "overlayNames")
    mlr.clipboard = [1]
    with pytest.raises(RuntimeError, match="does not contain a valid overlay"):
        O.paste_overlays(v)
    assert not O.remove_many(v, "analysis", "many")                 # cancelled
    assert lists.seen[-1] == ("Select analyses to remove", ["corAnal"], [1])
    mlr.clipboard = []
    warned = []
    monkeypatch.setattr(mlr, "warn", warned.append)                 # (sess silences mlr.warn)
    assert not O.paste_overlays(v)
    assert warned == ["(pasteOverlayCallback) There is no overlay to paste."]


def test_remove_many_bases_and_all_analyses(sess, monkeypatch, tmp_path):  # noqa: F811
    """View > Remove Many Base Anatomies: selectInList(view,'bases','Select bases to remove'),
    the bases deleted one at a time from the last (viewSet deleteBase takes one number: the
    list once raised a TypeError) -- also by Remove All; Remove All Analyses forgets the
    analyses kept for the other groups too (mrLoadRetGUI.m:1958-1960)."""
    import shutil
    from mrpytools.io.anat import load_anat
    v, _ = sess
    ts = view_get(v, "tseriesdir")
    for name in ("anatA", "anatB", "anatC", "anatD"):              # (copies in tmp_path)
        shutil.copy(os.path.join(ts, "run01.nii"), str(tmp_path / f"{name}.nii"))
    for name in ("anatA", "anatB", "anatC"):
        load_anat(v, f"{name}.nii", str(tmp_path))
    names = view_get(v, "baseNames")
    assert names == ["anatA", "anatB", "anatC"]
    view_set(v, "curBase", 2)
    lists = Lists(monkeypatch, [1, 3], None)
    assert O.remove_many(v, "base", "many")
    assert lists.seen[-1] == ("Select bases to remove", names + ["All"], [2])
    assert view_get(v, "baseNames") == ["anatB"] and view_get(v, "curBase") == 1
    assert not O.remove_many(v, "base", "many")                     # cancelled: one base
    assert lists.seen[-1] == ("Select bases to remove", ["anatB"], [1])     # (no 'All')
    load_anat(v, "anatD.nii", str(tmp_path))
    assert O.remove_many(v, "base", "all") and not view_get(v, "baseNames")
    view_set(v, "newGroup", "Other")
    view_set(v, "loadedAnalyses", [view_get(v, "analysis")], 2)
    assert not is_empty(view_get(v, "loadedAnalyses", 2))
    assert O.remove_many(v, "analysis", "all") and not view_get(v, "analysisNames")
    assert is_empty(view_get(v, "loadedAnalyses", 1)) and is_empty(view_get(v, "loadedAnalyses", 2))


DIMS = (6, 7, 4)


@pytest.fixture
def raw_other(tmp_path, headless_ui):
    """Raw: three scans of 6 x 7 x 4 voxels of 2 x 2 x 3 mm, the first one's sform shifted by
    (4, -6, 3) mm -- (2, -3, 1) voxels; an analysis with overlays co, amp (its alpha overlay co)
    and ph; scan 2 and ph current. Group Other: a copy of Raw's scan 2 (not shifted)."""
    from _session_factory import make_session
    from mrpytools.core.validate import isanalysis, isoverlay
    from mrpytools.core.view import delete_view, new_view
    from mrpytools.io.matfile import MatStruct, MatStructArray
    from mrpytools.io.tseries import load_tseries, save_new_tseries
    from mrpytools.mlab import cell_row
    rng = np.random.default_rng(3)
    v = make_session(str(tmp_path / "s"),
                     [rng.random(DIMS + (2,)).astype(np.float32) for _ in range(3)], junk=0,
                     translations=[(4.0, -6.0, 3.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)])
    ovs = MatStructArray([isoverlay(MatStruct(
        groupName="Raw", name=n, params=MatStruct(), range=np.array([[0.0, 1.0]]),
        clip=np.array([[0.0, 1.0]]), alphaOverlay=alpha,
        data=cell_row([rng.random(DIMS) for _ in range(3)])))[1]
        for n, alpha in (("co", None), ("amp", "co"), ("ph", None))])
    view_set(v, "newAnalysis", isanalysis(MatStruct(
        name="test", groupName="Raw", type="dummy", overlays=ovs, curOverlay=3.0,
        params=MatStruct(), d=cell_row([None, None, None])))[1])
    view_set(v, "curScan", 2)
    view_set(v, "newGroup", "Other")
    vm = new_view()
    try:
        view_set(vm, "curGroup", 2)
        sp = view_get(v, "scanParams", 2, 1)
        sp.fileName = None
        save_new_tseries(vm, load_tseries(v, 2, None, None, None, None, "double", 1), sp,
                         sp.niftiHdr)
    finally:
        delete_view(vm)
    headless_ui.calls.clear()
    yield v
    mlr.reset()


def test_copy_overlays_asks_the_scans_then_the_overlays(raw_other, monkeypatch, headless_ui):
    """GLM_v2's copyOverlay.m: selectInList(thisView,'scans') -- 'Choose Scans', 'All', the
    current scan ticked --, then selectInList(thisView,'overlays'); the overlay list's Cancel
    goes back to the scan list (several scans); each overlay keeps the data of the scans chosen,
    and its alpha overlay, not chosen, is copied after it. The scan list's Cancel copies nothing
    and leaves the clipboard as it was."""
    from mrpytools.mlab import cell_items
    v = raw_other
    lists = Lists(monkeypatch, [1, 3], None, [1, 3], [2], None)
    assert O.copy_overlays(v)
    assert [s[0] for s in lists.seen] == ["Choose Scans", "Choose Overlays"] * 2
    assert lists.seen[0][1][-1] == "All" and lists.seen[0][2] == [2]          # the current scan
    assert lists.seen[1][1:] == (["co", "amp", "ph", "All"], [3])             # the current ph
    assert [o.name for o in mlr.clipboard] == ["amp", "co"]
    for o, n in zip(mlr.clipboard, (2, 1)):
        source, copied = cell_items(view_get(v, "overlay", n).data), cell_items(o.data)
        assert len(copied) == 2
        np.testing.assert_array_equal(copied[0], source[0])
        np.testing.assert_array_equal(copied[1], source[2])
    assert "(copyOverlay) Alpha overlay 'co' will also be copied" in headless_ui.messages
    assert headless_ui.messages[-1] == "(copyOverlay) 2 overlays from 2 scans have been copied"
    before = mlr.clipboard
    assert not O.copy_overlays(v) and mlr.clipboard is before


def test_paste_overlays_chooses_scans_and_resamples(raw_other, monkeypatch, headless_ui):
    """GLM_v2's pasteOverlay.m: two scans' overlays pasted into Raw's three scans -- the scan
    list asked until two are chosen -- go to those scans, the other one empty, named '<name>
    (from Raw)' (the alpha overlay's name too), with defaultReconcileParams and no params.
    Pasted into an analysis of Other, whose scan space is not that of Raw's first scan (shifted
    by (2, -3, 1) voxels), they are resampled: the value at (x, y, z) is the copied one at
    (x - 2, y + 3, z - 1), NaN outside."""
    from mrpytools.mlab import cell_items
    v = raw_other
    source = cell_items(view_get(v, "overlay", 2).data)                       # amp's
    lists = Lists(monkeypatch, [1, 3], [2],                         # copy: scans 1, 3; amp
                  [1], [2, 3],                                      # paste: one (again), two
                  [1], [2])                                         # copy: scan 1; amp
    assert O.copy_overlays(v) and O.paste_overlays(v)
    assert [s[0] for s in lists.seen[2:4]] == ["Choose Scans"] * 2
    assert view_get(v, "overlayNames")[-2:] == ["amp (from Raw)", "co (from Raw)"]
    amp = view_get(v, "overlay", view_get(v, "overlayNum", "amp (from Raw)"))
    data = cell_items(amp.data)
    assert len(data) == 3 and is_empty(data[0])
    np.testing.assert_array_equal(data[1], source[0])
    np.testing.assert_array_equal(data[2], source[2])
    assert amp.alphaOverlay == "co (from Raw)" and amp.reconcileFunction == "defaultReconcileParams"
    assert is_empty(amp.params) and amp.groupName == "Raw"
    # into Other: resampled into its scan space
    assert O.copy_overlays(v)
    view_set(v, "curGroup", 2)
    mlr.clipboard[0].name = "amp1"
    assert not O.paste_overlays(v)                                  # no analysis in Other
    assert headless_ui.warnings[-1].startswith("(pasteOverlay) Overlays must be pasted into an")
    assert O.new_analysis(v, name="pasted") and O.paste_overlays(v)
    assert len(lists.seen) == 6                                     # (one scan: no list)
    assert view_get(v, "overlayNames") == ["amp1 (from Raw)", "co (from Raw)"]
    got = cell_items(view_get(v, "overlay", 1).data)[0]
    want = np.full(DIMS, np.nan)
    want[2:, :4, 1:] = source[0][:4, 3:, :3]                        # (x - 2, y + 3, z - 1)
    inner = (slice(3, None), slice(0, 3), slice(2, None))           # (away from the edges)
    np.testing.assert_allclose(got[inner], want[inner], rtol=1e-12)
    outside = np.isnan(want)
    outside[2:, :4, 1:] = False
    assert np.isnan(got[outside]).all() and np.count_nonzero(outside) > 50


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
