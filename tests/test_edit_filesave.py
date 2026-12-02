"""Tests for edit/filesave.py (save analyses/overlays/bases, load overlays)."""

import os

import numpy as np
import pytest

from mrpytools.core.mlr import mlr
from mrpytools.core.view import view_get, view_set
from mrpytools.edit import filesave as FS
from mrpytools.io import matfile
from mrpytools.io import session as session_io

from test_interrogators import sess  # noqa: F401
from test_roi import rv  # noqa: F401


def test_save_analysis_new_overwrite_rename_merge(sess, monkeypatch, tmp_path):  # noqa: F811
    v, _ = sess
    path = FS.save_analysis(v)
    assert path.endswith(os.path.join("Raw", "corAnal", "corAnal.mat")) and os.path.isfile(path)
    assert list(matfile.loadmat(path)) == ["corAnal"]
    # exists: the preference decides; 'Ask' asks
    asked = []
    monkeypatch.setattr(mlr, "params_dialog",
                        lambda title, info, defaults=None, **k: asked.append(title) or {"saveMethod": "Overwrite"})
    assert FS.save_analysis(v, confirm=True) == path and "already exists" in asked[0]
    monkeypatch.setattr(mlr, "params_dialog", lambda *a, **k: None)
    assert FS.save_analysis(v, confirm=True) is None                     # cancelled
    assert FS.save_analysis(v, method="Overwrite") == path
    # rename
    newpath = str(tmp_path / "elsewhere" / "other.mat")
    monkeypatch.setattr(mlr, "ask", lambda q, c=None, d=None: newpath)
    out = FS.save_analysis(v, method="Rename")
    assert out == newpath and view_get(v, "analysisName") == "other"
    assert FS.save_analysis(v).endswith(os.path.join("corAnal", "other.mat"))      # no collision: saved directly
    monkeypatch.setattr(mlr, "ask", lambda q, c=None, d=None: None)
    assert FS.save_analysis(v, method="Rename") is None                        # now it exists: rename cancelled


def test_save_analysis_merge_with_old_file(sess, monkeypatch):  # noqa: F811
    v, _ = sess
    monkeypatch.setattr(mlr, "warn", lambda m: None)
    FS.save_analysis(v)                                                  # the file now holds the 3 overlays
    # the in-memory analysis loses overlay 'co' and gains a new one; merging keeps the old 'co'
    view_set(v, "deleteOverlay", 1)
    assert view_get(v, "overlayNames") == ["amp", "ph"]
    path = FS.save_analysis(v, method="Merge")
    assert path and view_get(v, "analysisName") == "corAnal"
    assert sorted(view_get(v, "overlayNames")) == ["amp", "co", "ph"]
    saved = matfile.loadmat(path)["corAnal"]
    assert sorted(o.name for o in matfile.as_list(saved.overlays)) == ["amp", "co", "ph"]
    # type mismatch: merge is refused
    old = session_io.load_analysis_file(path)
    old.type = "other"
    session_io.save_analysis_file(old, path)
    warned = []
    monkeypatch.setattr(mlr, "warn", warned.append)
    assert FS.save_analysis(v, method="Merge") is None and "Merge failed" in warned[-1]


def test_merge_with_an_unported_merge_function_is_refused(sess, monkeypatch):  # noqa: F811
    """feval passes unknown names through, which for a merge would silently keep only the new
    scans; saving must refuse instead (and leave the file alone)."""
    v, _ = sess
    monkeypatch.setattr(mlr, "warn", lambda m: None)
    path = FS.save_analysis(v)
    before = open(path, "rb").read()
    view_set(v, "analysisMergeFunction", "pRFMergeParams")
    warned = []
    monkeypatch.setattr(mlr, "warn", warned.append)
    assert FS.save_analysis(v, method="Merge") is None
    assert "pRFMergeParams is not available" in warned[-1]
    assert open(path, "rb").read() == before


def test_merge_with_an_analysis_made_by_another_function_is_refused(sess, monkeypatch):  # noqa: F811
    """FIX: an existing analysis of the same type and group made by another function (GLM_v2's
    glmAnalysis and eventRelatedGlm both make 'glmAnal') takes MATLAB's type-mismatch path --
    "Merge failed", the file unchanged, the analysis kept in the view; the message names both
    functions. fix_function_mismatch=False merges as MATLAB (by type and group alone); a file
    without a function field (old analyses) merges as before."""
    v, _ = sess
    monkeypatch.setattr(mlr, "warn", lambda m: None)
    v.s.analyses[0].function = "corAnal"          # (the fixture's analysis has an empty one)
    path = FS.save_analysis(v)
    old = session_io.load_analysis_file(path)
    old.function = "modelCoranalFromGlm"          # (MATLAB's PluginAlt makes 'corAnal' analyses)
    session_io.save_analysis_file(old, path)
    before = open(path, "rb").read()
    names_before = view_get(v, "overlayNames")
    warned = []
    monkeypatch.setattr(mlr, "warn", warned.append)
    for method in ("Merge", None):                  # (None: the overwritePolicy, Merge)
        assert FS.save_analysis(v, method=method) is None
        assert warned[-1].startswith("(saveAnalysis) Merge failed")
        assert "made by modelCoranalFromGlm" in warned[-1] and "made by corAnal" in warned[-1]
        assert "corAnal.mat" in warned[-1] and "Save analysis aborted" in warned[-1]
        assert open(path, "rb").read() == before
        assert view_get(v, "analysisName") == "corAnal" and view_get(v, "overlayNames") == \
            names_before and view_get(v, "analysis").function == "corAnal"
    assert FS.save_all_analyses(v, method="Merge") == []
    # MATLAB: merged (the new analysis' function in the file)
    assert FS.save_analysis(v, method="Merge", fix_function_mismatch=False) == path
    assert matfile.loadmat(path)["corAnal"].function == "corAnal"
    # no function field in the file: merged
    old = session_io.load_analysis_file(path)
    old.rmfield("function")
    session_io.save_analysis_file(old, path)
    assert FS.save_analysis(v, method="Merge") == path


def test_a_refused_merge_is_reported_and_save_all_goes_on(sess, monkeypatch):  # noqa: F811
    """A merge function that refuses -- filesave.MergeRefused, which pRFMergeParams raises for
    two models' fits (analysis/prf/merge.py ModelMismatch) -- is reported as saveAnalysis' other
    refusals: its message said, None returned, the file unchanged, the analysis kept in the
    view, nothing raised. Save All skips that analysis and saves the next one."""
    import copy

    from mrpytools.plugins.registry import FUNCTIONS
    v, _ = sess
    monkeypatch.setattr(mlr, "warn", lambda m: None)
    path = FS.save_analysis(v)
    before = open(path, "rb").read()
    own_merge = view_get(v, "analysis").get("mergeFunction")

    def refuse(groupName, oldParams, newParams, oldData=None, newData=None):
        raise FS.MergeRefused("(testRefusingMerge) Not merged: the two analyses disagree")

    monkeypatch.setitem(FUNCTIONS, "testRefusingMerge", refuse)
    second = copy.deepcopy(view_get(v, "analysis"))
    view_set(v, "analysisMergeFunction", "testRefusingMerge")
    warned = []
    monkeypatch.setattr(mlr, "warn", warned.append)
    assert FS.save_analysis(v, method="Merge") is None
    assert warned == ["(testRefusingMerge) Not merged: the two analyses disagree"]
    assert open(path, "rb").read() == before
    assert view_get(v, "analysisNames") == ["corAnal"]
    assert view_get(v, "analysis").mergeFunction == "testRefusingMerge"
    # Save All: the refused analysis skipped, the next one saved
    second.name = "second"
    second.mergeFunction = own_merge
    view_set(v, "newAnalysis", second)
    assert view_get(v, "analysisNames") == ["corAnal", "second"]
    warned.clear()
    paths = FS.save_all_analyses(v, method="Merge")
    assert len(paths) == 1 and paths[0].endswith(os.path.join("corAnal", "second.mat"))
    assert os.path.isfile(paths[0]) and warned == [
        "(testRefusingMerge) Not merged: the two analyses disagree"]
    assert open(path, "rb").read() == before


def test_save_and_load_overlays(sess, monkeypatch, tmp_path):  # noqa: F811
    v, _ = sess
    p = FS.save_overlay(v)                                               # current overlay 'ph'
    assert os.path.basename(p) == "corAnal-ph.mat" and list(matfile.loadmat(p)) == ["ph"]
    assert len(FS.save_all_overlays(v, method="Overwrite")) == 3
    assert FS.save_overlay(v, "co", method="Overwrite").endswith("corAnal-co.mat")
    view_set(v, "deleteOverlay", [1, 2, 3])
    assert FS.load_overlays(v, ["corAnal-co", "corAnal-amp.mat", "missing"]) == 2
    assert sorted(view_get(v, "overlayNames")) == ["amp", "co"] or sorted(view_get(v, "overlayNames")) == ["corAnal-amp", "corAnal-co"]
    # merge of overlays: same type/group
    monkeypatch.setattr(mlr, "warn", lambda m: None)
    FS.save_overlay(v, 1, method="Overwrite")
    assert FS.save_overlay(v, 1, method="Merge")


def test_save_base(rv, tmp_path, monkeypatch):  # noqa: F811
    v = rv
    p = FS.save_base(v, confirm=False)
    assert p.endswith(os.path.join("Anatomy", "b.img")) and os.path.isfile(p) and os.path.isfile(p[:-4] + ".mat")
    d = matfile.loadmat(p[:-4] + ".mat")["base"]
    assert d.name == "b" and d.data is None
    monkeypatch.setattr(mlr, "ask", lambda q, c=None, d=None: "No")
    assert FS.save_base(v, confirm=True) is None
    alt = str(tmp_path / "x" / "copy.img")
    assert FS.save_base(v, confirm=False, save_as=alt) == alt and os.path.isfile(alt)
