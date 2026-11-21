"""Tests for edit/prefs.py (Preferences dialog)."""

import numpy as np
import pytest

from mrpytools.core import prefs
from mrpytools.core.mlr import mlr
from mrpytools.edit import prefs as EP
from mrpytools.io import matfile


@pytest.fixture
def fresh_prefs(tmp_path, monkeypatch):
    monkeypatch.setenv("MRPY_MRDEFAULTS", str(tmp_path / ".mrDefaults.mat"))
    prefs.reload_prefs()
    yield tmp_path / ".mrDefaults.mat"
    monkeypatch.delenv("MRPY_MRDEFAULTS")
    prefs.reload_prefs()


def test_dialog_info_matches_mredit_prefs(fresh_prefs):
    info, defaults = EP.prefs_dialog_info()
    names = [e[0] for e in info]
    assert names[:5] == ["site", "verbose", "graphWindow", "checkParamsConsistency", "interpMethod"]
    assert len(names) == 22 and names[-1] == "overlayCacheSize"
    d = {e[0]: e for e in info}
    assert d["interpMethod"][1][0] == "nearest" and "type=popupmenu" in d["interpMethod"]
    assert defaults["colorBlending"] == "Additive" and defaults["corticalDepthBins"] == 11.0
    assert "minmax=[0 1]" in d["roiCorticalDepthDisplayRatio"]
    prefs.set_pref("interpMethod", "linear")
    info, defaults = EP.prefs_dialog_info()
    assert defaults["interpMethod"] == "linear" and dict((e[0], e) for e in info)["interpMethod"][1][0] == "linear"


def test_changed_preferences_are_saved(fresh_prefs, monkeypatch):
    def dialog(title, info, defaults=None, **kw):
        assert title == "Set mrTools preferences" and kw["modal"]
        return dict(defaults, interpMethod="linear", roiContourWidth=2.0, defaultInterrogators="timecoursePlot, myPlot")
    monkeypatch.setattr(mlr, "params_dialog", dialog)
    changed = EP.edit_prefs()
    assert set(changed) == {"interpMethod", "roiContourWidth", "defaultInterrogators"}
    assert prefs.get_pref("interpMethod") == "linear" and prefs.get_pref("roiContourWidth") == 2.0
    assert "myPlot" in prefs.get_pref("defaultInterrogators")
    saved = matfile.loadmat(str(fresh_prefs))["prefs"]
    assert saved.interpMethod == "linear" and saved.roiContourWidth == 2.0
    monkeypatch.setattr(mlr, "params_dialog", lambda *a, **k: None)
    assert EP.edit_prefs() is None                                   # cancelled
    monkeypatch.setattr(mlr, "params_dialog", lambda t, i, d=None, **k: dict(d))
    assert EP.edit_prefs() == {}                                     # nothing changed
