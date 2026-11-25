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


# ------------------------------------------------- the shared file (core/prefs.py save_prefs)
def _matlab_prefs_file(path):
    """A file as MATLAB's saveMrDefaults writes it (save ... figloc prefs -V6), with values of
    the kinds a user's file holds."""
    figloc = matfile.MatStruct(mrLoadRetGUI=np.array([[10.0, 20.0, 800.0, 600.0]]))
    magnet = np.empty((1, 1), dtype=object)                # {{'GE Discovery MR750','other'}}
    magnet[0, 0] = prefs.cellstr(["GE Discovery MR750", "other"])
    p = matfile.MatStruct(
        site="NIH", interpMethod="nearest", corticalDepthBins=11.0, mlrVolDisplayControls=False,
        magnet=magnet,
        selectedPlugins=prefs.cellstr(["Default", "GLM_v2", "pRF"]), pluginPaths="",
        colorNames=np.empty((0, 0), dtype=object), roiCacheSize=np.float32(100.0),
        overlayCacheSize=np.array([[50.0]]))
    matfile.savemat(str(path), {"figloc": figloc, "prefs": p}, compress=False)
    return matfile.loadmat(str(path))


def test_save_prefs_changes_only_the_named_preference(fresh_prefs):
    before = _matlab_prefs_file(fresh_prefs)
    prefs.reload_prefs()
    assert prefs.save_prefs({"interpmethod": "linear"}) == str(fresh_prefs)   # (canonical name)
    after = matfile.loadmat(str(fresh_prefs))
    assert list(after) == ["figloc", "prefs"]
    assert matfile.mat_diff(after["figloc"], before["figloc"]) == []
    assert after["prefs"].interpMethod == "linear"
    assert list(after["prefs"].keys()) == list(before["prefs"].keys())
    for f in before["prefs"].keys():
        if f != "interpMethod":
            assert matfile.mat_diff(after["prefs"][f], before["prefs"][f]) == [], f
    with open(fresh_prefs, "rb") as fh:                   # uncompressed, as MATLAB's -V6
        data = fh.read()
    assert int.from_bytes(data[128:132], "little") != 15  # (15 = miCOMPRESSED)


def test_set_pref_save_reads_the_file_again(fresh_prefs):
    """MATLAB may have saved the file since mrPyTools read it: a save keeps what it wrote."""
    _matlab_prefs_file(fresh_prefs)
    prefs.reload_prefs()
    assert prefs.get_pref("site") == "NIH"
    raw = matfile.loadmat(str(fresh_prefs))
    raw["prefs"].site = "NYU"                              # MATLAB: mrSetPref('site','NYU')
    matfile.savemat(str(fresh_prefs), raw, compress=False)
    prefs.set_pref("roiContourWidth", 2.0, save=True)
    saved = matfile.loadmat(str(fresh_prefs))["prefs"]
    assert saved.site == "NYU" and saved.roiContourWidth == 2.0
    assert prefs.get_pref("roiContourWidth") == 2.0


def test_save_prefs_without_a_file_writes_figloc_and_prefs(fresh_prefs):
    assert not fresh_prefs.exists()
    prefs.set_pref("selectedPlugins", prefs.cellstr(["x"]), save=True)
    saved = matfile.loadmat(str(fresh_prefs))
    assert list(saved) == ["figloc", "prefs"] and saved["figloc"] is None
    assert list(saved["prefs"].keys()) == ["selectedPlugins"]
    assert saved["prefs"].selectedPlugins.shape == (1, 1)


def test_save_prefs_refuses_what_it_cannot_write_back(fresh_prefs, monkeypatch):
    """A function handle or object in the file would be written back as []: nothing is written,
    and the session's value is not changed either."""
    _matlab_prefs_file(fresh_prefs)
    prefs.reload_prefs()
    real = matfile.loadmat

    def with_handle(path, *a, **k):
        raw = real(path, *a, **k)
        raw["prefs"].someCallback = matfile.MatOpaque("function_handle")
        return raw
    monkeypatch.setattr(prefs.matfile, "loadmat", with_handle)
    stamp = fresh_prefs.stat().st_mtime_ns
    with pytest.raises(prefs.PrefsFileError, match="cannot write back"):
        prefs.set_pref("interpMethod", "linear", save=True)
    assert fresh_prefs.stat().st_mtime_ns == stamp
    assert prefs.get_pref("interpMethod") == "nearest"
    monkeypatch.setattr(prefs.matfile, "loadmat", lambda *a, **k: 1 / 0)
    with pytest.raises(prefs.PrefsFileError, match="Could not read"):
        prefs.save_prefs({"interpMethod": "linear"})
    assert fresh_prefs.stat().st_mtime_ns == stamp


def test_cellstr():
    c = prefs.cellstr(["a", "bc"])
    assert c.dtype == object and c.shape == (1, 2) and list(c.ravel()) == ["a", "bc"]
    assert prefs.cellstr([]).shape == (0, 0)
