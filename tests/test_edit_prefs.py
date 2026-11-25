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


# ----------------------------- a read while MATLAB rewrites the file (core/prefs.py _read_prefs_file)
_REAL_LOADMAT = matfile.loadmat


def _reads(monkeypatch, *results):
    """matfile.loadmat as save_prefs calls it, answering ``results`` in turn ('file': the file
    as it is; an exception class: raised); the reads are counted in the returned list. (Never
    monkeypatch.undo() here: it would also undo the fixtures' MRPY_MRDEFAULTS.)"""
    calls = []

    def fake(src, *a, **k):
        calls.append(1)
        r = results[min(len(calls), len(results)) - 1]
        if isinstance(r, type) and issubclass(r, Exception):
            raise r("half-written file")
        return _REAL_LOADMAT(src, *a, **k) if isinstance(r, str) and r == "file" else r
    monkeypatch.setattr(prefs.matfile, "loadmat", fake)
    monkeypatch.setattr(prefs, "REREAD_PAUSE", 0.0)
    return calls


def test_save_prefs_refuses_a_read_without_the_preferences(fresh_prefs, monkeypatch):
    """A read landing while MATLAB rewrites the file may parse with only the header, or figloc
    without prefs: writing back would leave only the changed preference. The file is read again
    after a pause; still no complete prefs struct (MATLAB never saves 5 fields or fewer,
    saveMrDefaults.m:36-39): PrefsFileError, nothing written."""
    _matlab_prefs_file(fresh_prefs)
    prefs.reload_prefs()
    stamp = fresh_prefs.stat().st_mtime_ns
    figloc_only = {"figloc": matfile.MatStruct(mrLoadRetGUI=np.zeros((1, 4)))}
    for partial in ({}, figloc_only, {"figloc": None, "prefs": None}):
        calls = _reads(monkeypatch, partial)
        with pytest.raises(prefs.PrefsFileError, match="holds no prefs struct"):
            prefs.set_pref("interpMethod", "linear", save=True)
        assert len(calls) == 2 and fresh_prefs.stat().st_mtime_ns == stamp
        assert prefs.get_pref("interpMethod") == "nearest"          # the session's value too
    # a small prefs struct, and the file changes between the reads: MATLAB is still writing
    seen = []

    def changing(src, *a, **k):
        seen.append(1)
        if len(seen) == 1:
            with open(fresh_prefs, "ab") as fh:
                fh.write(b"\0" * 8)
            return {"figloc": None, "prefs": matfile.MatStruct(a=1.0, b=2.0)}
        return {"figloc": None, "prefs": matfile.MatStruct(a=1.0)}
    monkeypatch.setattr(prefs.matfile, "loadmat", changing)
    size = fresh_prefs.stat().st_size + 8
    with pytest.raises(prefs.PrefsFileError, match="only 1 field"):
        prefs.save_prefs({"interpMethod": "linear"})
    assert len(seen) == 2 and fresh_prefs.stat().st_size == size            # (not written)


def test_save_prefs_reads_again_when_matlab_was_writing(fresh_prefs, monkeypatch):
    """The second read finds MATLAB's whole file: saved, every preference kept. A read that
    fails (a truncated file) is tried again too."""
    before = _matlab_prefs_file(fresh_prefs)
    prefs.reload_prefs()
    calls = _reads(monkeypatch, {"figloc": before["figloc"]}, "file")
    prefs.save_prefs({"interpMethod": "linear"})
    assert len(calls) == 2
    after = _REAL_LOADMAT(str(fresh_prefs))["prefs"]
    assert list(after.keys()) == list(before["prefs"].keys()) and after.interpMethod == "linear"
    calls = _reads(monkeypatch, ValueError, "file")
    prefs.save_prefs({"interpMethod": "cubic"})
    assert len(calls) == 2
    after = _REAL_LOADMAT(str(fresh_prefs))["prefs"]
    assert list(after.keys()) == list(before["prefs"].keys()) and after.interpMethod == "cubic"
    calls = _reads(monkeypatch, ValueError)
    with pytest.raises(prefs.PrefsFileError, match="Could not read .*half-written file"):
        prefs.save_prefs({"interpMethod": "linear"})
    assert len(calls) == 2


def test_save_prefs_accepts_a_small_file_that_stays_the_same(fresh_prefs, monkeypatch):
    """A file with 5 preferences or fewer that does not change between the two reads is not
    MATLAB's half-written one (MATLAB never writes it): mrPyTools made it when there was no
    file. It is updated, so that a later save does not refuse mrPyTools' own file."""
    monkeypatch.setattr(prefs, "REREAD_PAUSE", 0.0)
    prefs.set_pref("interpMethod", "linear", save=True)       # no file: one preference written
    assert list(matfile.loadmat(str(fresh_prefs))["prefs"].keys()) == ["interpMethod"]
    prefs.reload_prefs()                                       # (a later session)
    prefs.set_pref("roiContourWidth", 2.0, save=True)
    saved = matfile.loadmat(str(fresh_prefs))["prefs"]
    assert saved.interpMethod == "linear" and saved.roiContourWidth == 2.0


def test_reread_pref_reads_one_preference_from_the_file(fresh_prefs, monkeypatch):
    """reread_pref: the file's value now (MATLAB may have saved it since); the session's other
    values stay; a preference the file lacks falls back to the default; a file that does not
    read completely raises, so that no half-read value is used."""
    _matlab_prefs_file(fresh_prefs)
    prefs.reload_prefs()
    prefs.set_pref("roiContourWidth", 3.0)                     # this session only
    raw = matfile.loadmat(str(fresh_prefs))
    raw["prefs"].selectedPlugins = prefs.cellstr(["Default", "GLM_v2", "pRF", "mlrAnatomy"])
    raw["prefs"].rmfield("site")
    matfile.savemat(str(fresh_prefs), raw, compress=False)     # MATLAB saved meanwhile
    assert list(prefs.get_pref("selectedPlugins").ravel()) == ["Default", "GLM_v2", "pRF"]
    assert list(prefs.reread_pref("selectedPlugins").ravel())[-1] == "mlrAnatomy"
    assert list(prefs.get_pref("selectedPlugins").ravel())[-1] == "mlrAnatomy"
    assert prefs.get_pref("site") == "NIH" and prefs.reread_pref("site") == "NYU"   # (default)
    assert prefs.get_pref("roiContourWidth") == 3.0
    _reads(monkeypatch, {})
    with pytest.raises(prefs.PrefsFileError, match="selectedPlugins was not read"):
        prefs.reread_pref("selectedPlugins")
    assert list(prefs.get_pref("selectedPlugins").ravel())[-1] == "mlrAnatomy"
