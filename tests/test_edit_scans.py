"""Tests for edit/scans.py: Edit > Scan > Add Scan, Copy scan(s)..., Paste Scan, Delete Scan, Link
and Unlink Stimfile, on synthetic sessions (tests/_session_factory.py) in tmp_path; and for the
file helpers they use, io/tseries.py's ports of saveNewTSeries.m (a file), copyNiftiFile.m and
linkFile.m.

What MATLAB's code writes, checked here on the files: mrSession.mat's scanParams with isscan's 15
fields in orderfields' order, the pasted scan's params (description, junk frames, frames, original
file and group kept; header, voxel size, frames and frame period read from the copied file), an
empty auxParams entry for a new scan, tseries-<yymmdd>-<HHMMSS> names for pasted scans (Add Scan:
<mmddyy>), byte copies of the time series (with the .hdr/.img pair and an associated .mat)."""

import filecmp
import os
import re

import numpy as np
import pytest

from _session_factory import make_session
from mrpytools.core.mlr import mlr
from mrpytools.core.view import view_get, view_set
from mrpytools.edit import scans as ES
from mrpytools.io import matfile, nifti
from mrpytools.io import tseries as TS
from mrpytools.io.matfile import MatStruct

_FIELDS = sorted(ES.SCAN_FIELDS)


@pytest.fixture
def sess(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    datas = [rng.normal(100, 5, (4, 5, 3, 8)).astype(np.float32) for _ in range(3)]
    v = make_session(str(tmp_path), datas, monkeypatch=monkeypatch, descriptions=["a", "b", "c"])
    mlr.reset_hooks()                       # (make_session silenced mlr.warn: record it again)
    monkeypatch.setattr(mlr, "clipboard", [])
    yield v, tmp_path
    mlr.reset()


def _saved_groups(root):
    s = matfile.loadmat(os.path.join(str(root), "mrSession.mat"))
    return matfile.as_list(s["groups"])


def _scan_params(root, g=1):
    return matfile.as_list(_saved_groups(root)[g - 1].scanParams)


def _aux(root, g=1):
    return matfile.as_list(_saved_groups(root)[g - 1].auxParams)


def _cell(x):
    return [str(e) for e in matfile.as_list(x)]


# ------------------------------------------------------------------------------------- helpers
def test_isscan_strict_is_isscans_one_output_form(sess, headless_ui):
    v, _ = sess
    sp = view_get(v, "scanParams", 1)
    assert sorted(sp.keys()) == _FIELDS and ES.isscan_strict(sp)
    less = sp.copy(deep=False)
    less.rmfield("vol2mag")
    assert not ES.isscan_strict(less)
    assert headless_ui.warnings[-1] == "Invalid scanParams, missing field: vol2mag"
    more = sp.copy(deep=False)
    more.extra = 1.0
    assert not ES.isscan_strict(more) and not ES.isscan_strict("not a struct")


def test_new_tseries_name_moves_on_past_existing_files(tmp_path):
    from datetime import datetime
    now = datetime(2026, 11, 25, 13, 45, 59)
    assert TS.new_tseries_name(str(tmp_path), ".nii", now=now) == "tseries-261125-134559.nii"
    assert TS.new_tseries_name(str(tmp_path), ".img", "%m%d%y", now=now) == "tseries-112526-134559.img"
    (tmp_path / "tseries-261125-134559.hdr").write_bytes(b"")     # the pair's partner counts too
    assert TS.new_tseries_name(str(tmp_path), ".img", now=now) == "tseries-261125-134600.img"
    assert ES.new_tseries_name is TS.new_tseries_name               # (re-exported)


def test_copy_nifti_file(tmp_path, headless_ui):
    src = tmp_path / "src"
    src.mkdir()
    d = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    nifti.write_nifti(str(src / "a.img"), d)
    (src / "a.mat").write_bytes(b"associated")
    assert TS.copy_nifti_file(str(src / "a.hdr"), str(tmp_path / "b.img"))
    for e in ("hdr", "img", "mat"):
        assert filecmp.cmp(src / f"a.{e}", tmp_path / f"b.{e}", shallow=False)
    # an existing destination: askuser, whose answer without a GUI is No
    assert not TS.copy_nifti_file(str(src / "a.img"), str(tmp_path / "b.img"))
    assert headless_ui.calls_to("ask_question")[-1].args[0].endswith("File b.img already exists, overwrite")
    # a missing partner: copyNiftiFile's warning, nothing copied
    os.remove(src / "a.img")
    assert not TS.copy_nifti_file(str(src / "a.hdr"), str(tmp_path / "c.hdr"))
    assert "Could not find nifti file" in headless_ui.warnings[-1]
    assert not (tmp_path / "c.hdr").exists()
    assert ES.copy_nifti_file is TS.copy_nifti_file and \
        ES.save_new_tseries_file is TS.save_new_tseries_file      # (re-exported)


def test_copy_nifti_file_links(tmp_path, headless_ui):
    """makeLink 1: symbolic links, relative to the link's directory as linkFile makes them (they
    survive moving the session); 2: hard links."""
    src = tmp_path / "data" / "src"
    src.mkdir(parents=True)
    nifti.write_nifti(str(src / "a.nii"), np.zeros((2, 2, 2), np.float32))
    (src / "a.mat").write_bytes(b"x")
    out = tmp_path / "data" / "out"
    out.mkdir()
    assert TS.copy_nifti_file(str(src / "a.nii"), str(out / "b.nii"), make_link=1)
    for e in ("nii", "mat"):
        assert os.path.islink(out / f"b.{e}")
        assert os.readlink(out / f"b.{e}") == os.path.join("..", "src", f"a.{e}")
        assert filecmp.cmp(src / f"a.{e}", out / f"b.{e}", shallow=False)
    assert headless_ui.messages[-1].startswith("(copyNiftiFile) Linking file ")
    assert TS.copy_nifti_file(str(src / "a.nii"), str(out / "c.nii"), make_link=2)
    assert not os.path.islink(out / "c.nii")
    assert os.stat(out / "c.nii").st_ino == os.stat(src / "a.nii").st_ino


# -------------------------------------------------------------------------- copy and paste
def test_copy_scans_puts_params_and_paths_on_the_clipboard(sess, headless_ui, monkeypatch):
    v, root = sess
    monkeypatch.setattr(mlr.ui, "select_from_list", lambda title, items, pre=None, **k: [1, 3])
    assert ES.copy_scans(v) == [1, 3]
    assert len(mlr.clipboard) == 2
    for item, s in zip(mlr.clipboard, (1, 3)):
        assert set(item.keys()) == {"scanParams", "tseries"}
        assert item.tseries == os.path.join(str(root), "Raw", "TSeries", f"run0{s}.nii")
        assert item.scanParams.fileName is None
        stored = view_get(v, "scanParams", s)
        assert stored.fileName == f"run0{s}.nii"                 # the session's own is untouched
        assert item.scanParams.description == stored.description
        assert item.scanParams.niftiHdr is not stored.niftiHdr   # a copy, as MATLAB's values
    # cancelled: the clipboard is left as it was (MATLAB empties it)
    monkeypatch.setattr(mlr.ui, "select_from_list", lambda *a, **k: None)
    before = mlr.clipboard
    assert ES.copy_scans(v) is None and mlr.clipboard is before


def test_copy_scans_dialog_entries_and_single_scan(sess, headless_ui, monkeypatch):
    v, root = sess
    seen = {}

    def choose(title, items, pre=None, **k):
        seen.update(title=title, items=list(items), pre=list(pre or []))
        return [4]                                            # 'All'
    monkeypatch.setattr(mlr.ui, "select_from_list", choose)
    assert ES.copy_scans(v) == [1, 2, 3]
    assert seen["title"] == "Select Scans to copy"
    assert seen["items"] == ["1:a (run01.nii)", "2:b (run02.nii)", "3:c (run03.nii)", "All"]
    assert seen["pre"] == [1]
    # one scan in the group: taken without asking
    view_set(v, "deleteScan", 3)
    view_set(v, "deleteScan", 2)
    n_calls = len(headless_ui.calls_to("select_from_list"))
    assert ES.copy_scans(v) == [1] and len(mlr.clipboard) == 1
    assert len(headless_ui.calls_to("select_from_list")) == n_calls


def test_paste_scans_writes_what_matlab_writes(sess, headless_ui, monkeypatch):
    """GLM_v2's pasteScanCallback: saveNewTSeries with the copied file -- a byte copy named
    tseries-<yymmdd>-<HHMMSS>.nii -- and the copied params, each scan saved into mrSession.mat."""
    v, root = sess
    # give scan 2 params of its own to follow through the copy
    g = mlr.groups[0]
    sp2 = g.scanParams[1]
    sp2.description, sp2.junkFrames, sp2.nFrames = "copied scan", 2.0, 5.0
    ES.copy_scans(v, [2, 3])
    view_set(v, "newGroup", "Copies")
    view_set(v, "curGroup", 2)
    names = ES.paste_scans(v)
    assert len(names) == 2 and len(set(names)) == 2
    assert all(re.fullmatch(r"tseries-\d{6}-\d{6}\.nii", n) for n in names)
    ts = os.path.join(str(root), "Copies", "TSeries")
    for name, s in zip(names, (2, 3)):
        assert filecmp.cmp(os.path.join(ts, name),
                           os.path.join(str(root), "Raw", "TSeries", f"run0{s}.nii"), shallow=False)
    saved = _scan_params(root, 2)
    assert [sp.fileName for sp in saved] == names
    raw = _scan_params(root, 1)
    for sp, src in zip(saved, (raw[1], raw[2])):
        assert list(sp.keys()) == _FIELDS                         # isscan's fields, orderfields
        for f in ("description", "junkFrames", "nFrames", "totalJunkedFrames", "vol2tal",
                  "vol2mag", "fileType", "totalFrames", "framePeriod"):
            assert matfile.mat_diff(sp[f], src[f]) == [], f
        assert matfile.mat_diff(sp.voxelSize, src.voxelSize) == []
        assert matfile.mat_diff(sp.dataSize, src.dataSize) == []
        # the original file and group stay the copied scan's (newScan keeps them)
        assert _cell(sp.originalFileName) == _cell(src.originalFileName)
        assert _cell(sp.originalGroupName) == _cell(src.originalGroupName)
    assert saved[0].description == "copied scan" and saved[0].junkFrames == 2.0 \
        and saved[0].nFrames == 5.0
    # a new scan gets an empty auxParams entry
    aux = _aux(root, 2)
    assert len(aux) == 2
    # pasting again gives new files (names move on by a second)
    again = ES.paste_scans(v)
    assert len(again) == 2 and not set(again) & set(names)


def test_paste_scans_with_nothing_or_invalid_on_the_clipboard(sess, headless_ui, monkeypatch):
    v, root = sess
    monkeypatch.setattr(mlr, "clipboard", [MatStruct(name="an overlay")])
    assert ES.paste_scans(v) is None
    assert headless_ui.warnings[-1].startswith("(paste scan) Cannot paste. Clipboard does not "
                                               "contain valid scans.")
    ES.copy_scans(v, [1])
    bad = mlr.clipboard[0].scanParams
    bad.rmfield("vol2tal")
    n = view_get(v, "nScans")
    assert ES.paste_scans(v) == []
    assert headless_ui.warnings[-1].startswith("(paste scan) Could not paste scan ")
    assert view_get(v, "nScans") == n


def test_paste_of_a_hdr_img_pair(tmp_path, monkeypatch):
    """A scan stored as .hdr/.img: both files are copied, under the new name."""
    rng = np.random.default_rng(1)
    v = make_session(str(tmp_path), [rng.normal(size=(3, 3, 2, 4)).astype(np.float32)],
                     monkeypatch=monkeypatch)
    try:
        ts = os.path.join(str(tmp_path), "Raw", "TSeries")
        d, h = nifti.read_nifti(os.path.join(ts, "run01.nii"))
        nifti.write_nifti(os.path.join(ts, "pair.img"), d.astype(np.float32), h)
        view_set(v, "newScan", MatStruct(fileName="pair.img", description="pair"))
        monkeypatch.setattr(mlr, "clipboard", [])
        ES.copy_scans(v, [2])
        (name,) = ES.paste_scans(v)
        assert name.endswith(".img")
        stem = os.path.join(ts, os.path.splitext(name)[0])
        assert filecmp.cmp(stem + ".img", os.path.join(ts, "pair.img"), shallow=False)
        assert filecmp.cmp(stem + ".hdr", os.path.join(ts, "pair.hdr"), shallow=False)
        assert view_get(v, "description", 3) == "pair"
    finally:
        mlr.reset()


def test_save_new_tseries_file_defaults(sess):
    """saveNewTSeries(view, filename) without scanParams: description '', no junk frames, all
    the file's frames, the original file and group the new scan's own."""
    v, root = sess
    src = os.path.join(str(root), "Raw", "TSeries", "run01.nii")
    name = TS.save_new_tseries_file(v, src)
    n = view_get(v, "nScans")
    assert view_get(v, "tSeriesFile", n) == name
    sp = view_get(v, "scanParams", n)
    assert sp.description == "" and sp.junkFrames == 0 and sp.nFrames == 8 and sp.totalFrames == 8
    assert _cell(sp.originalFileName) == [name] and _cell(sp.originalGroupName) == ["Raw"]


def test_save_new_tseries_with_a_file_name(sess, headless_ui):
    """io/tseries.py save_new_tseries given a file (saveNewTSeries.m's file branch): the copy is
    named after scanParams.fileName -- or a new tseries name --, so that viewSet newScan finds
    it, also from the group's own TSeries directory; a copy that does not happen adds no scan."""
    v, root = sess
    ts = os.path.join(str(root), "Raw", "TSeries")
    _, name = TS.save_new_tseries(v, os.path.join(ts, "run02.nii"),
                                  MatStruct(fileName="mine.nii", junkFrames=1.0, description="d"))
    assert name == "mine.nii" and view_get(v, "tSeriesFile", 4) == "mine.nii"
    assert filecmp.cmp(os.path.join(ts, "mine.nii"), os.path.join(ts, "run02.nii"), shallow=False)
    assert view_get(v, "description", 4) == "d" and view_get(v, "junkFrames", 4) == 1
    _, name = TS.save_new_tseries(v, os.path.join(ts, "run03.nii"))
    assert re.fullmatch(r"tseries-\d{6}-\d{6}\.nii", name) and view_get(v, "nScans") == 5
    # the destination is scan 4's file: refused, naming the scan (not in MATLAB: copying over it
    # would replace scan 4's data and leave two scans on one file); MATLAB's question with
    # protect_scan_files=False -- the answer No: nothing copied, no scan, no name
    _, name = TS.save_new_tseries(v, os.path.join(ts, "run03.nii"), MatStruct(fileName="mine.nii"))
    assert name is None and view_get(v, "nScans") == 5
    assert headless_ui.warnings[-1].startswith("(saveNewTSeries) mine.nii is the time series file "
                                               "of scan 4 (d) of group Raw: not overwritten")
    _, name = TS.save_new_tseries(v, os.path.join(ts, "run03.nii"), MatStruct(fileName="mine.nii"),
                                  protect_scan_files=False)
    assert name is None and view_get(v, "nScans") == 5
    assert headless_ui.calls_to("ask_question")[-1].args[0].startswith("(saveNewTSeries) File mine")


def test_save_new_tseries_of_an_array_is_unchanged(sess):
    """The averaging, concatenation and motion compensation path (an array): a float32 NIfTI with
    the niftiFileExtension preference's extension, named tseries-<yymmdd>-<HHMMSS>."""
    v, root = sess
    data = np.random.default_rng(3).normal(size=(4, 5, 3, 6)).astype(np.float32)
    hdr = nifti.read_header(os.path.join(str(root), "Raw", "TSeries", "run01.nii"))
    _, name = TS.save_new_tseries(v, data, MatStruct(fileName=None, junkFrames=0.0,
                                                     description="ave", nFrames=6.0), hdr)
    assert re.fullmatch(r"tseries-\d{6}-\d{6}\.img", name)
    back, h = nifti.read_nifti(os.path.join(str(root), "Raw", "TSeries", name))
    assert np.array_equal(back, data.astype(float)) and h.matlab_datatype == "float32"
    assert view_get(v, "tSeriesFile", 4) == name and view_get(v, "description", 4) == "ave"


# ------------------------------------------------------------------------------------ delete
def test_delete_scans(sess, headless_ui, monkeypatch):
    v, root = sess
    seen = {}

    def choose(title, items, pre=None, **k):
        seen.update(title=title, items=list(items), pre=list(pre or []))
        return [1, 3]
    monkeypatch.setattr(mlr.ui, "select_from_list", choose)
    view_set(v, "curScan", 3)
    assert ES.delete_scans(v) == ["run01.nii", "run03.nii"]
    assert seen["title"] == "Choose Scans" and seen["pre"] == [3]     # selectInList(v,'scans')
    assert [sp.fileName for sp in _scan_params(root)] == ["run02.nii"]
    assert view_get(v, "nScans") == 1 and view_get(v, "curScan") == 1
    assert "Scan for file run01.nii deleted." in headless_ui.messages
    assert headless_ui.messages[-1] == "To remove the nifti files for these deleted scans run mrCleanDir"
    for f in ("run01.nii", "run03.nii"):                              # the files stay
        assert os.path.isfile(os.path.join(str(root), "Raw", "TSeries", f))


def test_delete_scans_cancelled_bad_numbers_and_empty_group(sess, headless_ui, monkeypatch):
    v, root = sess
    monkeypatch.setattr(mlr.ui, "select_from_list", lambda *a, **k: None)
    assert ES.delete_scans(v) is None and view_get(v, "nScans") == 3
    assert ES.delete_scans(v, [2, 7]) is None and view_get(v, "nScans") == 3
    assert headless_ui.messages[-1] == "(mrDeleteScans) No scans 7"
    view_set(v, "newGroup", "Empty")
    view_set(v, "curGroup", 2)
    assert ES.delete_scans(v) is None
    assert headless_ui.messages[-1] == "(mrLoadRetGUI) No scans in group Empty to delete"


def test_delete_scans_finds_the_file_in_the_current_group(sess, headless_ui, monkeypatch):
    """deleteScans looks each file name up with viewGet scanNum -- in every group, in MATLAB,
    which deletes the first match's number in the current group. Here the chosen number goes."""
    v, root = sess
    ts2 = os.path.join(str(root), "Other", "TSeries")
    view_set(v, "newGroup", "Other")
    view_set(v, "curGroup", 2)
    os.makedirs(ts2, exist_ok=True)
    raw = os.path.join(str(root), "Raw", "TSeries")
    import shutil
    for f in ("run03.nii", "run01.nii"):        # Other: scan 1 = run03, scan 2 = run01
        shutil.copy(os.path.join(raw, f), os.path.join(ts2, f))
        view_set(v, "newScan", MatStruct(fileName=f))
    # MATLAB: run01 is scan 1 of Raw (the first group), so it would delete Other's scan 1 (run03)
    assert view_get(v, "scanNum", "run01.nii")[0].ravel().tolist() == [1, 2]
    assert ES.delete_scans(v, [2]) == ["run01.nii"]
    assert [view_get(v, "tSeriesFile", s) for s in range(1, view_get(v, "nScans") + 1)] == \
        ["run03.nii"]
    assert view_get(v, "nScans", 1) == 3                              # Raw untouched


def test_delete_scans_of_twins_deletes_the_chosen_one(sess, headless_ui, monkeypatch):
    """Two scans of one file (Add Scan of a file already in TSeries makes such twins): MATLAB's
    lookup by file name deletes the first twin whichever is chosen -- the scan that stays then
    has the other one's description, frames and stimfile. Here the chosen scan goes."""
    v, root = sess
    etc = root / "Etc"
    etc.mkdir(exist_ok=True)
    monkeypatch.setattr("mrpytools.edit.objects.edit_group", lambda v: True)
    ES.add_scan(v, os.path.join(str(root), "Raw", "TSeries", "run02.nii"))   # scan 4 = run02 too
    mlr.groups[0].scanParams[3].description = "the twin"
    view_set(v, "stimFilename", "twin.mat", 4)
    view_set(v, "stimFilename", "first.mat", 2)
    assert ES.delete_scans(v, [4]) == ["run02.nii"]
    names = [sp.fileName for sp in _scan_params(root)]
    assert names == ["run01.nii", "run02.nii", "run03.nii"]
    assert _scan_params(root)[1].description == "b"                   # the first twin stays
    assert [a.get("stimFileName") for a in _aux(root)][1] == "first.mat"
    # several at once, highest first: the numbers of those still to go do not move
    assert ES.delete_scans(v, [1, 3]) == ["run01.nii", "run03.nii"]
    assert [sp.fileName for sp in _scan_params(root)] == ["run02.nii"]
    assert headless_ui.messages[-3:-1] == ["Scan for file run03.nii deleted.",
                                           "Scan for file run01.nii deleted."]


def test_delete_scans_keeps_the_stimfile_links_with_their_scans(sess, headless_ui):
    """Delete Scan removes the scans' auxParams too (MATLAB's deleteScan leaves them, so every
    later scan reads its predecessor's stimfile); ``fix_aux_params=False`` reproduces MATLAB."""
    v, root = sess
    (root / "Etc").mkdir(exist_ok=True)
    for s in (1, 2, 3):
        view_set(v, "stimFilename", f"s{s}.mat", s)
    ES.delete_scans(v, [1])
    assert [a.stimFileName for a in _aux(root)] == ["s2.mat", "s3.mat"]
    assert view_get(v, "stimFileName", 1) == [str(root / "Etc" / "s2.mat")]
    ES.delete_scans(v, [1], fix_aux_params=False)                   # MATLAB's
    assert [a.stimFileName for a in _aux(root)] == ["s2.mat", "s3.mat"]
    assert view_get(v, "tSeriesFile", 1) == "run03.nii"
    assert view_get(v, "stimFileName", 1) == [str(root / "Etc" / "s2.mat")]


# --------------------------------------------------------------------------------- add scan
def test_add_scan_copies_a_file_from_elsewhere(sess, headless_ui, monkeypatch, tmp_path_factory):
    v, root = sess
    other = tmp_path_factory.mktemp("elsewhere")
    d = np.random.default_rng(2).normal(size=(4, 5, 3, 6)).astype(np.float32)
    h = nifti.read_header(os.path.join(str(root), "Raw", "TSeries", "run01.nii"))
    nifti.write_nifti(str(other / "new.nii"), d, h)
    edits = []
    monkeypatch.setattr("mrpytools.edit.objects.edit_group", lambda v: edits.append(v) or True)
    monkeypatch.setattr(mlr.ui, "get_file", lambda title, start_path=None, filterspec=None, **k:
                        (edits.append((title, start_path, filterspec)), str(other / "new.nii"))[1])
    name = ES.add_scan(v)
    assert edits[0] == ("Add scan: choose nifti file", os.path.join(str(root), "Raw", "TSeries"),
                        "*.img")
    assert edits[1] is v                                  # then Edit Group's dialog
    # niftiFileExtension (.img by default): written as a .hdr/.img pair, named mmddyy
    assert re.fullmatch(r"tseries-\d{6}-\d{6}\.img", name)
    ts = os.path.join(str(root), "Raw", "TSeries")
    back, _ = nifti.read_nifti(os.path.join(ts, name))
    assert np.array_equal(back, d.astype(float))
    n = view_get(v, "nScans")
    assert n == 4 and view_get(v, "tSeriesFile", 4) == name
    sp = _scan_params(root)[3]
    assert list(sp.keys()) == _FIELDS and sp.description == "" and sp.junkFrames == 0
    assert sp.nFrames == 6 and sp.totalFrames == 6
    assert _cell(sp.originalFileName) == [name] and _cell(sp.originalGroupName) == ["Raw"]


def test_add_scan_uses_a_file_in_the_tseries_directory(sess, monkeypatch):
    v, root = sess
    ts = os.path.join(str(root), "Raw", "TSeries")
    import shutil
    shutil.copy(os.path.join(ts, "run02.nii"), os.path.join(ts, "extra.nii"))
    monkeypatch.setattr("mrpytools.edit.objects.edit_group", lambda v: True)
    before = set(os.listdir(ts))
    assert ES.add_scan(v, os.path.join(ts, "extra.nii")) == "extra.nii"
    assert set(os.listdir(ts)) == before                  # nothing written
    assert view_get(v, "tSeriesFile", 4) == "extra.nii"


def test_add_scan_cancelled_or_invalid(sess, monkeypatch):
    v, root = sess
    assert ES.add_scan(v) is None                         # no GUI: the file dialog is cancelled
    with pytest.raises(RuntimeError, match="Invalid nifti file"):
        ES.add_scan(v, os.path.join(str(root), "no_such_file.nii"))
    assert view_get(v, "nScans") == 3


def test_add_scan_without_a_gui_runs_edit_group(sess, headless_ui, monkeypatch):
    """Edit Group's dialog without a GUI keeps the values; mrSession.mat is saved again."""
    v, root = sess
    ts = os.path.join(str(root), "Raw", "TSeries")
    ES.add_scan(v, os.path.join(ts, "run01.nii"))
    assert headless_ui.calls_to("params_dialog")[-1].args[0] == "Edit group Raw"
    assert len(_scan_params(root)) == 4


# ---------------------------------------------------------------------------- stimfiles
def test_link_and_unlink_stimfile(sess, monkeypatch):
    v, root = sess
    etc = os.path.join(str(root), "Etc")
    os.makedirs(etc, exist_ok=True)
    stim = os.path.join(etc, "stim01.mat")
    matfile.savemat(stim, {"x": 1.0})
    seen = []
    monkeypatch.setattr(mlr.ui, "get_file", lambda title, start_path=None, filterspec=None, **k:
                        (seen.append((title, start_path, filterspec)), stim)[1])
    view_set(v, "curScan", 2)
    assert ES.link_stimfile(v) == "stim01.mat"
    assert seen == [("Link Stimfile: choose matlab file", etc, "*.mat")]
    assert _aux(root)[1].stimFileName == "stim01.mat"
    assert view_get(v, "stimFileName") == [stim]
    assert ES.unlink_stimfile(v) == 2
    assert matfile.is_empty(_aux(root)[1].get("stimFileName"))
    assert view_get(v, "stimFileName") == []


def test_link_stimfile_must_be_in_etc(sess, tmp_path_factory):
    v, root = sess
    elsewhere = tmp_path_factory.mktemp("stims") / "stim.mat"
    matfile.savemat(str(elsewhere), {"x": 1.0})
    with pytest.raises(RuntimeError, match="Stimfile must be in the Etc directory"):
        ES.link_stimfile(v, str(elsewhere))
    with pytest.raises(RuntimeError, match="Invalid stimfile file"):
        ES.link_stimfile(v, os.path.join(str(root), "Etc", "missing.mat"))
    assert ES.link_stimfile(v) is None                    # no GUI: cancelled


def test_link_and_unlink_stimfile_refused_without_a_scan(sess, headless_ui, monkeypatch):
    """A group with no scans: MATLAB's viewSet stimfilename sets nothing but saves, and the menu
    items report nothing; here they refuse with a message, ask for no file and save nothing."""
    v, root = sess
    view_set(v, "newGroup", "Empty")
    view_set(v, "curGroup", 2)
    etc = root / "Etc"
    etc.mkdir(exist_ok=True)
    matfile.savemat(str(etc / "stim.mat"), {"x": 1.0})
    stamp = os.stat(root / "mrSession.mat").st_mtime_ns
    asked = []
    monkeypatch.setattr(mlr.ui, "get_file", lambda *a, **k: asked.append(a) or str(etc / "stim.mat"))
    assert ES.link_stimfile(v) is None and not asked
    assert headless_ui.warnings[-1] == ("(linkStimfile) No scan in group Empty: no stimfile "
                                        "linked")
    assert ES.link_stimfile(v, str(etc / "stim.mat")) is None
    assert ES.unlink_stimfile(v) is None
    assert headless_ui.warnings[-1] == ("(unlinkStimfile) No scan in group Empty: no stimfile "
                                        "unlinked")
    assert os.stat(root / "mrSession.mat").st_mtime_ns == stamp
    from mrpytools.plugins import registry as R
    assert R.menu_entry("unlinkStimfileMenuItem").done_text(None) is None   # (no status line)


# ------------------------------------------------------------------------- the menu items
def test_edit_scan_menu_items_run_the_commands(sess, monkeypatch):
    from mrpytools.plugins import registry as R
    v, root = sess
    for name, fn in (("addScanMenuItem", "add_scan"), ("copyScanMenuItem", "copy_scans"),
                     ("pasteScanMenuItem", "paste_scans"), ("deleteScanMenuItem", "delete_scans"),
                     ("linkStimfileMenuItem", "link_stimfile"),
                     ("unlinkStimfileMenuItem", "unlink_stimfile")):
        e = R.menu_entry(name)
        assert e.run == f"mrpytools.edit.scans:{fn}" and R.entry_enabled(e, v), name
        # those that change the scans wait for an analysis computing in the background
        assert e.concurrent == (name == "copyScanMenuItem"), name
    ES.copy_scans(v, [1])
    assert R.menu_entry("copyScanMenuItem").done_text([1]) == "Copied 1 scan (1) to the clipboard"
    out = R.menu_entry("pasteScanMenuItem").call(v)
    assert R.menu_entry("pasteScanMenuItem").done_text(out) == f"Pasted 1 scan: {out[0]}"
    assert R.menu_entry("deleteScanMenuItem").done_text(None) is None
    assert R.menu_entry("unlinkStimfileMenuItem").done_text(2) == "Unlinked the stimfile of scan 2"
