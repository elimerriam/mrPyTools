"""Tests for io/tseries.py: saveNewTSeries' clean-up when a write or the new scan fails, and the
move of a finished file into TSeries (save_new_tseries(..., move=True), move_file), which Apply
MotionComp Transforms' install uses. Synthetic sessions in tmp (tests/_session_factory.py)."""

import errno
import os

import numpy as np
import pytest

from _session_factory import make_session
from mrpytools.core.mlr import SessionChangedError, close_session, mlr
from mrpytools.core.view import view_get
from mrpytools.io import nifti
from mrpytools.io import tseries as TS
from mrpytools.io.matfile import MatStruct


@pytest.fixture
def sess(tmp_path, headless_ui):
    v = make_session(str(tmp_path / "s"), [np.ones((4, 5, 3, 6), np.float32)], junk=0)
    headless_ui.calls.clear()
    yield v
    close_session()


def _listing(v):
    return sorted(os.listdir(view_get(v, "tseriesdir")))


def _sp(**kw):
    sp = MatStruct(fileName=None, junkFrames=0.0, description="new")
    for k, val in kw.items():
        sp[k] = val
    return sp


@pytest.mark.parametrize("ext", [".img", ".nii"])
def test_a_failed_write_leaves_no_file(sess, monkeypatch, ext):
    """A write that fails half-way (a full disk) leaves no partial NIfTI in TSeries (MATLAB's
    cbiWriteNifti does); nothing is added, mrSession.mat is not written."""
    v = sess
    before = _listing(v)
    real = nifti.write_nifti

    def full(path, data, *a, **k):
        real(path, np.asarray(data)[..., :2], *a, **k)          # a part was written
        raise OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr(nifti, "write_nifti", full)
    with pytest.raises(OSError, match="No space left"):
        TS.save_new_tseries(v, np.zeros((4, 5, 3, 6)), _sp(fileName="new" + ext))
    assert _listing(v) == before and int(view_get(v, "nScans")) == 1
    # a file of that name that was there before is not removed (MATLAB writes over it)
    old = os.path.join(view_get(v, "tseriesdir"), "old.nii")
    open(old, "wb").write(b"x")
    with pytest.raises(OSError):
        TS.save_new_tseries(v, np.zeros((4, 5, 3, 6)), _sp(fileName="old.nii"))
    assert os.path.exists(old)


def test_a_scan_that_cannot_be_added_leaves_no_file(sess, monkeypatch, headless_ui):
    """viewSet newScan fails before adding the scan: the file this call wrote goes. A scan that
    was added keeps its file, also when its save of mrSession.mat is declined."""
    v = sess
    before = _listing(v)
    real = TS.view_set

    def refuse(w, param, *a):
        if param == "newScan":
            raise RuntimeError("Invalid scanParams.")
        return real(w, param, *a)
    monkeypatch.setattr(TS, "view_set", refuse)
    with pytest.raises(RuntimeError, match="Invalid scanParams"):
        TS.save_new_tseries(v, np.zeros((4, 5, 3, 6)), _sp())
    assert _listing(v) == before
    monkeypatch.setattr(TS, "view_set", real)
    # the session file changed by another program: the save is declined (no GUI: Cancel)
    from test_session_guard import _matlab_saves
    _matlab_saves(mlr.home_dir, scan="theirs.nii")
    with pytest.raises(SessionChangedError):
        TS.save_new_tseries(v, np.zeros((4, 5, 3, 6)), _sp())
    assert int(view_get(v, "nScans")) == 2
    added = view_get(v, "tseriesFile", 2)
    assert added in _listing(v) and os.path.splitext(added)[0] + ".hdr" in _listing(v)


@pytest.mark.parametrize("ext", [".img", ".nii"])
@pytest.mark.parametrize("across", [False, True])
def test_save_new_tseries_moves_a_finished_file(sess, tmp_path, monkeypatch, headless_ui, ext,
                                                across):
    """``move=True``: the file -- a pair or a .nii -- is moved into TSeries under a new name
    (a rename, or across file systems a copy after which the source goes) and added as a scan,
    with the same result as saving the array."""
    v = sess
    data = np.arange(4 * 5 * 3 * 6, dtype=np.float32).reshape(4, 5, 3, 6)
    hdr = view_get(v, "niftiHdr", 1)
    src = tmp_path / "work" / f"scan1{ext}"
    src.parent.mkdir()
    nifti.write_nifti(src, data, hdr, "float32")
    renames = []
    if across:
        def exdev(a, b):
            renames.append(b)
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        monkeypatch.setattr(TS, "_rename", exdev)
    _, name = TS.save_new_tseries(v, str(src), _sp(), move=True)
    assert name.endswith(ext) and os.listdir(src.parent) == []
    assert len(renames) == (0 if not across else (1 if ext == ".nii" else 2))
    assert int(view_get(v, "nScans")) == 2 and view_get(v, "tseriesFile", 2) == name
    np.testing.assert_array_equal(TS.load_tseries(v, 2, None, None, None, None, "single"), data)
    assert view_get(v, "nFrames", 2) == 6
    assert any(m.startswith("(saveNewTSeries) Moving file") for m in headless_ui.messages)


def test_move_file_across_file_systems(tmp_path, monkeypatch):
    """move_file: a rename on one file system; else a copy -- removed again if it fails (a full
    disk), the source kept -- then the source removed. Other rename errors are raised."""
    src, dst = tmp_path / "a.bin", tmp_path / "b.bin"
    src.write_bytes(b"0123456789")
    TS.move_file(str(src), str(dst))
    assert not src.exists() and dst.read_bytes() == b"0123456789"

    def exdev(a, b):
        raise OSError(errno.EXDEV, "Invalid cross-device link")
    monkeypatch.setattr(TS, "_rename", exdev)
    TS.move_file(str(dst), str(src))
    assert not dst.exists() and src.read_bytes() == b"0123456789"
    import shutil

    def full(a, b, **k):
        open(b, "wb").write(b"01")                     # a part was copied
        raise OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr(shutil, "copy2", full)
    with pytest.raises(OSError, match="No space left"):
        TS.move_file(str(src), str(dst))
    assert not dst.exists() and src.read_bytes() == b"0123456789"

    def eio(a, b):
        raise OSError(errno.EIO, "Input/output error")
    monkeypatch.setattr(TS, "_rename", eio)
    with pytest.raises(OSError, match="Input/output"):
        TS.move_file(str(src), str(dst))
    assert src.exists() and not dst.exists()
