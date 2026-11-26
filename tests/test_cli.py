"""Tests for cli.py's check-session -- the report of groups with more auxParams than scans, which
MATLAB's Delete Scan leaves behind (viewSet deleteScan removes scanParams(n), not auxParams(n)),
and of flat bases made with an anatomy header storing pixdim(6:8) other than 1 (MATLAB's File >
Import flat) -- and of fix-base-origin / fix-surface-offset, which write corrected copies."""

import os

import numpy as np
import pytest

from _session_factory import make_session
from mrpytools import cli
from mrpytools.core.mlr import mlr
from mrpytools.core.view import view_get, view_set
from mrpytools.io import matfile


@pytest.fixture
def linked(tmp_path, monkeypatch):
    """Three scans linked to s1.mat, s2.mat and s3.mat."""
    rng = np.random.default_rng(0)
    v = make_session(str(tmp_path), [rng.normal(size=(3, 3, 2, 4)).astype(np.float32)
                                     for _ in range(3)], monkeypatch=monkeypatch)
    (tmp_path / "Etc").mkdir()
    for s in (1, 2, 3):
        view_set(v, "stimFilename", f"s{s}.mat", s)
    yield v, tmp_path
    mlr.reset()


def test_check_session_reports_matlabs_delete_scan(linked, capsys):
    v, root = linked
    assert cli.main(["check-session", str(root)]) == 0
    assert "no group has more auxParams than scans" in capsys.readouterr().out
    view_set(v, "deleteScan", 1)                          # mrPyTools' Delete Scan: still clean
    assert cli.check_session(str(root)) == []
    view_set(v, "deleteScan", 1, False)                   # MATLAB's
    stamp = os.stat(root / "mrSession.mat").st_mtime_ns
    (found,) = cli.check_session(str(root))
    name, n_scans, n_aux, rows = found
    assert (name, n_scans, n_aux) == ("Raw", 1, 2)
    assert rows == [(1, "run03.nii", "stimFileName: s2.mat"), (None, "", "stimFileName: s3.mat")]
    assert cli.main(["check-session", str(root)]) == 1
    out = capsys.readouterr().out
    assert "group 'Raw': 1 scan(s) but 2 auxParams entries" in out
    assert "run03.nii" in out and "stimFileName: s2.mat" in out and "Nothing was changed." in out
    assert os.stat(root / "mrSession.mat").st_mtime_ns == stamp          # a report only
    assert cli.main(["check-session", str(root / "Raw")]) == 2         # (no mrSession.mat)
    assert "no mrSession.mat" in capsys.readouterr().out


def test_aux_summary_names_what_identifies_a_run():
    from mrpytools.io.matfile import MatStruct
    fid = np.empty((1, 2), dtype=object)
    fid[0, 0], fid[0, 1] = "a.fid", np.zeros((0, 0))
    aux = MatStruct(stimFileName=None, fidFilename=fid,
                    dicomInfo=MatStruct(SeriesNumber=7.0, SeriesDescription="run01"),
                    spikeinfo=MatStruct(filename="run01.nii"))
    assert cli._aux_summary(aux) == ("fidFilename: a.fid; dicomInfo: series 7 run01; "
                                     "spikeinfo for run01.nii")
    assert cli._aux_summary(MatStruct(auxParams=1.0)).startswith("(no stimfile")
    assert cli._aux_summary(None) == "-"


@pytest.mark.session
def test_check_session_on_the_example_session(session_dir, capsys):
    """The example session (read only) has as many auxParams as scans in every group."""
    assert cli.check_session(session_dir) == []
    assert cli.main(["check-session", session_dir]) == 0


# ----------------------------------------------------------------------------------------------
# flat bases made with an anatomy header storing pixdim(6:8) other than 1 (MATLAB's File >
# Import flat): check-session reports them, fix-base-origin writes a corrected copy
# ----------------------------------------------------------------------------------------------
@pytest.fixture
def flats(tmp_path, monkeypatch):
    """A session whose Anatomy holds two saved flat bases of the synthetic layout (1 mm, its
    anatomy storing pixdim(6:8) = 0): 'menu', made as MATLAB's File > Import flat makes it, and
    'placed', made as makeFlat places it."""
    from mrpytools.edit.filesave import save_base
    from mrpytools.io import flat as F
    from test_flat_import import _flat_layout, _store_origin
    v = make_session(str(tmp_path / "sess"), [np.ones((4, 4, 3, 5), np.float32)], junk=0,
                     monkeypatch=monkeypatch)
    params, info = _flat_layout(tmp_path)
    _store_origin(info, 0.0)
    params.threshold, params.flatRes = 1.0, 2.0
    bases = {}
    for name, fix in (("menu", False), ("placed", True)):
        b = F.import_flat_off(params, fix_menu_import=fix, disp=lambda m: None)
        b.name = name
        view_set(v, "newBase", b)
        save_base(v, confirm=False)
        bases[name] = b
    yield v, tmp_path / "sess", bases
    mlr.reset()


def test_check_session_reports_flats_made_with_the_stored_origin(flats, capsys):
    from mrpytools.core.lastview import mr_save_view
    v, root, bases = flats
    stamp = {p: os.stat(p).st_mtime_ns for p in root.glob("Anatomy/*")}
    found = cli.check_base_origins(str(root))
    assert [(w, n, t) for w, n, t, _, _ in found] == [(os.path.join("Anatomy", "menu.hdr"), "menu", 1)]
    np.testing.assert_array_equal(found[0][3], [0, 0, 0])
    np.testing.assert_array_equal(found[0][4], [1, 1, 1])
    assert cli.main(["check-session", str(root)]) == 1
    out = capsys.readouterr().out
    assert "no group has more auxParams than scans" in out
    assert "Anatomy/menu.hdr: flat base 'menu' made with pixdim(6:8) = [0 0 0]" in out
    assert "[1 1 1] voxels below makeFlat's placement" in out
    assert "fix-base-origin" in out and "Nothing was changed." in out
    # the bases of mrLastView.mat too (both are loaded in the view)
    mr_save_view(v)
    where = [(w, n) for w, n, _, _, _ in cli.check_base_origins(str(root))]
    assert where == [(os.path.join("Anatomy", "menu.hdr"), "menu"), ("mrLastView.mat", "menu")]
    assert [w for w, *_ in cli.check_base_origins(str(root), last_view=False)] == \
        [os.path.join("Anatomy", "menu.hdr")]
    assert {p: os.stat(p).st_mtime_ns for p in root.glob("Anatomy/*")} == stamp   # a report only


def test_fix_base_origin_writes_a_corrected_copy(flats, capsys):
    from mrpytools.io import nifti
    from mrpytools.io.anat import load_anat
    v, root, bases = flats
    anat = root / "Anatomy"
    assert cli.main(["fix-base-origin", str(anat / "menu.img")]) == 0
    out = capsys.readouterr().out
    assert "menu_originFixed" in out
    # the header: pixdim(6:8) = 1, every other byte as it was; the image copied
    a, b = (anat / "menu.hdr").read_bytes(), (anat / "menu_originFixed.hdr").read_bytes()
    assert len(a) == len(b) == 348
    assert a[:96] == b[:96] and a[108:] == b[108:] and a[96:108] != b[96:108]
    np.testing.assert_array_equal(np.ravel(nifti.read_header(str(anat / "menu_originFixed.hdr"))
                                           .pixdim)[5:8], [1, 1, 1])
    assert (anat / "menu.img").read_bytes() == (anat / "menu_originFixed.img").read_bytes()
    # the coordinates: where makeFlat puts them
    fixed = matfile.loadmat(str(anat / "menu_originFixed.mat"))["base"]
    assert str(fixed.name) == "menu_originFixed"
    np.testing.assert_array_equal(np.ravel(fixed.coordMap.originCorrection), [1, 1, 1])
    for f in ("innerCoords", "outerCoords", "coords"):
        np.testing.assert_allclose(np.asarray(fixed.coordMap[f], dtype=float),
                                   np.asarray(bases["placed"].coordMap[f]), atol=1e-6)
    # loadable as a base, and clean for check-session
    load_anat(v, "menu_originFixed.img", str(anat))
    assert view_get(v, "baseName") == "menu_originFixed"
    assert [n for _, n, *_ in cli.check_base_origins(str(root), last_view=False)] == ["menu"]
    # refused: an already corrected base, a base made as makeFlat makes it, an existing output
    assert cli.main(["fix-base-origin", str(anat / "menu_originFixed.mat")]) == 1
    assert cli.main(["fix-base-origin", str(anat / "placed.hdr")]) == 1
    assert "already where makeFlat" in capsys.readouterr().out
    assert cli.main(["fix-base-origin", str(anat / "menu.img")]) == 1
    assert "exists" in capsys.readouterr().out
    assert cli.main(["fix-base-origin", str(anat / "menu.img"), "--out",
                     str(anat / "other.img")]) == 0
    assert (anat / "other.hdr").is_file() and (anat / "other.mat").is_file()
    assert cli.main(["fix-base-origin", str(root / "nothing.img")]) == 1


def test_fix_surface_offset_copies_the_image_beside_the_base(tmp_path, capsys):
    """The FreeSurfer offset fix writes <name>_offsetFixed.mat and, when the base's image is
    beside it, copies of the image under that name (File > Base anatomy > Load needs them)."""
    from mrpytools.io import nifti
    from mrpytools.io.surface import import_surface_off
    from test_surface_import import _fs_layout
    params, _ = _fs_layout(tmp_path)
    matlab = import_surface_off(None, params=params, fix_freesurfer_offset=False)
    matlab.name = "s_left_WM"
    an = tmp_path / "Anatomy"
    an.mkdir()
    nifti.write_nifti(str(an / "s_left_WM.img"), np.asarray(matlab.data, dtype=np.float32),
                      matlab.hdr, "float32")
    matfile.savemat(str(an / "s_left_WM.mat"), {"base": matlab})
    assert cli.main(["fix-surface-offset", str(an / "s_left_WM.mat")]) == 0
    assert "image copied" in capsys.readouterr().out
    for ext in (".hdr", ".img"):
        assert (an / ("s_left_WM_offsetFixed" + ext)).read_bytes() == \
            (an / ("s_left_WM" + ext)).read_bytes()
    assert cli.main(["fix-surface-offset", str(an / "s_left_WM.mat")]) == 1     # exists
