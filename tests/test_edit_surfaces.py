"""File > Base anatomy > Import surface and Import FreeSurfer subject (edit/surfaces.py), run
headless: the HeadlessUI answers each dialog with its defaults, and tests replace an answer by
patching ``mlr.ui``."""

import os
import shutil

import numpy as np
import pytest

from _session_factory import make_session
from mrpytools.core.mlr import mlr
from mrpytools.core.view import view_get
from mrpytools.edit import surfaces as SURF
from mrpytools.io.surface import import_surface_off, surf_viewer_params

from test_freesurfer_import import _fs_subject, _make_subject
from test_surface_import import _fs_layout, _write_off


@pytest.fixture
def view(tmp_path, monkeypatch):
    v = make_session(str(tmp_path / "sess"), [np.ones((4, 4, 3, 5), np.float32)], junk=0,
                     monkeypatch=monkeypatch)
    yield v
    mlr.reset()


def _coords(base):
    return np.asarray(base.coordMap.innerCoords, dtype=float).reshape(-1, 3)


def _nbases(v):
    return int(view_get(v, "numBase") or 0)


def test_import_surface_installs_the_base_as_current(view, tmp_path):
    params, vtx = _fs_layout(tmp_path)                 # a FreeSurfer subject's surfRelax, 0.5 mm
    wm = os.path.join(params.path, "s_left_WM.off")
    n0 = _nbases(view)
    base = SURF.import_surface(view, wm)
    assert base is not None and _nbases(view) == n0 + 1
    assert int(view_get(view, "curBase")) == n0 + 1 and int(view_get(view, "baseType")) == 2
    np.testing.assert_allclose(_coords(base), _coords(import_surface_off(
        None, params=surf_viewer_params(wm))))
    np.testing.assert_allclose(_coords(base), vtx / 0.5 + 5, atol=1e-5)   # offset removed
    assert len(mlr.ui.calls_to("ask_params")) == 1


def test_import_surface_choices_follow_mrsurfviewer(tmp_path):
    params, _ = _fs_layout(tmp_path)
    c = SURF.surface_import_choices(params.path, surf_viewer_params(
        os.path.join(params.path, "s_left_WM.off")))
    assert c["outerSurface"] == ["s_left_GM.off", "s_left_WM.off", "Find file"]
    assert c["innerSurface"] == ["s_left_WM.off", "s_left_GM.off", "Find file"]
    assert c["outerCoords"][0] == c["innerCoords"][0] == "Same as surface"
    assert c["curv"] == ["s_left_Curv.vff", "Find file"]
    assert c["anatomy"] == ["s_mprage_pp.nii", "Find file"]


def test_import_surface_cancelled(view, tmp_path):
    n0 = _nbases(view)
    assert SURF.import_surface(view) is None                 # headless file dialog: cancelled
    params, _ = _fs_layout(tmp_path)
    mlr.ui.ask_params = lambda title, info, default=None: None
    assert SURF.import_surface(view, os.path.join(params.path, "s_left_WM.off")) is None
    assert _nbases(view) == n0


def test_unticking_the_offset_fix_reproduces_matlab(view, tmp_path):
    params, vtx = _fs_layout(tmp_path)
    mlr.ui.ask_params = lambda title, info, default=None: {**default, "fixFreeSurferOffset": 0.0}
    base = SURF.import_surface(view, os.path.join(params.path, "s_left_WM.off"))
    np.testing.assert_allclose(_coords(base), vtx / 0.5 + 6, atol=1e-5)  # MATLAB: 1 voxel off
    assert "offsetCorrection" not in base.coordMap


def test_find_file_asks_for_the_file(view, tmp_path):
    params, _ = _fs_layout(tmp_path)
    other = tmp_path / "elsewhere"
    other.mkdir()
    shutil.copy(os.path.join(params.path, "s_left_Curv.vff"), str(other / "mycurv.vff"))
    mlr.ui.ask_params = lambda title, info, default=None: {**default, "curv": "Find file"}
    mlr.ui.get_file = lambda title, start=None, spec=None, **k: str(other / "mycurv.vff")
    base = SURF.import_surface(view, os.path.join(params.path, "s_left_WM.off"))
    assert base is not None
    assert str(base.coordMap.curvFileName) == os.path.relpath(str(other / "mycurv.vff"),
                                                                params.path)


def test_mismatched_vertex_counts_are_refused(view, tmp_path, monkeypatch):
    warned = []
    monkeypatch.setattr(mlr, "warn", warned.append)          # the session factory mutes it
    params, _ = _fs_layout(tmp_path)
    _write_off(os.path.join(params.path, "small.off"), np.zeros((3, 3), np.float32),
               np.array([[0, 1, 2]]))
    mlr.ui.ask_params = lambda title, info, default=None: {**default, "outerSurface": "small.off"}
    n0 = _nbases(view)
    assert SURF.import_surface(view, os.path.join(params.path, "s_left_WM.off")) is None
    assert _nbases(view) == n0
    assert any("same number of vertices" in w for w in warned)


def test_import_freesurfer_converts_then_imports(view, tmp_path):
    subj, _, _, _ = _make_subject(tmp_path, n=16, delta=0.7)
    base = SURF.import_freesurfer(view, str(subj))
    assert base is not None and str(base.name).startswith("ab12_left_")
    assert os.path.isfile(str(subj / "surfRelax" / "ab12_left_WM.off"))
    np.testing.assert_allclose(np.ravel(base.coordMap.offsetCorrection),
                               [1 / np.float32(0.7) - 1] * 3, rtol=1e-6)
    assert int(view_get(view, "baseType")) == 2


def test_import_freesurfer_reuses_or_cancels(view, tmp_path):
    subj, _, _, _ = _make_subject(tmp_path, n=16, delta=0.7)
    SURF.import_freesurfer(view, str(subj))                       # writes surfRelax
    stamp = os.path.getmtime(str(subj / "surfRelax" / "ab12_left_WM.off"))
    n1 = _nbases(view)
    assert SURF.import_freesurfer(view, str(subj)) is not None    # default: import existing
    assert os.path.getmtime(str(subj / "surfRelax" / "ab12_left_WM.off")) == stamp
    assert any("already has surfaces" in c.args[0] for c in mlr.ui.calls_to("ask_question"))
    assert _nbases(view) == n1               # same name: viewSet newBase replaces it, as MATLAB
    mlr.ui.ask_question = lambda q, choices, default=None: "Cancel"
    assert SURF.import_freesurfer(view, str(subj)) is None and _nbases(view) == n1


def test_import_freesurfer_needs_a_subject(view, tmp_path, monkeypatch):
    warned = []
    monkeypatch.setattr(mlr, "warn", warned.append)
    assert SURF.import_freesurfer(view) is None                   # headless: no directory chosen
    assert SURF.import_freesurfer(view, str(tmp_path)) is None    # no surf/
    assert any("not a FreeSurfer subject" in w for w in warned)


@pytest.mark.session
def test_import_freesurfer_real_subject(view):
    """CBPatient4_7T's surfRelax (written by MATLAB) is imported as is, with the offset fixed."""
    subj = _fs_subject()
    if subj is None or not os.path.isdir(os.path.join(subj, "surfRelax")):
        pytest.skip("FreeSurfer subject not available (MRPY_TEST_FREESURFER)")
    base = SURF.import_freesurfer(view, subj)
    assert base is not None and "_left_" in str(base.name)
    np.testing.assert_allclose(np.ravel(base.coordMap.offsetCorrection), [1 / 0.7 - 1] * 3,
                               atol=1e-4)
