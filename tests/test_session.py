"""Tests on the example session (skipped when it is not available).

Set MRPY_TEST_SESSION to the example session's folder (or give it in tests/local_data_paths.json:
tests/_example_data.py).
"""

import glob
import os

import numpy as np
import pytest

from mrpytools.core import validate, xforms
from mrpytools.io import matfile, nifti, session as ses
from mrpytools.io.matfile import as_list

pytestmark = pytest.mark.session


def all_mat_files(session_dir):
    return sorted(glob.glob(os.path.join(session_dir, "**", "*.mat"), recursive=True))


def test_every_mat_file_roundtrips(session_dir, tmp_path):
    for path in all_mat_files(session_dir):
        d = matfile.loadmat(path)
        out = tmp_path / "rt.mat"
        matfile.savemat(out, d, compress=True)
        d2 = matfile.loadmat(out)
        for k, v in d.items():
            expected = None if isinstance(v, matfile.MatOpaque) else v
            diffs = matfile.mat_diff(expected, d2[k], k)
            assert diffs == [], (os.path.relpath(path, session_dir), diffs[:5])


def test_agrees_with_scipy(session_dir):
    """Our reader returns the same classes/values as scipy.io.loadmat(mat_dtype=True)."""
    sio = pytest.importorskip("scipy.io")
    path = os.path.join(session_dir, "mrSession.mat")
    ours = matfile.loadmat(path)
    theirs = sio.loadmat(path, struct_as_record=True, squeeze_me=False, mat_dtype=True)
    g = as_list(ours["groups"])
    tg = theirs["groups"].ravel(order="F")
    assert len(g) == len(tg)
    for a, b in zip(g, tg):
        assert a.name == b["name"][0]
        for sa, sb in zip(as_list(a.scanParams), b["scanParams"].ravel(order="F")):
            assert np.array_equal(sa.niftiHdr.sform44, sb["niftiHdr"][0, 0]["sform44"])
            assert sa.nFrames == float(sb["nFrames"][0, 0])
            assert np.array_equal(sa.dataSize, sb["dataSize"])


def test_validators_are_noops_on_matlab_files(session_dir):
    raw = matfile.loadmat(os.path.join(session_dir, "mrSession.mat"))
    s, g, problems = ses.load_session(session_dir)
    assert problems == []
    assert matfile.mat_diff(raw["groups"], g) == []
    for p in glob.glob(os.path.join(session_dir, "*", "*", "*.mat")):
        if os.path.basename(os.path.dirname(p)) == "TSeries":
            continue
        a = ses.load_analysis_file(p)
        tf, a2 = validate.isanalysis(a)
        assert tf and matfile.mat_diff(a, a2) == []
        for o in as_list(a.overlays):
            tf, o2 = validate.isoverlay(o)
            assert tf and matfile.mat_diff(o, o2) == []
    v, vs = ses.load_last_view(session_dir)
    if v is not None:
        tf, v2, unknown = validate.isview(v)
        assert tf and unknown == [] and matfile.mat_diff(v, v2) == []
        for r in as_list(v.ROIs):
            tf, r2 = validate.isroi(r)
            assert tf and matfile.mat_diff(r, r2) == []
        for b in as_list(v.baseVolumes):
            tf, b2 = validate.isbase(b)
            assert tf and matfile.mat_diff(b, b2) == []


def test_session_save_load(session_dir, tmp_path):
    s, g, _ = ses.load_session(session_dir)
    ses.save_session(tmp_path, s, g)
    s2, g2, _ = ses.load_session(tmp_path)
    assert matfile.matequal(s, s2) and matfile.matequal(g, g2)


def test_second_writer_guard_on_a_copy(session_dir, tmp_path, monkeypatch):
    """core/mlr.py save_session's guard (not in MATLAB) on a copy of the example mrSession.mat:
    after mrPyTools read it, 'MATLAB' saved it with a group added (simulated: rewritten with a
    MATLAB header). Without a GUI mrPyTools' save is refused and the file left as it is; with
    Overwrite chosen it is written and the other version kept as mrSession.overwritten-*.mat."""
    import shutil
    from mrpytools.core.mlr import (OVERWRITE, SessionChangedError, as_struct_array, mlr,
                                    open_session, save_session)
    from mrpytools.io.matfile import MatStructArray
    path = tmp_path / "mrSession.mat"
    shutil.copy(os.path.join(session_dir, "mrSession.mat"), path)
    open_session(tmp_path)
    try:
        d = matfile.loadmat(str(path))
        groups = as_struct_array(d["groups"])
        extra = groups[0].copy(deep=False)
        extra.name = "MadeInMATLAB"
        matfile.savemat(str(path), {"session": d["session"], "groups": MatStructArray(
            list(groups) + [extra], groups.fieldnames, (1, len(groups) + 1))},
            header_text="MATLAB 5.0 MAT-file, Platform: MACA64, Created on: Wed Nov 25 10:41:17 2026")
        theirs = path.read_bytes()
        mlr.session.description = "edited in mrPyTools"
        with pytest.raises(SessionChangedError, match="group MadeInMATLAB"):
            save_session()
        assert path.read_bytes() == theirs
        monkeypatch.setattr(mlr.ui, "ask_question", lambda q, choices, default=None: OVERWRITE)
        save_session()
        kept = list(tmp_path.glob("mrSession.overwritten-*.mat"))
        assert len(kept) == 1 and kept[0].read_bytes() == theirs
        s2, g2, _ = ses.load_session(tmp_path)
        assert s2.description == "edited in mrPyTools"
        assert [g.name for g in as_list(g2)] == [g.name for g in as_list(groups)]
    finally:
        mlr.reset()


def test_analysis_and_roi_files(session_dir, tmp_path):
    for p in glob.glob(os.path.join(session_dir, "*", "corAnal", "corAnal.mat")):
        a = ses.load_analysis_file(p)
        out = ses.save_analysis_file(a, home_dir=tmp_path)
        assert out.endswith(os.path.join(a.groupName, "corAnal", "corAnal.mat"))
        assert matfile.matequal(a, ses.load_analysis_file(out))
    v, _ = ses.load_last_view(session_dir)
    for r in as_list(v.ROIs):
        p = ses.save_roi_file(r, tmp_path / "ROIs")
        assert matfile.matequal(r, ses.load_roi_file(p))


def test_tseries_header_matches_stored(session_dir):
    s, g, _ = ses.load_session(session_dir)
    for grp in as_list(g):
        for sp in as_list(grp.scanParams):
            f = os.path.join(session_dir, grp.name, "TSeries", sp.fileName)
            if not os.path.exists(f):
                continue
            h = nifti.read_header(f)
            st = sp.niftiHdr
            for k in ("dim", "pixdim", "qform44", "sform44", "sform_code", "qform_code", "datatype"):
                assert np.allclose(np.asarray(h[k], float), np.asarray(st[k], float)), k


def test_anatomy_images_rewrite_byte_identical(session_dir, tmp_path):
    for img in glob.glob(os.path.join(session_dir, "Anatomy", "*.img")):
        data, hdr = nifti.read_nifti(img)
        if hdr.matlab_datatype != "float32":
            continue
        out = tmp_path / os.path.basename(img)
        nifti.write_nifti(out, data, hdr, prec="float32")
        assert open(img, "rb").read() == out.read_bytes()
        assert open(img[:-4] + ".hdr", "rb").read() == (tmp_path / (os.path.basename(img)[:-4] + ".hdr")).read_bytes()


def test_surface_curvature_unreshaped(session_dir):
    for img in glob.glob(os.path.join(session_dir, "Anatomy", "*_WM.img")):
        b = ses.load_base_sidecar(img)
        if b is None or b.type != 2:
            continue
        data, hdr = nifti.read_nifti(img)
        assert data.shape == (1, b.coordMap.innerCoords.shape[1])


def test_lastview_roundtrip(session_dir, tmp_path):
    v, vs = ses.load_last_view(session_dir)
    if v is None:
        pytest.skip("no mrLastView.mat")
    ses.save_last_view(tmp_path, v, vs, compress=True)
    v2, vs2 = ses.load_last_view(tmp_path)
    assert matfile.mat_diff(v, v2) == []
    assert vs2.version == 2.0
