"""File > Import (edit/imports.py): Time Series, Overlay and Group, on small synthetic sessions in
tmp_path, each result compared with what MATLAB's importTSeries, importOverlay and
importGroupScans write (scan params, files, links, stimfiles, auxParams, overlay structs) -- and
the session-file guard before anything is copied."""

import os

import numpy as np
import pytest

from _session_factory import make_session
from mrpytools.core.mlr import SessionChangedError, close_session, mlr
from mrpytools.core.validate import isanalysis, isoverlay
from mrpytools.core.view import new_view, to_cell, view_get, view_set
from mrpytools.edit import imports as I
from mrpytools.io import matfile, nifti
from mrpytools.io import session as session_io
from mrpytools.io.matfile import MatStruct, MatStructArray, as_list
from mrpytools.mlab import hot, mround

DIMS = (4, 5, 3)
SCAN_XFORM = np.diag([2.0, 2.0, 3.0, 1.0])          # make_session's qform = sform


def _nifti(path, data, xform=SCAN_XFORM, tr=1.5, sform_code=1.0, pix=None):
    pd = np.ones((8, 1))
    pd[1:4, 0] = pix if pix is not None else np.sqrt((np.asarray(xform)[:3, :3] ** 2).sum(0))
    pd[4, 0] = tr
    h = MatStruct(pixdim=pd, xyzt_units=10.0, qform44=np.asarray(xform, float), qform_code=1.0,
                  sform44=np.asarray(xform, float), sform_code=sform_code)
    nifti.write_nifti(str(path), np.asarray(data, np.float32), h, "float32")
    return str(path)


@pytest.fixture
def ses(tmp_path, monkeypatch):
    rng = np.random.default_rng(5)
    root = tmp_path / "s"
    v = make_session(str(root), [rng.normal(100, 5, DIMS + (6,)).astype(np.float32)
                                 for _ in range(2)], monkeypatch=monkeypatch)
    del mlr.warn                        # (make_session silenced mr_init's warnings)
    ext = tmp_path / "ext"
    ext.mkdir()
    yield v, root, ext
    mlr.reset()


def _with_analysis(v):
    co = [np.full(DIMS, 0.5), np.full(DIMS, 0.25)]
    ovs = MatStructArray([isoverlay(MatStruct(groupName="Raw", name="co", params=MatStruct(),
                                              range=np.array([[0.0, 1.0]]),
                                              clip=np.array([[0.0, 1.0]]), data=to_cell(co)))[1]])
    view_set(v, "newAnalysis", isanalysis(MatStruct(name="test", groupName="Raw", type="dummy",
                                                    overlays=ovs, curOverlay=1.0,
                                                    params=MatStruct()))[1])


def _disk_groups(root):
    _, groups, _ = session_io.load_session(str(root))
    return as_list(groups)


def _touch_session_file(root):
    """Another program (MATLAB's mrLoadRet) saves the session meanwhile."""
    d = matfile.loadmat(str(root / "mrSession.mat"))
    d["session"].description = "changed in MATLAB"
    matfile.savemat(str(root / "mrSession.mat"), {"session": d["session"], "groups": d["groups"]})


# ==============================================================================================
# Import > Time Series
# ==============================================================================================
def test_import_tseries_copies_the_file_and_adds_a_scan(ses):
    v, root, ext = ses
    data = np.arange(np.prod(DIMS) * 5, dtype=np.float32).reshape(DIMS + (5,))
    src = _nifti(ext / "new.nii", data)
    assert I.import_tseries(v, pathname=src, default_params=True) == ["new.nii"]
    dst = root / "Raw" / "TSeries" / "new.nii"
    assert dst.is_file() and dst.read_bytes() == open(src, "rb").read()      # its own name
    sp = view_get(v, "scanParams", 3)
    assert sp.fileName == "new.nii" and sp.description == "" and sp.nFrames == 5
    assert sp.junkFrames == 0 and sp.totalFrames == 5 and sp.framePeriod == 1.5
    disk = _disk_groups(root)[0]
    assert len(as_list(disk.scanParams)) == 3                   # mrSession.mat saved


def test_import_tseries_dialog_per_file_and_refusals(ses, headless_ui, monkeypatch):
    v, root, ext = ses
    a = _nifti(ext / "a.nii", np.ones(DIMS + (4,)))
    dotted = _nifti(ext / "bad.name.nii", np.ones(DIMS + (4,)))
    b = _nifti(ext / "b.nii", np.ones(DIMS + (3,)))
    monkeypatch.setattr(headless_ui, "get_file", lambda *a_, **k: [a, dotted, b])
    answers = iter([{"description": "first", "nFrames": 3.0, "junkFrames": 1.0}, {}])

    def dialog(title, info, defaults=None, **k):
        out = dict(defaults)
        out.update(next(answers))
        return out
    monkeypatch.setattr(headless_ui, "params_dialog", dialog)
    assert I.import_tseries(v) == ["a.nii", "b.nii"]
    assert headless_ui.warnings[-1].startswith("(importTSeries) Ignoring file bad.name.nii because")
    assert headless_ui.warnings[-1].endswith("consider renaming to bad_name.nii")
    sp3, sp4 = view_get(v, "scanParams", 3), view_get(v, "scanParams", 4)
    assert (sp3.description, sp3.nFrames, sp3.junkFrames) == ("first", 3.0, 1.0)
    assert (sp4.description, sp4.nFrames, sp4.junkFrames) == ("", 3.0, 0.0)


def test_import_tseries_dialog_fields_and_just_get_params(ses, headless_ui):
    v, root, ext = ses
    src = _nifti(ext / "n.nii", np.ones(DIMS + (7,)))
    p = I.import_tseries(v, pathname=src, just_get_params=True)
    assert p == {"pathname": str(ext), "filename": "n.nii", "description": "", "nFrames": 7.0,
                 "junkFrames": 0.0}
    c = headless_ui.calls_to("params_dialog")[-1]
    assert c.args[0] == "Set parameters" and view_get(v, "nScans") == 2
    # a 2-D image is made 3-D by mlrImageReadNiftiHeader (one frame); a 5-D one is refused
    five = _nifti(ext / "five.nii", np.ones(DIMS + (2, 2)))
    assert I.import_tseries(v, pathname=five, default_params=True) is None
    assert headless_ui.warnings[-1] == ("(importTSeries) Could not import tSeries because it is "
                                        "a 5 dimensional file")
    two_d = _nifti(ext / "flat.nii", np.ones((4, 5)))
    assert I.import_tseries(v, pathname=two_d, default_params=True) == ["flat.nii"]
    assert view_get(v, "nFrames", 3) == 1
    assert I.import_tseries(v, default_params=True) is None
    assert headless_ui.warnings[-1] == ("(importTSeries) Specify a filename when using option "
                                        "defaultParams")


def test_import_tseries_offers_to_fix_frame_periods(ses, headless_ui, monkeypatch):
    v, root, ext = ses
    src = _nifti(ext / "ms.nii", np.ones(DIMS + (4,)), tr=1500.0)    # 1500 "s": in ms
    I.import_tseries(v, pathname=src, default_params=True)
    q = headless_ui.calls_to("ask_question")[-1]
    assert "Change 1500.000000 s into 1.500000 s in file ms.nii" in q.args[0]
    assert view_get(v, "framePeriod", 3) == 1500.0               # headless: No
    assert as_list(_disk_groups(root)[0].scanParams)[2].framePeriod == 1500.0
    monkeypatch.setattr(headless_ui, "ask_question", lambda q, c, d=None: "Yes")
    src2 = _nifti(ext / "ms2.nii", np.ones(DIMS + (4,)), tr=1500.0)
    I.import_tseries(v, pathname=src2, default_params=True)
    assert view_get(v, "framePeriod", 4) == 1.5
    h = nifti.read_header(str(root / "Raw" / "TSeries" / "ms2.nii"))
    assert float(np.ravel(h.pixdim)[4]) == pytest.approx(1.5)
    # fixed on purpose: the corrected frame period is in mrSession.mat too (MATLAB's viewSet
    # scanParams does not save: the file kept 1500 s, which analyses use after reopening)
    disk = as_list(_disk_groups(root)[0].scanParams)[3]
    assert disk.framePeriod == 1.5 and float(np.ravel(disk.niftiHdr.pixdim)[4]) == 1.5
    assert mlr.unsaved_change is None


def test_import_tseries_frame_period_fix_unsaved_as_matlab(ses, headless_ui, monkeypatch):
    v, root, ext = ses
    monkeypatch.setattr(headless_ui, "ask_question", lambda q, c, d=None: "Yes")
    src = _nifti(ext / "ms.nii", np.ones(DIMS + (4,)), tr=1500.0)
    I.import_tseries(v, pathname=src, default_params=True, save_fixed_frame_periods=False)
    assert view_get(v, "framePeriod", 3) == 1.5                  # memory and the file's header
    assert as_list(_disk_groups(root)[0].scanParams)[2].framePeriod == 1500.0   # MATLAB's


def test_import_tseries_frame_period_fix_declined_save(ses, headless_ui, monkeypatch):
    """Another program saved the session between the import's own save and the frame-period
    save: Cancel (headless) raises, and the quit question will know (mlr.unsaved_change)."""
    v, root, ext = ses
    from mrpytools.core import mrinit
    fix = mrinit.fix_frame_periods

    def fix_then_matlab_saves(*a, **k):
        out = fix(*a, **k)
        _touch_session_file(root)
        return out
    monkeypatch.setattr(mrinit, "fix_frame_periods", fix_then_matlab_saves)
    answers = {"Abnormal": "Yes"}
    monkeypatch.setattr(headless_ui, "ask_question",
                        lambda q, c, d=None: answers.get(q.split(" ")[0], d))
    src = _nifti(ext / "ms.nii", np.ones(DIMS + (4,)), tr=1500.0)
    with pytest.raises(SessionChangedError):
        I.import_tseries(v, pathname=src, default_params=True)
    assert view_get(v, "framePeriod", 3) == 1.5 and mlr.unsaved_change is not None


def test_import_tseries_does_not_copy_over_a_scans_file(ses, headless_ui):
    """A file named like a scan's file of the group: copyNiftiFile's 'already exists, overwrite'
    -- Yes would replace that scan's data and leave two scans on one file. Refused, naming the
    scan (protect_scan_files=False: MATLAB's question)."""
    v, root, ext = ses
    scan1 = root / "Raw" / "TSeries" / "run01.nii"
    before = scan1.read_bytes()
    src = _nifti(ext / "run01.nii", np.zeros(DIMS + (6,)))
    n_questions = len(headless_ui.calls_to("ask_question"))          # (mrInit's)
    assert I.import_tseries(v, pathname=src, default_params=True) is None
    w = headless_ui.warnings[-1]
    assert w.startswith("(saveNewTSeries) run01.nii is the time series file of scan 1 (scan1)")
    assert "not overwritten" in w and len(headless_ui.calls_to("ask_question")) == n_questions
    assert scan1.read_bytes() == before and view_get(v, "nScans") == 2
    assert I.import_tseries(v, pathname=src, default_params=True, protect_scan_files=False) is None
    q = headless_ui.calls_to("ask_question")[-1]
    assert q.args[0] == "(saveNewTSeries) File run01.nii already exists, overwrite"   # headless: No
    assert scan1.read_bytes() == before and view_get(v, "nScans") == 2
    # a file of that name no scan uses: MATLAB's question
    other = _nifti(root / "Raw" / "TSeries" / "spare.nii", np.ones(DIMS + (6,)))
    assert I.import_tseries(v, pathname=_nifti(ext / "spare.nii", np.ones(DIMS + (6,))),
                            default_params=True) is None
    assert headless_ui.calls_to("ask_question")[-1].args[0].endswith("spare.nii already exists, "
                                                                     "overwrite")
    assert os.path.isfile(other)
    # a scan whose file is missing (a pruned TSeries folder): copying one of that name there
    # would make it that scan's data
    os.remove(root / "Raw" / "TSeries" / "run02.nii")
    src2 = _nifti(ext / "run02.nii", np.zeros(DIMS + (6,)))
    assert I.import_tseries(v, pathname=src2, default_params=True) is None
    assert headless_ui.warnings[-1].startswith("(saveNewTSeries) run02.nii is the time series "
                                               "file of scan 2 (scan2)")
    assert not (root / "Raw" / "TSeries" / "run02.nii").exists()


def test_import_tseries_checks_the_session_file_first(ses):
    v, root, ext = ses
    src = _nifti(ext / "new.nii", np.ones(DIMS + (4,)))
    _touch_session_file(root)
    with pytest.raises(SessionChangedError, match="Import time series"):
        I.import_tseries(v, pathname=src, default_params=True)
    assert not (root / "Raw" / "TSeries" / "new.nii").exists()
    assert view_get(v, "nScans") == 2


# ==============================================================================================
# Import > Overlay
# ==============================================================================================
def test_import_overlay_in_scan_space(ses):
    v, root, ext = ses
    _with_analysis(v)
    rng = np.random.default_rng(0)
    data = rng.uniform(-2, 3, DIMS + (2,))
    data[0, 0, 0, 1] = np.nan
    src = _nifti(ext / "ov.nii", data)
    names = I.import_overlay(v, pathname=src, default_params=True)
    assert names == ["Frame 1 (ov.nii)", "Frame 2 (ov.nii)"]
    ov = view_get(v, "overlay", view_get(v, "overlayNum", "Frame 2 (ov.nii)"))
    f32 = data.astype(np.float32).astype(float)
    for s in (1, 2):
        np.testing.assert_array_equal(as_list(ov.data)[s - 1], f32[:, :, :, 1])
    lo, hi = np.nanmin(f32), np.nanmax(f32)                       # over the whole image
    assert np.ravel(ov.range).tolist() == [lo, hi] and np.ravel(ov.clip).tolist() == [lo, hi]
    np.testing.assert_array_equal(ov.colormap, hot(312)[-256:])
    assert ov["function"] == "importOverlay" and ov.interrogator == ""
    assert ov.reconcileFunction == "defaultReconcileParams" and ov.colormapType == "normal"
    p = ov.params
    assert list(p.keys())[:8] == ["scanlist", "pathname", "frameList", "useSform", "filename",
                                  "interpMethod", "nameFrame1", "nameFrame2"]
    assert np.ravel(p.scanlist).tolist() == [1.0, 2.0] and p.useSform in (0, False)
    assert p.filename == "ov.nii" and p.interpMethod == "nearest"


def test_import_overlay_chosen_scans_and_frames(ses, headless_ui, monkeypatch):
    v, root, ext = ses
    _with_analysis(v)
    data = np.stack([np.full(DIMS, k, float) for k in (1, 2, 3)], axis=3)
    src = _nifti(ext / "three.nii", data)
    answers = {"Choose Scans": [2], "Choose the frames to import": [3]}
    monkeypatch.setattr(headless_ui, "select_from_list",
                        lambda title, items, pre=None, **k: answers[title])
    monkeypatch.setattr(headless_ui, "get_file", lambda *a, **k: src)
    assert I.import_overlay(v) == ["Frame 3 (three.nii)"]
    ov = view_get(v, "overlay", view_get(v, "overlayNum", "Frame 3 (three.nii)"))
    cells = as_list(ov.data)
    assert cells[0] is None or np.size(cells[0]) == 0
    np.testing.assert_array_equal(cells[1], np.full(DIMS, 3.0))
    answers["Choose the frames to import"] = [4]                  # 'All'
    assert I.import_overlay(v) == [f"Frame {k} (three.nii)" for k in (1, 2, 3)]
    answers["Choose the frames to import"] = None                 # cancelled
    assert I.import_overlay(v) is None


def test_import_overlay_resampled_through_the_sform(ses):
    """An image of other dimensions: useSform is forced on and each scan gets the image
    resampled at its voxels through (sform * shift) \\ (scanSform * shift)."""
    v, root, ext = ses
    _with_analysis(v)
    xform = np.array([[1.0, 0, 0, -1.0], [0, 1.0, 0, 0.5], [0, 0, 1.5, 0.0], [0, 0, 0, 1]])
    rng = np.random.default_rng(2)
    data = rng.uniform(0, 1, (9, 11, 6))
    src = _nifti(ext / "big.nii", data, xform=xform)
    I.import_overlay(v, pathname=src, default_params=True)
    ov = view_get(v, "overlay", view_get(v, "overlayNum", "Frame 1 (big.nii)"))
    assert ov.params.useSform is True or ov.params.useSform == 1
    from mrpytools.core.xforms import S
    s2o = np.linalg.solve(xform @ S, SCAN_XFORM @ S)
    s2o = mround(s2o / 1e-7) * 1e-7
    f32 = data.astype(np.float32).astype(float)
    want = np.full(DIMS, np.nan)
    for i in range(DIMS[0]):
        for j in range(DIMS[1]):
            for k in range(DIMS[2]):
                c = s2o @ [i + 1, j + 1, k + 1, 1.0]
                if np.all(c[:3] >= 1) and np.all(c[:3] <= np.array(data.shape)):
                    r = np.floor(c[:3] + 0.5).astype(int) - 1
                    want[i, j, k] = f32[r[0], r[1], r[2]]
    for s in (1, 2):
        np.testing.assert_array_equal(as_list(ov.data)[s - 1], want)


def test_import_overlay_refusals(ses, headless_ui):
    v, root, ext = ses
    src = _nifti(ext / "ov.nii", np.ones(DIMS))
    assert I.import_overlay(v, pathname=src, default_params=True) is None
    assert headless_ui.warnings[-1] == ("(importOverlay) Overlays must be imported into an "
                                        "analysis. Use Edit -> Analysis -> New Analysis.")
    _with_analysis(v)
    # other dimensions and no sform: MATLAB tests the sform only for scans of the same size and
    # goes on to resample with [] (an error); refused here with its message
    nosform = _nifti(ext / "nosform.nii", np.ones((6, 6, 6)), sform_code=0.0)
    from mrpytools.io.mlrimage import header_load
    assert header_load(nosform).sform is None
    assert I.import_overlay(v, pathname=nosform, default_params=True) is None
    assert headless_ui.warnings[-1] == ("(importOverlay) Could not import overlay because "
                                        "dimensions differ (6  6  6 vs 4  5  3) and overlay sform "
                                        "is empty")


def test_import_overlay_many_frames_and_mat_file(ses):
    v, root, ext = ses
    _with_analysis(v)
    many = _nifti(ext / "many.nii", np.ones(DIMS + (21,)))
    p = I.import_overlay(v, pathname=many, default_params=True, just_get_params=True)
    assert "nameFrame" in p and "nameFrame1" not in p and p.nameFrame == ""
    names = I.import_overlay(v, params=p)
    assert names[0] == "(Frame 1) (many.nii)" and len(names) == 21
    mat = ext / "arr.mat"
    matfile.savemat(str(mat), {"x": np.full(DIMS, 7.0)})
    assert I.import_overlay(v, pathname=str(mat), default_params=True) == ["Frame 1 (arr.mat)"]
    ov = view_get(v, "overlay", view_get(v, "overlayNum", "Frame 1 (arr.mat)"))
    np.testing.assert_array_equal(as_list(ov.data)[0], np.full(DIMS, 7.0))
    assert not ov.params.useSform                                  # no sform: forced off


# ==============================================================================================
# Import > Group
# ==============================================================================================
@pytest.fixture
def two_sessions(tmp_path, monkeypatch):
    """Session A (3 scans, a stimfile linked to scan 2, an auxParam on scans 1 and 2) and the
    open session B (1 scan), both synthetic."""
    rng = np.random.default_rng(7)
    a = tmp_path / "A"
    va = make_session(str(a), [rng.normal(100, 5, DIMS + (6,)).astype(np.float32)
                               for _ in range(3)], monkeypatch=monkeypatch)
    (a / "Etc").mkdir()
    matfile.savemat(str(a / "Etc" / "stim1.mat"), {"stimulus": 1.0})
    view_set(va, "stimfilename", "stim1.mat", 2)
    view_set(va, "auxParam", "myParam", "from scan 1", 1)
    view_set(va, "auxParam", "myParam", "from scan 2", 2)
    from mrpytools.core.mlr import save_session
    save_session()
    close_session()
    b = tmp_path / "B"
    vb = make_session(str(b), [rng.normal(50, 5, DIMS + (6,)).astype(np.float32)],
                      monkeypatch=monkeypatch)
    del mlr.warn
    yield vb, a, b
    mlr.reset()


def _params(**kw):
    p = {"fromGroup": "A:Raw (3 scans)", "toGroup": "Raw", "linkFiles": 0, "hardLink": 0}
    p.update(kw)
    return p


def test_import_group_copies_scans_stimfiles_and_aux_params(two_sessions):
    vb, a, b = two_sessions
    views, stamp = mlr.views, mlr.session_stamp
    added = I.import_group_scans(vb, path=str(a), params=_params(), scan_list=[2])
    assert len(added) == 1 and added[0].startswith("tseries-") and added[0].endswith(".nii")
    new = b / "Raw" / "TSeries" / added[0]
    assert new.is_file() and not new.is_symlink()
    assert new.read_bytes() == (a / "Raw" / "TSeries" / "run02.nii").read_bytes()
    assert mlr.home_dir == str(b) and mlr.views is views and mlr.session_stamp is not stamp
    sp = view_get(vb, "scanParams", 2)
    assert sp.description == "A:scan2" and sp.fileName == added[0]
    assert sp.originalFileName is None and sp.originalGroupName is None
    assert sp.nFrames == 5 and sp.junkFrames == 1
    assert (b / "Etc" / "stim1.mat").is_file()
    assert view_get(vb, "stimFileName", 2) == [str(b / "Etc" / "stim1.mat")]
    assert view_get(vb, "auxParam", "myParam", 2) == "from scan 2"
    disk = _disk_groups(b)[0]
    assert len(as_list(disk.scanParams)) == 2
    assert as_list(disk.auxParams)[1].myParam == "from scan 2"   # saved


def test_import_group_matlab_reads_aux_params_of_the_current_scan(two_sessions):
    vb, a, b = two_sessions
    I.import_group_scans(vb, path=str(a), params=_params(), scan_list=[2],
                         aux_params_from_selected_scans=False)
    assert view_get(vb, "auxParam", "myParam", 2) == "from scan 1"


def test_import_group_links(two_sessions):
    vb, a, b = two_sessions
    soft = I.import_group_scans(vb, path=str(a), params=_params(linkFiles=1), scan_list=[1])
    link = b / "Raw" / "TSeries" / soft[0]
    assert link.is_symlink() and not os.path.isabs(os.readlink(link))
    assert os.path.realpath(link) == os.path.realpath(a / "Raw" / "TSeries" / "run01.nii")
    hard = I.import_group_scans(vb, path=str(a), params=_params(linkFiles=1, hardLink=1),
                                scan_list=[3])
    assert os.stat(b / "Raw" / "TSeries" / hard[0]).st_ino == \
        os.stat(a / "Raw" / "TSeries" / "run03.nii").st_ino
    assert view_get(vb, "nScans") == 3


def test_import_group_links_through_a_directory_link_at_another_depth(tmp_path, monkeypatch):
    """The open session reached through a directory link whose real target lies deeper: a
    relative target computed from the paths as written (MATLAB's linkFile) would climb from the
    link's real folder and miss -- 'Tseries file not found', dangling links left behind."""
    rng = np.random.default_rng(8)
    a = tmp_path / "A"
    make_session(str(a), [rng.normal(100, 5, DIMS + (6,)).astype(np.float32)],
                 monkeypatch=monkeypatch)
    close_session()
    real_b = tmp_path / "real" / "deep" / "B"
    make_session(str(real_b), [rng.normal(50, 5, DIMS + (6,)).astype(np.float32)],
                 monkeypatch=monkeypatch)
    close_session()
    del mlr.warn
    (tmp_path / "Blink").symlink_to(real_b, target_is_directory=True)
    from mrpytools.core.mlr import open_session
    open_session(str(tmp_path / "Blink"))
    vb = new_view()
    try:
        assert mlr.home_dir == str(tmp_path / "Blink")
        added = I.import_group_scans(vb, path=str(a), params=_params(fromGroup="A:Raw (1 scans)",
                                                                     linkFiles=1), scan_list=[1])
        link = real_b / "Raw" / "TSeries" / added[0]
        assert link.is_symlink() and not os.path.isabs(os.readlink(link))
        assert os.path.exists(link)
        assert os.path.samefile(link, a / "Raw" / "TSeries" / "run01.nii")
        assert view_get(vb, "nScans") == 2
    finally:
        mlr.reset()


def test_link_file_falls_back_to_an_absolute_target(tmp_path, monkeypatch):
    from mrpytools.io import tseries as TS
    src = tmp_path / "src.nii"
    src.write_bytes(b"x")
    real_relpath = os.path.relpath
    monkeypatch.setattr(TS.os.path, "relpath", lambda *a, **k: "nowhere/src.nii")
    TS.link_file(str(src), str(tmp_path / "dst.nii"))
    monkeypatch.setattr(TS.os.path, "relpath", real_relpath)
    assert os.readlink(tmp_path / "dst.nii") == os.path.realpath(src)
    assert (tmp_path / "dst.nii").read_bytes() == b"x"
    # a source that is itself a link is linked to by its name, as MATLAB's ln -s does
    (tmp_path / "sub").mkdir()
    (tmp_path / "alias.nii").symlink_to(src)
    TS.link_file(str(tmp_path / "alias.nii"), str(tmp_path / "sub" / "l.nii"))
    assert os.readlink(tmp_path / "sub" / "l.nii") == os.path.join("..", "alias.nii")
    assert (tmp_path / "sub" / "l.nii").read_bytes() == b"x"


def test_import_group_takes_its_files_back_when_the_scan_is_not_added(two_sessions, monkeypatch):
    vb, a, b = two_sessions
    from mrpytools.core.viewget_analysis import MatlabError
    from mrpytools.io import tseries as TS
    real_view_set = TS.view_set

    def failing_new_scan(v, param, *args):
        if param.lower() == "newscan":
            raise MatlabError("Tseries file not found: (simulated)")
        return real_view_set(v, param, *args)
    monkeypatch.setattr(TS, "view_set", failing_new_scan)
    tseries = b / "Raw" / "TSeries"
    for link in (1, 0):
        with pytest.raises(MatlabError, match="simulated"):
            I.import_group_scans(vb, path=str(a), params=_params(linkFiles=link), scan_list=[1])
        assert sorted(os.listdir(tseries)) == ["run01.nii"]           # no debris
        assert view_get(vb, "nScans") == 1 and mlr.is_open


def _stimfile(path, value):
    matfile.savemat(str(path), {"stimulus": value})


def test_import_group_stimfile_of_the_same_name_that_differs(two_sessions, headless_ui):
    """mgl names stimfiles by date: this session's Etc may hold another run's file of the same
    name. MATLAB links the imported scan to it; here it gets its own copy, with a warning."""
    vb, a, b = two_sessions
    (b / "Etc").mkdir(exist_ok=True)
    _stimfile(b / "Etc" / "stim1.mat", 99.0)                    # B's own run of that day
    mine = (b / "Etc" / "stim1.mat").read_bytes()
    I.import_group_scans(vb, path=str(a), params=_params(), scan_list=[2])
    assert (b / "Etc" / "stim1.mat").read_bytes() == mine
    assert (b / "Etc" / "stim1_A.mat").read_bytes() == (a / "Etc" / "stim1.mat").read_bytes()
    assert view_get(vb, "stimFileName", 2) == [str(b / "Etc" / "stim1_A.mat")]
    w = headless_ui.warnings[-1]
    assert "stim1.mat is not the file of that name" in w and "copied as stim1_A.mat" in w
    # imported again: the copy made before is used, no third file
    I.import_group_scans(vb, path=str(a), params=_params(), scan_list=[2])
    assert view_get(vb, "stimFileName", 3) == [str(b / "Etc" / "stim1_A.mat")]
    assert "already here as stim1_A.mat" in headless_ui.warnings[-1]
    assert sorted(os.listdir(b / "Etc")) == ["stim1.mat", "stim1_A.mat"]
    # stim1_A.mat taken by yet another file: _2
    _stimfile(b / "Etc" / "stim1_A.mat", 7.0)
    I.import_group_scans(vb, path=str(a), params=_params(), scan_list=[2])
    assert view_get(vb, "stimFileName", 4) == [str(b / "Etc" / "stim1_A_2.mat")]
    # MATLAB's: the existing file of that name, whatever it holds
    I.import_group_scans(vb, path=str(a), params=_params(), scan_list=[2],
                         rename_different_stimfiles=False)
    assert view_get(vb, "stimFileName", 5) == [str(b / "Etc" / "stim1.mat")]
    assert "(importGroupScans) Stimfile %s already exists" % (b / "Etc" / "stim1.mat") in \
        headless_ui.messages
    disk = as_list(_disk_groups(b)[0].auxParams)
    assert np.ravel(np.asarray(disk[1].stimFileName, dtype=object)).tolist() == ["stim1_A.mat"]


def test_import_group_same_stimfile_is_reused(two_sessions, headless_ui):
    vb, a, b = two_sessions
    import shutil
    (b / "Etc").mkdir(exist_ok=True)
    shutil.copyfile(a / "Etc" / "stim1.mat", b / "Etc" / "stim1.mat")
    I.import_group_scans(vb, path=str(a), params=_params(), scan_list=[2])
    assert view_get(vb, "stimFileName", 2) == [str(b / "Etc" / "stim1.mat")]
    assert sorted(os.listdir(b / "Etc")) == ["stim1.mat"]
    assert not any("is not the file of that name" in w for w in headless_ui.warnings)


def test_import_group_from_a_script_keeps_the_session_open(two_sessions, monkeypatch):
    """No view open (a script): deleting the import's own view must not close the session --
    least of all when the save was declined, which would throw away the scan in memory and
    mlr.unsaved_change and leave the copied file unused."""
    vb, a, b = two_sessions
    from mrpytools.core.mlr import open_session
    close_session()
    open_session(str(b))
    assert not mlr.live_views()
    added = I.import_group_scans(None, path=str(a), params=_params(), scan_list=[1])
    assert mlr.is_open and mlr.home_dir == str(b) and not mlr.live_views()
    assert len(as_list(as_list(mlr.groups)[0].scanParams)) == 2
    # the save declined: another program saved after the check
    monkeypatch.setattr(I, "check_session_file", lambda command: None)
    _touch_session_file(b)
    with pytest.raises(SessionChangedError):
        I.import_group_scans(None, path=str(a), params=_params(), scan_list=[3])
    assert mlr.is_open and mlr.unsaved_change is not None and not mlr.live_views()
    sp = as_list(as_list(mlr.groups)[0].scanParams)
    assert len(sp) == 3 and (b / "Raw" / "TSeries" / sp[2].fileName).is_file()
    assert added[0] in os.listdir(b / "Raw" / "TSeries")


def test_import_group_dialogs(two_sessions, headless_ui, monkeypatch):
    vb, a, b = two_sessions
    monkeypatch.setattr(headless_ui, "get_directory", lambda *a_, **k: str(a))
    seen = {}

    def select(title, items, pre=None, **k):
        seen.update(title=title, items=list(items), pre=list(pre or []))
        return [4]                                               # 'All'
    monkeypatch.setattr(headless_ui, "select_from_list", select)
    added = I.import_group_scans(vb)
    c = headless_ui.calls_to("params_dialog")[-1]
    assert c.args[0] == "Set parameters" and c.kwargs["defaults"]["fromGroup"] == "A:Raw (3 scans)"
    assert c.kwargs["defaults"]["linkFiles"] == 1                # link by default, as MATLAB
    assert seen["title"] == "Choose scans to import" and seen["pre"] == [1]
    assert seen["items"][0] == "1:scan1 (run01.nii)" and seen["items"][-1] == "All"
    assert len(added) == 3 and view_get(vb, "nScans") == 4
    assert all(os.path.islink(b / "Raw" / "TSeries" / f) for f in added)


def test_import_group_scan_list_writes_selectinlists_entries(two_sessions, headless_ui,
                                                             monkeypatch):
    """importGroupScans' scan list is selectInList(fromView,'scans',...) (importGroupScans.m:113):
    a scan whose description is MATLAB's [] is '2:run02.nii (' -- sprintf takes the file name
    for the first %s --, not '2: (run02.nii)' (the port's until 2026-12-16), which is what an
    empty text description gives."""
    vb, a, b = two_sessions
    monkeypatch.setattr(headless_ui, "get_directory", lambda *a_, **k: str(a))
    seen = {}

    def select(title, items, pre=None, **k):
        seen.update(items=list(items))
        return None                                              # (Cancel)
    monkeypatch.setattr(headless_ui, "select_from_list", select)
    real = I.view_get
    monkeypatch.setattr(I, "view_get", lambda view, what, *args: (
        None if what == "description" and args[:1] == (2,) else
        "" if what == "description" and args[:1] == (3,) else real(view, what, *args)))
    assert I.import_group_scans(vb) is None
    assert seen["items"] == ["1:scan1 (run01.nii)", "2:run02.nii (", "3: (run03.nii)", "All"]


def test_import_group_refusals(two_sessions, headless_ui, tmp_path):
    vb, a, b = two_sessions
    assert I.import_group_scans(vb, path=str(tmp_path)) is None   # no mrSession.mat there
    assert headless_ui.messages[-1].endswith("directory you wanted to import)")
    view_set(vb, "newGroup", "Empty")
    import shutil
    shutil.rmtree(b / "Empty", ignore_errors=True)               # no TSeries directory
    assert I.import_group_scans(vb, path=str(a), params=_params(toGroup="Empty"),
                                scan_list=[1]) is None
    assert headless_ui.warnings[-1] == ("(importGroupScans) Could not find directory "
                                        f"{b / 'Empty' / 'TSeries'}")
    (tmp_path / "junk").mkdir()
    matfile.savemat(str(tmp_path / "junk" / "mrSession.mat"), {"x": 1.0})
    assert I.import_group_scans(vb, path=str(tmp_path / "junk")) is None
    assert headless_ui.warnings[-1].startswith("(importGroupScans) Unknown format for mrSession")


def test_import_group_checks_the_session_file_first(two_sessions):
    vb, a, b = two_sessions
    _touch_session_file(b)
    with pytest.raises(SessionChangedError, match="Import group scans"):
        I.import_group_scans(vb, path=str(a), params=_params(), scan_list=[1])
    assert sorted(os.listdir(b / "Raw" / "TSeries")) == ["run01.nii"]
    assert mlr.home_dir == str(b) and view_get(vb, "nScans") == 1


def test_switched_session_restores_everything_even_after_an_error(two_sessions):
    vb, a, b = two_sessions
    before = {k: v for k, v in vars(mlr).items()}
    with pytest.raises(RuntimeError):
        with I.switched_session(str(a)):
            assert mlr.home_dir == str(a) and mlr.views == []
            new_view()
            raise RuntimeError("boom")
    after = vars(mlr)
    assert set(after) == set(before) and all(after[k] is before[k] for k in before)
    assert view_get(vb, "nScans") == 1


def test_switched_session_keeps_the_open_sessions_panels(two_sessions):
    """File > Import > Group reads the other session in switched_session (also when the dialog
    that follows is cancelled). The open session's panels -- mlrAnatomy's, installed on a view
    with a window -- stay as they are: no 'removed' event (the window would drop the panel's
    column and View menu item for good, while mrLastView.mat still records it visible), still in
    mlr.panels, still followed by the listeners. A panel added to the other session in the block
    goes with a 'removed' event when the block ends, as when a session closes."""
    import mrpytools.plugins.mlrAnatomy as A
    from mrpytools.core import panels as P
    vb, a, b = two_sessions
    A.register()
    vb.s.figure = object()                        # (a window: the plugin installs its panel)
    A.install(vb)
    (panel,) = P.view_panels(vb)
    panels = mlr.panels
    events, own = [], []
    listener = P.add_listener(lambda e: events.append((e.kind, e.panel.name, e.prop)))
    panel.add_listener(lambda e: own.append(e.kind))
    try:
        with I.switched_session(str(a)):
            assert mlr.home_dir == str(a) and mlr.panels is None
            other = new_view()
            other.s.figure = object()
            late = P.add_panel(other, "Other session's panel", 0.25)
        assert ("removed", "Other session's panel", None) in events and late._removed
        assert [e for e in events if e[1] == panel.name] == [] and own == []
        assert not panel._removed and panel.visible
        assert mlr.panels is panels and P.view_panels(vb) == [panel]
        assert mlr.home_dir == str(b)
        events.clear()
        P.find_control(vb, "multiBaseAlphaEdit").set("String", "0.7")
        P.hide_panel(vb, panel.name)
        assert events == [("property", panel.name, "String"), ("visible", panel.name, None)]
        assert own == ["property", "visible"] and not panel.visible
        # an error in the block: the same
        with pytest.raises(RuntimeError):
            with I.switched_session(str(a)):
                raise RuntimeError("boom")
        assert mlr.panels is panels and not panel._removed and P.view_panels(vb) == [panel]
    finally:
        P.remove_listener(listener)
