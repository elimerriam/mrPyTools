"""Tests of align/session_export.py: Export to mrLoadRet-4.5 (saveSform) and Export Talairach to
mrLR4.5 (exportTal2mrLR), on small sessions made in tmp_path (never the example data)."""

import os

import numpy as np
import pytest

from _session_factory import make_session
from mrpytools.align import session_export
from mrpytools.align.state import new_state
from mrpytools.core.lastview import mr_save_view
from mrpytools.core.mlr import close_session, mlr, open_session
from mrpytools.core.view import new_view, view_set
from mrpytools.io import matfile, nifti
from mrpytools.io.matfile import MatStruct

# (the commands' mlr.warn messages: asserted through headless_ui.warnings)
pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


SFORM = np.array([[1.9, 0.1, 0.0, -30.0], [-0.1, 1.95, 0.05, 12.0], [0.0, 0.02, 3.1, -8.0],
                  [0.0, 0.0, 0.0, 1.0]])
VOL2MAG = np.diag([1.0, 1.0, 1.0, 1.0]) + np.array([[0, 0, 0, -88.0], [0, 0, 0, -100.0],
                                                     [0, 0, 0, -150.0], [0, 0, 0, 0]])
VOL2TAL = np.diag([1.1, 1.05, 0.95, 1.0])


def _anat(path, shape=(6, 7, 5)):
    q = np.diag([1.0, 1.0, 1.0, 1.0])
    h = MatStruct(pixdim=np.ones((8, 1)), xyzt_units=10.0, qform44=q, qform_code=1.0,
                  sform44=q.copy(), sform_code=1.0)
    data = np.arange(np.prod(shape), dtype=np.float32).reshape(shape, order="F")
    nifti.write_nifti(str(path), data, h, "float32")


def build_session(root, *, last_view=True, n_scans=2):
    """A session with ``n_scans`` scans in Raw, two anatomies and (``last_view``) an
    mrLastView.mat with both loaded as bases; closed again."""
    rng = np.random.default_rng(3)
    datas = [rng.random((5, 4, 3, 6)).astype(np.float32) * 100 for _ in range(n_scans)]
    v = make_session(str(root), datas)
    os.makedirs(os.path.join(root, "Anatomy"), exist_ok=True)
    _anat(os.path.join(root, "Anatomy", "a_anat.nii"))
    _anat(os.path.join(root, "Anatomy", "b_anat.nii"), shape=(5, 5, 5))
    if last_view:
        from mrpytools.io.anat import load_anat
        load_anat(v, "a_anat.nii")
        load_anat(v, "b_anat.nii")
        mr_save_view(v)
    close_session()
    return str(root)


def scan_files(root):
    d = os.path.join(root, "Raw", "TSeries")
    return [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.endswith(".nii")]


def file_bytes(p):
    with open(p, "rb") as f:
        return f.read()


def session_scans(root):
    g = matfile.loadmat(os.path.join(root, "mrSession.mat"))["groups"]
    g = g if isinstance(g, MatStruct) else g[0]
    sp = g.scanParams
    return [sp] if isinstance(sp, MatStruct) else list(sp)


@pytest.fixture
def session(tmp_path, headless_ui):
    root = build_session(tmp_path / "s")
    headless_ui.calls.clear()
    yield root
    close_session()


@pytest.fixture
def state():
    s = new_state()
    pd = np.ones((8, 1))
    s.volume_hdr = MatStruct(sform44=np.eye(4), qform44=np.eye(4), sform_code=1.0,
                             qform_code=1.0, pixdim=pd)
    s.vol_base = MatStruct(name="vol.nii", vol2mag=VOL2MAG, vol2tal=None, talInfo=None)
    s.xform = SFORM.copy()
    return s


# ----------------------------------------------------------------------------------------------
# Export to mrLoadRet-4.5
# ----------------------------------------------------------------------------------------------
def test_export_writes_every_scan_header_and_the_session(session, state, headless_ui):
    files = scan_files(session)
    before = [file_bytes(f) for f in files]
    out = session_export.export_mrloadret4(state, session_dir=session, remove_bases=[])
    assert out == files
    for f, b in zip(files, before):
        a = file_bytes(f)
        changed = [i for i in range(len(b)) if a[i] != b[i]]
        assert changed and all(254 <= i < 256 or 280 <= i < 328 for i in changed)
        h = nifti.read_header(f)
        np.testing.assert_allclose(h.sform44, SFORM.astype(np.float32), atol=1e-5)
        assert h.sform_code == 1
    sps = session_scans(session)
    for sp in sps:
        np.testing.assert_allclose(sp.niftiHdr.sform44, SFORM.astype(np.float32), atol=1e-5)
        np.testing.assert_array_equal(sp.vol2mag, VOL2MAG)
    assert headless_ui.messages[:2] == ["Nifti hdr for scan 1 in Raw group has been modified",
                                        "Nifti hdr for scan 2 in Raw group has been modified"]
    (dlg,) = headless_ui.calls_to("params_dialog")
    assert dlg.args[0] == "Choose groups to export alignment to"
    assert not mlr.is_open                                    # the view deleted: MLR cleared


def test_export_groups_and_sform_code(session, headless_ui):
    files = scan_files(session)
    session_export.save_sform(SFORM, 3, VOL2TAL, VOL2MAG, session_dir=session, groups=["Raw"],
                              remove_bases=[])
    for f in files:
        assert nifti.read_header(f).sform_code == 3
    sps = session_scans(session)
    np.testing.assert_array_equal(sps[0].vol2tal, VOL2TAL)
    headless_ui.calls.clear()
    before = [file_bytes(f) for f in files]
    session_export.save_sform(SFORM, 0, VOL2TAL, None, session_dir=session, groups=[],
                              remove_bases=[])
    assert [file_bytes(f) for f in files] == before          # no group: nothing written
    session_export.save_sform(SFORM, 0, VOL2TAL, None, session_dir=session, groups=["Raw"],
                              remove_bases=[])
    # (not in MATLAB) a warning before sform_code 0 goes into the scans: mrLoadRet then ignores
    # their sform
    assert headless_ui.warnings == [session_export.SFORM_CODE_0_WARNING] + \
        ["(saveSform) Overwriting an old Tal xForm"] * 2
    assert nifti.read_header(files[0]).sform_code == 0       # cbiWriteNiftiHeader's code as is
    headless_ui.calls.clear()
    session_export.save_sform(SFORM, 0, VOL2TAL, None, session_dir=session, groups=["Raw"],
                              remove_bases=[], matlab=True)
    assert session_export.SFORM_CODE_0_WARNING not in headless_ui.warnings   # MATLAB: silent


def test_export_matlab_header(session, headless_ui):
    import struct
    files = scan_files(session)
    with open(files[0], "r+b") as f:                         # a description in the scan file
        f.seek(148)
        f.write(struct.pack("<80s", b"run one"))
    h0 = nifti.read_header(files[0])
    assert h0.slice_end == 2 and h0.descrip.startswith("run one")
    session_export.save_sform(SFORM, 1, None, None, session_dir=session, groups=["Raw"],
                              remove_bases=[], matlab=True)
    h = nifti.read_header(files[0])
    np.testing.assert_allclose(h.sform44, SFORM.astype(np.float32), atol=1e-5)
    # the header mlrImageReadNiftiHeader rebuilt (cbiCreateNiftiHeader's fields), written whole
    assert h.slice_end == 0 and h.descrip.strip("\x00") == ""
    assert h.datatype == h0.datatype and h.vox_offset == h0.vox_offset


def test_export_removes_bases_from_mrlastview(session, headless_ui, monkeypatch):
    lv = os.path.join(session, "mrLastView.mat")
    assert session_export.last_view_base_names(lv) == ["a_anat", "b_anat"]
    before = matfile.loadmat(lv)
    # the dialog: selectInList of the bases (with 'All'), nothing preselected
    monkeypatch.setattr(headless_ui, "select_from_list",
                        lambda title, items, pre=None, **k: headless_ui._record(
                            "select_from_list", title, list(items), list(pre or [])) or [1])
    session_export.save_sform(SFORM, 1, None, None, session_dir=session, groups=["Raw"])
    (call,) = headless_ui.calls_to("select_from_list")
    assert call.args == ("Choose bases to remove", ["a_anat", "b_anat", "All"], [])
    assert headless_ui.messages[-2:] == [
        "(saveSform) Removing base anatomies from mrLastView. Note that if  you have a session "
        "open, you still have to remove the bases manually.",
        f"(saveSform) The alignment is saved in session {os.path.basename(session)}: a mrLoadRet "
        "window -- mrPyTools' or MATLAB's -- that has this session open still shows the old one; "
        "close the session there and open it again to see the new alignment."]
    after = matfile.loadmat(lv)
    assert session_export.last_view_base_names(lv) == ["b_anat"]
    assert matfile.mat_diff(before["viewSettings"], after["viewSettings"], "vs") == []
    for k in before["view"].keys():
        if k != "baseVolumes":
            assert matfile.mat_diff(before["view"][k], after["view"][k], k) == [], k
    b_before = list(before["view"].baseVolumes)[1]
    b_after = after["view"].baseVolumes
    b_after = b_after if isinstance(b_after, MatStruct) else list(b_after)[0]
    assert matfile.mat_diff(b_before, b_after, "b") == []


def test_remove_all_bases_and_cancel(session, headless_ui):
    lv = os.path.join(session, "mrLastView.mat")
    before = file_bytes(lv)
    session_export.save_sform(SFORM, 1, None, None, session_dir=session, groups=["Raw"])
    assert file_bytes(lv) == before                          # headless list: Cancel
    session_export.remove_last_view_bases(lv, [1, 2])
    assert session_export.last_view_base_names(lv) == []
    v = matfile.loadmat(lv)["view"]
    assert v.baseVolumes.shape == (1, 0) and "name" in v.baseVolumes.fieldnames


def test_unreadable_mrlastview(session, headless_ui):
    with open(os.path.join(session, "mrLastView.mat"), "wb") as f:
        f.write(b"not a mat file at all, " * 10)
    session_export.save_sform(SFORM, 1, None, None, session_dir=session, groups=["Raw"],
                              remove_bases=[1])
    assert session_export.LAST_VIEW_ERROR in headless_ui.messages


def test_export_from_pwd_question(session, state, headless_ui, monkeypatch):
    monkeypatch.chdir(session)
    answers = iter(["Yes"])
    monkeypatch.setattr(headless_ui, "ask_question", lambda q, c, d=None: headless_ui._record(
        "ask_question", q, c, d) or next(answers))
    session_export.export_mrloadret4(state, remove_bases=[])
    qs = [c.args[0] for c in headless_ui.calls_to("ask_question")]
    assert qs == [f"Save alignment to {os.path.basename(session)}?"]
    assert nifti.read_header(scan_files(session)[0]).sform_code == 1


@pytest.mark.parametrize("answer", ["Yes", "No"])
def test_export_through_the_file_dialog_asks_matlabs_question_with_matlab(
        session, state, headless_ui, monkeypatch, tmp_path, answer):
    """``matlab=True``: MATLAB's homeDir question after every file-dialog pick (uigetfile's
    folder ends with a separator, MLR.homeDir does not), 'No' aborting the export."""
    monkeypatch.chdir(tmp_path)                              # no mrSession.mat here
    titles = []
    monkeypatch.setattr(headless_ui, "get_file", lambda title, *a, **k: titles.append(title)
                        or os.path.join(session, "mrSession.mat"))
    monkeypatch.setattr(headless_ui, "ask_question", lambda q, c, d=None: headless_ui._record(
        "ask_question", q, c, d) or answer)
    before = file_bytes(scan_files(session)[0])
    out = session_export.export_mrloadret4(state, remove_bases=[], matlab=True)
    name = os.path.basename(session)
    assert [c.args[0] for c in headless_ui.calls_to("ask_question")] == [
        f"mrLoadRet is open on session {name}? Ok to close and open on {name}"]
    assert titles == ["Choose a mrSession.mat file to save alignment to"]
    if answer == "No":
        assert out is None and file_bytes(scan_files(session)[0]) == before
        assert headless_ui.warnings == [f"(saveSform) Could not open a view to {name}"]
    else:
        assert out == scan_files(session)
    assert not any("open it again" in m for m in headless_ui.messages)   # (MATLAB's texts only)


def test_export_through_the_file_dialog_asks_nothing_by_default(session, state, headless_ui,
                                                                monkeypatch, tmp_path):
    """The fix: nothing else is open in this program, so there is nothing to close -- no question
    (MATLAB's always comes, and its 'No' aborts); a message after the export says that a window
    open on the session must reopen it."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(headless_ui, "get_file",
                        lambda *a, **k: os.path.join(session + os.sep, "mrSession.mat"))
    out = session_export.export_mrloadret4(state, remove_bases=[])
    assert out == scan_files(session)
    assert headless_ui.calls_to("ask_question") == []
    assert headless_ui.messages[-1].startswith(
        f"(saveSform) The alignment is saved in session {os.path.basename(session)}: a mrLoadRet "
        "window")
    # the session open here under another name of the same folder (a link): still no question
    link = str(tmp_path / "link")
    os.symlink(session, link)
    open_session(link)
    new_view()
    headless_ui.calls.clear()
    assert session_export.export_mrloadret4(state, session_dir=session, remove_bases=[])
    assert headless_ui.calls_to("ask_question") == []


def test_export_refuses_another_file(state, headless_ui, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(headless_ui, "get_file", lambda *a, **k: str(tmp_path / "other.mat"))
    assert session_export.export_mrloadret4(state) is None
    assert headless_ui.warnings == ["(saveSform) other.mat is not an mrSession file"]


def test_export_cancel_in_the_groups_dialog(session, state, headless_ui, monkeypatch):
    before = [file_bytes(f) for f in scan_files(session)]
    monkeypatch.setattr(headless_ui, "params_dialog", lambda *a, **k: None)
    assert session_export.export_mrloadret4(state, session_dir=session) is None
    assert [file_bytes(f) for f in scan_files(session)] == before
    assert not mlr.is_open                                   # (MATLAB leaves its view open)


def test_export_missing_file_and_unsafe_targets(session, headless_ui):
    files = scan_files(session)
    os.rename(files[0], files[0] + ".moved")
    session_export.save_sform(SFORM, 1, None, None, session_dir=session, groups=["Raw"],
                              remove_bases=[])
    assert f"(saveSform) Could not open file {files[0]}" in headless_ui.messages
    np.testing.assert_allclose(nifti.read_header(files[1]).sform44, SFORM.astype(np.float32),
                               atol=1e-5)
    os.rename(files[0] + ".moved", files[0])
    os.chmod(files[1], 0o444)
    try:
        before = [file_bytes(f) for f in files]
        headless_ui.calls.clear()
        assert session_export.save_sform(np.eye(4), 1, None, None, session_dir=session,
                                         groups=["Raw"], remove_bases=[]) is None
        assert [file_bytes(f) for f in files] == before       # nothing written
        assert headless_ui.warnings[0].startswith("(saveSform) The alignment was not exported "
                                                  "(nothing written)")
    finally:
        os.chmod(files[1], 0o644)


@pytest.fixture
def session3(tmp_path, headless_ui):
    """A session with three scans (and an mrLastView.mat)."""
    root = build_session(tmp_path / "s3", n_scans=3)
    headless_ui.calls.clear()
    yield root
    close_session()


@pytest.mark.parametrize("how", ["write", "read_back"])
def test_export_failure_half_way_puts_every_header_back(session3, headless_ui, monkeypatch, how):
    """A failure at the second of three scan files -- the write itself, or the header that does
    not read back as written (fileops._check_written) -- leaves every scan file and mrSession.mat
    as they were (the first file's new header is put back)."""
    from mrpytools.align import fileops
    files = scan_files(session3)
    assert len(files) == 3
    before = [file_bytes(f) for f in files]
    sess = os.path.join(session3, "mrSession.mat")
    sess_before = file_bytes(sess)
    n = []
    if how == "write":
        real = session_export._write_scan_sform

        def flaky(f, *a, **k):
            n.append(f)
            if len(n) == 2:
                with open(f, "r+b") as fh:                    # half a header, then the failure
                    fh.seek(280)
                    fh.write(b"\xff" * 24)
                raise OSError("disk full")
            return real(f, *a, **k)
        monkeypatch.setattr(session_export, "_write_scan_sform", flaky)
        match = "disk full"
    else:
        real = fileops._check_written

        def flaky(path, *a, **k):
            n.append(path)
            if len(n) == 2:
                raise OSError(f"the header of {path} does not read back as written")
            return real(path, *a, **k)
        monkeypatch.setattr(fileops, "_check_written", flaky)
        match = "does not read back"
    with pytest.raises(OSError, match=match):
        session_export.save_sform(SFORM, 1, VOL2TAL, VOL2MAG, session_dir=session3,
                                  groups=["Raw"], remove_bases=[])
    assert [file_bytes(f) for f in files] == before
    assert file_bytes(sess) == sess_before
    (w,) = [w for w in headless_ui.warnings if "failed" in w]
    assert w.startswith(f"(saveSform) Writing the header of {files[1]} failed (OSError: ")
    assert w.endswith("nothing was exported (mrSession.mat was not changed): the headers of the 2 "
                      "files it wrote (or was writing) were put back as they were")
    assert not mlr.is_open


def test_export_declined_session_save_puts_the_headers_back(session3, headless_ui, monkeypatch):
    """Another program saves mrSession.mat while the scan headers are written; the question
    (Overwrite / Cancel) is answered Cancel (the headless default): the headers are put back and
    the error says that nothing was exported -- not that the change is in memory (the session is
    closed at the end) or that save_session(force=True) would save it."""
    from mrpytools.io.session import SessionChangedError
    files = scan_files(session3)
    before = [file_bytes(f) for f in files]
    sess = os.path.join(session3, "mrSession.mat")
    real = session_export._write_scan_sform
    n = []

    def other_program_saves(f, *a, **k):
        n.append(f)
        out = real(f, *a, **k)
        if len(n) == 3:
            d = matfile.loadmat(sess)
            d["session"].description = "saved by MATLAB meanwhile"
            matfile.savemat(sess, d)
        return out
    monkeypatch.setattr(session_export, "_write_scan_sform", other_program_saves)
    with pytest.raises(SessionChangedError) as e:
        session_export.save_sform(SFORM, 1, VOL2TAL, VOL2MAG, session_dir=session3,
                                  groups=["Raw"], remove_bases=[])
    assert [file_bytes(f) for f in files] == before
    assert matfile.loadmat(sess)["session"].description == "saved by MATLAB meanwhile"
    text = str(e.value)
    assert text.startswith("'Export to mrLoadRet-4.5' was undone: mrSession.mat was changed by "
                           "another program")
    assert "the headers of the 3 files it wrote (or was writing) were put back as they were" in \
        text
    assert "in memory" not in text and "force=True" not in text
    assert e.value.declined and "was undone" in e.value.summary
    assert mlr.unsaved_change is None and not mlr.is_open


def test_export_with_another_session_open(session, state, headless_ui, tmp_path, monkeypatch):
    other = build_session(tmp_path / "other", last_view=False, n_scans=1)
    open_session(other)
    v = new_view()
    asked = []
    monkeypatch.setattr(headless_ui, "ask_question",
                        lambda q, c, d=None: asked.append(q) or "Yes")
    v.s.figure = 1.0                                         # a window: not closed
    assert session_export.export_mrloadret4(state, session_dir=session) is None
    assert asked == [f"mrLoadRet is open on session other? Ok to close and open on "
                     f"{os.path.basename(session)}"]
    assert mlr.is_open and mlr.home_dir == other
    v.s.figure = None
    assert session_export.export_mrloadret4(state, session_dir=session, remove_bases=[])
    assert not mlr.is_open


def test_export_refusals(state, headless_ui, session):
    s = new_state()
    assert session_export.export_mrloadret4(s) is None
    assert headless_ui.warnings == ["(mrAlignGUI) Volume header does not exist yet"]
    s.volume_hdr = state.volume_hdr
    assert session_export.export_mrloadret4(s) is None
    assert headless_ui.warnings[-1] == "(mrAlignGUI) No volume loaded"
    state.read_only = True
    before = file_bytes(scan_files(session)[0])
    assert session_export.export_mrloadret4(state, session_dir=session) is None
    assert file_bytes(scan_files(session)[0]) == before
    assert headless_ui.calls_to("params_dialog") == []


# ----------------------------------------------------------------------------------------------
# Export Talairach
# ----------------------------------------------------------------------------------------------
def test_export_tal_to_scans(session, state, headless_ui):
    state.vol_base.vol2tal = VOL2TAL
    state.vol_base.talInfo = MatStruct(AC=np.array([[1.0, 2.0, 3.0]]))
    out = session_export.export_tal_to_mrlr(state, session_dir=session, types=["EPIs_"])
    assert out["scans"] == [("Raw", 1), ("Raw", 2)]
    for sp in session_scans(session):
        np.testing.assert_array_equal(sp.vol2tal, VOL2TAL)
        np.testing.assert_array_equal(sp.vol2mag, VOL2MAG)
    assert headless_ui.warnings == ["(viewSet) Unknown parameter scanTalInfo"] * 2
    assert headless_ui.messages[:4] == [
        "vol2tal for scan 1 in Raw group has been added",
        "vol2mag for scan 1 in Raw group has been added",
        "vol2tal for scan 2 in Raw group has been added",
        "vol2mag for scan 2 in Raw group has been added"]
    assert [c.args[0] for c in headless_ui.calls_to("params_dialog")] == [
        "Choose groups to export Talairach information to"]
    assert not mlr.is_open


def test_export_tal_dialogs(session, state, headless_ui):
    state.vol_base.vol2tal = VOL2TAL
    session_export.export_tal_to_mrlr(state, session_dir=session)
    calls = headless_ui.calls_to("params_dialog")
    assert [c.args[0] for c in calls] == [
        "Choose types of files to export Talairach information to",
        "Choose groups to export Talairach information to"]
    # Bases_: the question, then loadAnat's dialog (headless: No / Cancel)
    assert [c.args[0] for c in headless_ui.calls_to("ask_question")] == [
        "Would you like to choose another base to add the Talaiarch transform to?"]
    assert "You will now choose base anatomies one at a time to save the Talaiarach " \
           "information to." in headless_ui.messages


def _set_scan(root, scan, **fields):
    open_session(root)
    v = new_view()
    for k, val in fields.items():
        view_set(v, k, val, scan, 1)
    from mrpytools.core.mlr import save_session
    save_session(force=True)
    close_session()


@pytest.mark.parametrize("answer,skipped,saved", [("Skip", True, True), ("", True, True),
                                                  ("Continue", False, True),
                                                  ("Abort", True, False)])
def test_export_tal_different_volume_question(session, state, headless_ui, monkeypatch, answer,
                                              skipped, saved):
    state.vol_base.vol2tal = VOL2TAL
    other = np.eye(4) * 2
    other[3, 3] = 1
    _set_scan(session, 2, scanvol2mag=other)
    before = file_bytes(os.path.join(session, "mrSession.mat"))
    monkeypatch.setattr(headless_ui, "ask_question", lambda q, c, d=None: headless_ui._record(
        "ask_question", q, c, d) or answer)
    session_export.export_tal_to_mrlr(state, session_dir=session, types=["EPIs_"],
                                      groups=["Raw"])
    (q,) = headless_ui.calls_to("ask_question")
    assert q.args == ("Scan 2 in Raw group is aligned to a different volume. This is almost "
                      "certainly an error. Please indicate whether to continue anyway, or skip "
                      "saving the Talairach transform to this scan (recommended).",
                      ["Skip", "Continue", "Abort"], "Skip")
    if not saved:
        assert file_bytes(os.path.join(session, "mrSession.mat")) == before
        assert headless_ui.warnings[-1] == ("(exportTal2mrLR) Exiting and not saving the "
                                            "Talairach information.")
        return
    sps = session_scans(session)
    np.testing.assert_array_equal(sps[0].vol2tal, VOL2TAL)
    if skipped:
        np.testing.assert_array_equal(sps[1].vol2mag, other)
    else:
        np.testing.assert_array_equal(sps[1].vol2mag, VOL2MAG)
        assert "vol2mag for scan 2 in Raw group has been changed" in headless_ui.messages


@pytest.mark.parametrize("matlab", [False, True])
def test_export_tal_sform_code_3(session, state, headless_ui, matlab):
    state.vol_base.vol2tal = VOL2TAL
    _set_scan(session, 1, scansformcode=3.0)
    session_export.export_tal_to_mrlr(state, session_dir=session, types=["EPIs_"],
                                      groups=["Raw"], matlab=matlab)
    sps = session_scans(session)
    warn = [w for w in headless_ui.warnings if "sform_code is 3" in w]
    assert warn[0] == (
        "(exportTal2mrLR) Scan 1 in group Raw  has been directly aligned to a base with a "
        "Talairach transformation (e.g., its sform_code is 3), so changing its TalInfo will "
        "create too many problems. We may be able to support this type of change later, but "
        "for now, you need to stick with the transform youve got.")
    assert np.size(sps[0].get("vol2tal")) == 0 or sps[0].get("vol2tal") is None
    if matlab:          # MATLAB reads the view's current scan (scan 1) for every scan
        assert len(warn) == 2
        assert np.size(sps[1].get("vol2tal")) == 0 or sps[1].get("vol2tal") is None
    else:
        assert len(warn) == 1
        np.testing.assert_array_equal(sps[1].vol2tal, VOL2TAL)


def test_export_tal_rois_and_bases(session, state, headless_ui, monkeypatch):
    state.vol_base.vol2tal = VOL2TAL
    roi_dir = os.path.join(session, "ROIs")
    os.makedirs(roi_dir, exist_ok=True)
    roi = MatStruct(name="r1", voxelSize=np.array([[1.0, 1.0, 1.0]]), xform=np.eye(4),
                    coords=np.array([[1.0], [2.0], [3.0], [1.0]]), color="blue", sformCode=1.0)
    matfile.savemat(os.path.join(roi_dir, "r1.mat"), {"r1": roi})
    files = []

    def get_file(title, *a, **k):
        headless_ui._record("get_file", title)
        if title == "Choose one or more ROIs":
            return [os.path.join(roi_dir, "r1.mat")]
        return None
    monkeypatch.setattr(headless_ui, "get_file", get_file)

    def ask(question, choices=None, default=None):
        if isinstance(choices, dict):                        # loadAnat's file dialog
            headless_ui._record("anat_dialog", question)
            files.append(question)
            return os.path.join(session, "Anatomy", "a_anat.nii") if len(files) == 1 else None
        return default
    monkeypatch.setattr(mlr, "ask", ask)
    answers = iter(["Yes", "No"])
    monkeypatch.setattr(headless_ui, "ask_question", lambda q, c, d=None: next(answers))
    out = session_export.export_tal_to_mrlr(state, session_dir=session,
                                            types=["ROIs_", "Bases_"])
    assert files == ["Choose anatomy file", "Choose anatomy file"]   # also after 'No'
    saved = matfile.loadmat(os.path.join(roi_dir, "r1.mat"))["r1"]
    np.testing.assert_array_equal(saved.vol2tal, VOL2TAL)
    np.testing.assert_array_equal(saved.vol2mag, VOL2MAG)
    assert out["bases"] and out["rois"]
    base = matfile.loadmat(os.path.join(session, "Anatomy", "a_anat.mat"))["base"]
    np.testing.assert_array_equal(base.vol2tal, VOL2TAL)
    assert "vol2tal for ROI r1 has been added" in headless_ui.messages
    assert "vol2tal for Base a_anat has been added" in headless_ui.messages


def test_export_tal_refusals(state, headless_ui, session):
    assert session_export.export_tal_to_mrlr(state, session_dir=session) is None
    assert headless_ui.warnings == [
        "(mrAlignGUI) The destination volume has no Talairach transform (vol2tal): set it "
        "first (Talairach > Set Talairach Tranform)"]
    state.vol_base.vol2tal = VOL2TAL
    state.read_only = True
    assert session_export.export_tal_to_mrlr(state, session_dir=session) is None


def test_export_refuses_a_nan_sform(session, headless_ui):
    files = scan_files(session)
    before = [file_bytes(f) for f in files]
    bad = SFORM.copy()
    bad[0, 0] = np.nan
    assert session_export.save_sform(bad, 1, None, None, session_dir=session, groups=["Raw"],
                                     remove_bases=[]) is None
    assert [file_bytes(f) for f in files] == before
    assert "not finite" in headless_ui.warnings[0]


# ----------------------------------------------------------------------------------------------
# mrLastView.mat: bases whose h holds a graphics handle (MCOS), as MATLAB's mrSaveView saves them
# ----------------------------------------------------------------------------------------------
def _mcos_ref(classname, obj_id):
    """An MCOS object reference as a struct field holds it (io/matfile.py: a MatOpaque): flags
    mxOPAQUE, an empty name, the type system 'MCOS', the class name and the uint32 reference into
    the subsystem data (object ``obj_id``)."""
    import struct
    from mrpytools.io.matfile import _Writer, miINT8, miMATRIX, miUINT32, mxOPAQUE
    body = _Writer.elem(miUINT32, struct.pack("<II", mxOPAQUE, 0))
    body += _Writer.elem(miINT8, b"")
    body += _Writer.elem(miINT8, b"MCOS")
    body += _Writer.elem(miINT8, classname.encode("latin-1"))
    body += _Writer().matrix(np.array([[0xDD000000, 2, 1, 1, obj_id, 1]], dtype=np.uint32).T)
    return struct.pack("<II", miMATRIX, len(body)) + body


def _bases_element(names, classes, shape=None):
    """view.baseVolumes as a struct array (fields name, data, h), each h an MCOS reference."""
    import struct
    from mrpytools.io.matfile import _Writer, miINT8, miINT32, miMATRIX, mxSTRUCT
    w = _Writer()
    fields = ["name", "data", "h"]
    flen = max(len(f) for f in fields) + 1
    body = w._header(mxSTRUCT, shape or (1, len(names)), "")
    body += _Writer.elem(miINT32, struct.pack("<i", flen))
    body += _Writer.elem(miINT8, b"".join(f.encode().ljust(flen, b"\0") for f in fields))
    for k, (n, c) in enumerate(zip(names, classes)):
        body += w.matrix(n) + w.matrix(np.full((2, 3), k + 1.0)) + _mcos_ref(c, k + 1)
    return struct.pack("<II", miMATRIX, len(body)) + body


MCOS_NAMES = ["left_WM", "x_left_Flat", "tseries"]
MCOS_CLASSES = ["matlab.graphics.primitive.Patch", "matlab.graphics.primitive.Image",
                "matlab.graphics.primitive.Image"]


def write_mcos_last_view(path, names=MCOS_NAMES, classes=MCOS_CLASSES, *, compress=False,
                         shape=None):
    """An mrLastView.mat as MATLAB writes it: viewSettings, view (viewType, baseVolumes whose h are
    graphics handles, curBase) and the subsystem data the handles refer to (the header points to
    it). Returns the file's bytes."""
    import struct
    import zlib
    from mrpytools.io.matfile import _Writer, miCOMPRESSED, mxSTRUCT
    from mrpytools.io import matsplice
    w = _Writer()
    vs = w.matrix(MatStruct(version=2.0, panels=None), "viewSettings")
    view = matsplice._struct_element(w._header(mxSTRUCT, (1, 1), "view"), [
        ("viewType", w.matrix("Volume")), ("baseVolumes", _bases_element(names, classes, shape)),
        ("curBase", w.matrix(2.0))])
    if compress:
        z = zlib.compress(view)
        view = struct.pack("<II", miCOMPRESSED, len(z)) + z
    sub = w.matrix(np.arange(200, dtype=np.uint8).reshape(1, -1))
    pos = 128 + len(vs) + len(view)
    head = b"MATLAB 5.0 MAT-file, Platform: MACI64, Created on: test".ljust(116, b" ")
    data = head + struct.pack("<Q", pos) + struct.pack("<H", 0x0100) + b"IM" + vs + view + sub
    with open(path, "wb") as f:
        f.write(data)
    return data


def _layout(path):
    """``(buf, elements, outer, k, inner, data)`` of a mrLastView.mat's view.baseVolumes, read
    into memory (small test files)."""
    from mrpytools.io import matsplice
    from mrpytools.io.matfile import _Reader
    buf = file_bytes(path)
    r = _Reader(buf, "<")
    els, _t, data, ds, nb = matsplice._variable(buf, r, "view", path)
    outer, k, inner = matsplice._field_layout(data, ds, nb, r, "view", "baseVolumes")
    return buf, els, outer, k, inner, data


def _element_bytes(path, i):
    _buf, _els, _o, _k, inner, data = _layout(path)
    spans = inner["elements"][i]
    return bytes(data[spans[0][0]:spans[-1][1]])


@pytest.mark.parametrize("compress", [False, True])
def test_remove_bases_whose_h_is_a_graphics_handle(tmp_path, compress):
    """MATLAB's mrLastView.mat holds each base's graphics handle (an MCOS object) in h, which the
    MAT writer cannot write: the bases left are copied byte for byte, their handles and the
    subsystem data kept; viewSettings and the view's other fields keep their bytes."""
    from mrpytools.io.matfile import MatFileError, MatOpaque
    from mrpytools.io.matsplice import replace_struct_fields, top_level_elements
    from mrpytools.io.matfile import _Reader
    lv = str(tmp_path / "mrLastView.mat")
    before = write_mcos_last_view(lv, compress=compress)
    kept_bytes = [_element_bytes(lv, 0), _element_bytes(lv, 2)]
    old_view = matfile.loadmat(lv)["view"]
    assert [b.h.classname for b in old_view.baseVolumes] == MCOS_CLASSES
    with pytest.raises(MatFileError, match="cannot write"):      # (re-encoding refuses them)
        replace_struct_fields(lv, str(tmp_path / "x.mat"), "view",
                              {"baseVolumes": old_view.baseVolumes})
    assert session_export.last_view_removal_problem(lv) is None
    assert session_export.remove_last_view_bases(lv, [2], expect_names=MCOS_NAMES) == \
        ["left_WM", "tseries"]
    d, info = matfile.loadmat(lv, return_info=True)
    bv = d["view"].baseVolumes
    assert bv.shape == (1, 2) and [b.name for b in bv] == ["left_WM", "tseries"]
    assert all(isinstance(b.h, MatOpaque) for b in bv)
    assert [b.h.classname for b in bv] == [MCOS_CLASSES[0], MCOS_CLASSES[2]]
    assert info["n_opaque"] == 2
    np.testing.assert_array_equal(bv[1].data, np.full((2, 3), 3.0))
    assert [_element_bytes(lv, 0), _element_bytes(lv, 1)] == kept_bytes
    after = file_bytes(lv)
    # viewSettings, the subsystem data and the view's other fields: byte for byte
    els_b = top_level_elements(before, _Reader(before, "<"))
    els_a = top_level_elements(after, _Reader(after, "<"))
    assert [e[3] for e in els_a] == ["viewSettings", "view", None]
    for i in (0, 2):
        assert before[els_b[i][0]:els_b[i][1]] == after[els_a[i][0]:els_a[i][1]]
    _b, _e, ob, kb, _ib, db = _layout_from_bytes(before, tmp_path, "b.mat")
    _a, _e2, oa, ka, _ia, da = _layout(lv)
    for j, name in enumerate(oa["fieldnames"]):
        if name != "baseVolumes":
            sb, eb = ob["elements"][0][j]
            sa, ea = oa["elements"][0][j]
            assert db[sb:eb] == da[sa:ea], name
    assert matfile.loadmat(lv)["view"].viewType == "Volume"


def _layout_from_bytes(data, tmp_path, name):
    p = str(tmp_path / name)
    with open(p, "wb") as f:
        f.write(data)
    return _layout(p)


@pytest.mark.parametrize("shape,remove,want", [((1, 3), [1, 2, 3], (1, 0)),
                                               ((3, 1), [2], (2, 1)),
                                               ((3, 1), [1, 2, 3], (0, 1)),
                                               ((1, 1), [1], (1, 0))])
def test_removal_shapes_are_matlabs(tmp_path, shape, remove, want):
    """``x(idx) = []``: a column stays a column, anything else becomes a row (MATLAB)."""
    from mrpytools.io.matsplice import remove_struct_array_elements
    n = shape[0] * shape[1]
    lv = str(tmp_path / "lv.mat")
    write_mcos_last_view(lv, MCOS_NAMES[:n], MCOS_CLASSES[:n], shape=shape)
    out = remove_struct_array_elements(lv, lv, "view", "baseVolumes", [i - 1 for i in remove])
    assert out["shape"] == want and out["written"]
    bv = matfile.loadmat(lv)["view"].baseVolumes
    assert tuple(bv.shape) == want and "h" in bv.fieldnames


def test_removal_refusals_write_nothing(tmp_path):
    from mrpytools.io.matfile import MatFileError
    from mrpytools.io.matsplice import remove_struct_array_elements, struct_array_deletion_problem
    lv = str(tmp_path / "lv.mat")
    before = write_mcos_last_view(lv)
    with pytest.raises(MatFileError, match="out of range for deletion"):
        remove_struct_array_elements(lv, lv, "view", "baseVolumes", [3])
    assert remove_struct_array_elements(lv, lv, "view", "baseVolumes", [])["written"] is False
    with pytest.raises(MatFileError, match="no field"):
        remove_struct_array_elements(lv, lv, "view", "ROIs", [0])
    with pytest.raises(MatFileError, match="not a struct"):
        remove_struct_array_elements(lv, lv, "view", "viewType", [0])
    assert file_bytes(lv) == before
    assert [p for p in os.listdir(tmp_path) if p.startswith(".mrpy")] == []
    assert struct_array_deletion_problem(lv, "view", "curBase").endswith("not a struct "
                                                                         "(MATLAB class 6)")
    big = bytearray(before)
    big[126:128] = b"MI"
    (tmp_path / "be.mat").write_bytes(bytes(big))
    assert struct_array_deletion_problem(str(tmp_path / "be.mat"), "view", "baseVolumes") == \
        "it is a big-endian MAT file"
    (tmp_path / "v73.mat").write_bytes(b"MATLAB 7.3 MAT-file".ljust(128, b" "))
    assert "v7.3" in struct_array_deletion_problem(str(tmp_path / "v73.mat"), "view",
                                                   "baseVolumes")
    os.chmod(lv, 0o444)
    try:
        assert struct_array_deletion_problem(lv, "view", "baseVolumes") == f"{lv} is not writable"
    finally:
        os.chmod(lv, 0o644)


def test_removal_check_catches_a_wrong_write(tmp_path, monkeypatch):
    """The read-back check (byte ranges, dims, the decoded field) refuses a file written wrong:
    mrLastView.mat is left as it was."""
    from mrpytools.io import matsplice
    from mrpytools.io.matfile import MatFileError
    lv = str(tmp_path / "lv.mat")
    before = write_mcos_last_view(lv)
    real = matsplice._write_pieces

    def corrupt(fh, pieces):
        real(fh, pieces)
        fh.seek(-3, os.SEEK_END)                     # (a byte of the subsystem data)
        fh.write(b"\x99")
    monkeypatch.setattr(matsplice, "_write_pieces", corrupt)
    with pytest.raises(MatFileError, match="changed the subsystem data"):
        matsplice.remove_struct_array_elements(lv, lv, "view", "baseVolumes", [0])
    assert file_bytes(lv) == before
    assert [p for p in os.listdir(tmp_path) if p.startswith(".mrpy")] == []


def test_export_removes_bases_with_graphics_handles(session, headless_ui, monkeypatch):
    """Export to mrLoadRet-4.5 on a MATLAB-written mrLastView.mat: the bases chosen go."""
    lv = os.path.join(session, "mrLastView.mat")
    write_mcos_last_view(lv)
    monkeypatch.setattr(headless_ui, "select_from_list",
                        lambda title, items, pre=None, **k: headless_ui._record(
                            "select_from_list", title, list(items), list(pre or [])) or [1, 3])
    session_export.save_sform(SFORM, 1, None, None, session_dir=session, groups=["Raw"])
    assert session_export.last_view_base_names(lv) == ["x_left_Flat"]
    assert not [w for w in headless_ui.warnings if "mrLastView" in w]


def test_bases_that_cannot_be_removed_are_reported_before_the_dialog(session, headless_ui,
                                                                     monkeypatch):
    """A mrLastView.mat mrPyTools cannot change (here: read-only) is reported before 'Choose bases
    to remove', with how to remove them by hand; no dialog, nothing written."""
    lv = os.path.join(session, "mrLastView.mat")
    before = file_bytes(lv)
    monkeypatch.setattr(headless_ui, "select_from_list",
                        lambda *a, **k: headless_ui._record("select_from_list") or [1])
    os.chmod(lv, 0o444)
    try:
        session_export.save_sform(SFORM, 1, None, None, session_dir=session, groups=["Raw"])
    finally:
        os.chmod(lv, 0o644)
    assert headless_ui.calls_to("select_from_list") == []
    assert file_bytes(lv) == before
    (w,) = [w for w in headless_ui.warnings if "mrLastView" in w]
    assert w == (f"(saveSform) mrPyTools cannot remove base anatomies from mrLastView.mat ({lv} is "
                 "not writable). If some of its bases (a_anat, b_anat) have another sform than "
                 "the scans now have, remove them by hand: open the session in mrLoadRet, View > "
                 "Remove Many Base Anatomies, then quit it (mrLastView.mat is saved again).")


def test_bases_changed_while_the_dialog_was_open_are_not_removed(session, headless_ui,
                                                                 monkeypatch):
    """The numbers chosen name the bases shown: when another program saved mrLastView.mat
    meanwhile (here base 1 gone), nothing is removed -- base 1 would now be another base."""
    lv = os.path.join(session, "mrLastView.mat")

    def choose(title, items, pre=None, **k):
        session_export.remove_last_view_bases(lv, [1])          # (another program's save)
        return [1]
    monkeypatch.setattr(headless_ui, "select_from_list", choose)
    session_export.save_sform(SFORM, 1, None, None, session_dir=session, groups=["Raw"])
    assert session_export.last_view_base_names(lv) == ["b_anat"]
    (w,) = [w for w in headless_ui.warnings if "mrLastView" in w]
    assert w == ("(saveSform) mrLastView.mat was not changed: its bases changed since they were "
                 "listed (another program saved it?): they are now ['b_anat'], not ['a_anat', "
                 "'b_anat']; nothing was removed")


def test_session_changed_during_the_dialog_is_read_again(session, headless_ui, monkeypatch):
    """Another program saves mrSession.mat while 'Choose groups to export alignment to' is open:
    the session is read again after the dialog (nothing of the export is in memory yet), so the
    export goes on without the Overwrite question and keeps the other program's change."""
    sess = os.path.join(session, "mrSession.mat")
    real = headless_ui.params_dialog

    def dialog(title, info, defaults=None, **k):
        d = matfile.loadmat(sess)
        d["session"].description = "saved by MATLAB meanwhile"
        matfile.savemat(sess, d)
        return real(title, info, defaults, **k)
    monkeypatch.setattr(headless_ui, "params_dialog", dialog)
    assert session_export.save_sform(SFORM, 1, None, VOL2MAG, session_dir=session,
                                     remove_bases=[]) == scan_files(session)
    assert headless_ui.calls_to("ask_question") == []
    assert ("(saveSform) mrSession.mat was changed by another program while the dialog was open: "
            "it was read again") in headless_ui.messages
    d = matfile.loadmat(sess)
    assert d["session"].description == "saved by MATLAB meanwhile"
    np.testing.assert_array_equal(session_scans(session)[0].vol2mag, VOL2MAG)


def test_real_mrlastview_copy(session_dir, tmp_path, headless_ui):
    """The example session's mrLastView.mat (MATLAB's, 219 MB: five bases whose h are graphics
    handles), copied: bases 1 and 4 removed; the result loads with the port's reader, every
    other variable and view field is byte-identical, the handles of the bases left are kept.
    (The copy is deleted at the end.)"""
    import mmap
    import shutil
    from mrpytools.io import matsplice
    from mrpytools.io import session as session_io
    from mrpytools.io.matfile import MatOpaque, _Reader
    src = os.path.join(session_dir, "mrLastView.mat")
    if not os.path.isfile(src):
        pytest.skip("the example session has no mrLastView.mat")
    lv = str(tmp_path / "mrLastView.mat")
    shutil.copyfile(src, lv)
    try:
        names = session_export.last_view_base_names(lv)
        assert len(names) >= 4
        assert session_export.last_view_removal_problem(lv) is None
        left = session_export.remove_last_view_bases(lv, [1, 4], expect_names=names)
        assert left == [n for i, n in enumerate(names) if i not in (0, 3)]
        with open(src, "rb") as fa, open(lv, "rb") as fb:
            a = mmap.mmap(fa.fileno(), 0, access=mmap.ACCESS_READ)
            b = mmap.mmap(fb.fileno(), 0, access=mmap.ACCESS_READ)
            try:
                ra, rb = _Reader(a, "<"), _Reader(b, "<")
                ea, _ta, da, dsa, nba = matsplice._variable(a, ra, "view", src)
                eb, _tb, db, dsb, nbb = matsplice._variable(b, rb, "view", lv)
                assert [e[3] for e in ea] == [e[3] for e in eb]
                for x, y in zip(ea, eb):
                    if x[3] != "view":                    # viewSettings, the subsystem data
                        assert matsplice._same_bytes(a, x[0], x[1], b, y[0], y[1]), x[3]
                oa, ka, ia = matsplice._field_layout(da, dsa, nba, ra, "view", "baseVolumes")
                ob, kb, ib = matsplice._field_layout(db, dsb, nbb, rb, "view", "baseVolumes")
                for j, name in enumerate(oa["fieldnames"]):
                    if name != "baseVolumes":
                        assert matsplice._same_bytes(da, *oa["elements"][0][j], db,
                                                     *ob["elements"][0][j]), name
                for j, i in enumerate((1, 2, 4)):
                    sa, sb = ia["elements"][i], ib["elements"][j]
                    assert matsplice._same_bytes(da, sa[0][0], sa[-1][1], db, sb[0][0],
                                                 sb[-1][1])
                del ra, rb, da, db
            finally:
                a.close()
                b.close()
        view, settings = session_io.load_last_view_file(lv)
        bv = view.baseVolumes
        assert [x.name for x in bv] == left
        assert all(isinstance(x.h, MatOpaque) and x.h.classname.startswith("matlab.graphics.")
                   for x in bv)
        assert float(settings.version) == 2.0
        del view, settings, bv
    finally:
        os.remove(lv)


def test_export_tal_declined_session_save_says_nothing_was_written(session, state, headless_ui,
                                                                    monkeypatch):
    """Another program saves mrSession.mat just before Export Talairach saves it, and
    overwriting it is cancelled: nothing was written (the scans' transforms were in memory only,
    put back; ROIs and bases come later), which the error says."""
    from mrpytools.io.session import SessionChangedError
    state.vol_base.vol2tal = VOL2TAL
    sess = os.path.join(session, "mrSession.mat")
    real = session_export.check_session_file

    def other_program_saves_first(command):
        d = matfile.loadmat(sess)
        d["session"].description = "saved by MATLAB meanwhile"
        matfile.savemat(sess, d)
        return real(command)
    monkeypatch.setattr(session_export, "check_session_file", other_program_saves_first)
    with pytest.raises(SessionChangedError) as e:
        session_export.export_tal_to_mrlr(state, session_dir=session, types=["EPIs_", "ROIs_"],
                                          groups=["Raw"], rois=[])
    assert str(e.value).startswith("'Export Talairach to mrLR4.5' was not done: mrSession.mat was "
                                   "changed by another program")
    assert "Nothing was written (the scans' Talairach transforms were not saved" in str(e.value)
    assert matfile.loadmat(sess)["session"].description == "saved by MATLAB meanwhile"
    for sp in session_scans(session):
        assert sp.get("vol2tal") is None or np.size(sp.get("vol2tal")) == 0
    assert mlr.unsaved_change is None and not mlr.is_open


@pytest.mark.parametrize("code", [2, 4])
def test_export_warns_before_a_sform_code_mrloadret_does_not_use(session, state, headless_ui,
                                                                 code):
    """(not in MATLAB, 2026-12-05) A destination whose sform_code is 2 or 4 (SPM's / FSL's
    aligned-anatomy and MNI frames): that code goes into every scan header, and mrLoadRet places
    a scan with it by the identity matrix (viewGet's scan2mag / scan2tal know only 0, 1 and 3) --
    warned about before anything is written, as code 0 is; a warning, not a refusal: the export
    goes on. Codes 1 and 3: no warning; matlab=True: silent, as MATLAB."""
    files = scan_files(session)
    state.volume_hdr.sform_code = float(code)
    out = session_export.export_mrloadret4(state, session_dir=session, remove_bases=[])
    assert out == files
    want = (f"(saveSform) The destination volume's sform_code is {code}: every scan header gets "
            f"sform_code {code}, and mrLoadRet uses a scan's sform only when its code is 1 "
            f"(scanner anatomy) or 3 (Talairach) -- with code {code} it places the scans by the "
            "identity matrix ('Scan is neither in Magnet space nor in Talairach Space'), not by "
            "this alignment. Export again with a destination whose sform_code is 1 or 3 to keep "
            "the alignment.")
    assert headless_ui.warnings == [want]
    assert want == session_export.SFORM_CODE_UNUSED_WARNING.format(code=code)
    said = [(c.name, c.args[0]) for c in headless_ui.calls if c.name in ("warn", "disp")]
    assert said.index(("warn", want)) < said.index(
        ("disp", "Nifti hdr for scan 1 in Raw group has been modified"))     # before writing
    for f in files:
        h = nifti.read_header(f)
        assert h.sform_code == code
        np.testing.assert_allclose(h.sform44, SFORM.astype(np.float32), atol=1e-5)
    for other, matlab in ((1, False), (3, False), (code, True)):
        headless_ui.calls.clear()
        session_export.save_sform(SFORM, other, None, None, session_dir=session, groups=["Raw"],
                                  remove_bases=[], matlab=matlab)
        assert not [w for w in headless_ui.warnings if "sform_code is" in w], (other, matlab)
        assert nifti.read_header(files[0]).sform_code == other
