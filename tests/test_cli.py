"""Tests for cli.py's check-session -- the report of groups with more auxParams than scans, which
MATLAB's Delete Scan leaves behind (viewSet deleteScan removes scanParams(n), not auxParams(n)),
and of flat bases made with an anatomy header storing pixdim(6:8) other than 1 (MATLAB's File >
Import flat) -- and of fix-base-origin / fix-surface-offset, which write corrected copies."""

import os
import sys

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
    """The example session (read only) has as many auxParams as scans in every group; its exit
    status says whether it found anything else (stimfile links, bases), and nothing changes."""
    stamp = os.stat(os.path.join(session_dir, "mrSession.mat")).st_mtime_ns
    assert cli.check_session(session_dir) == []
    stim, _ = cli.check_stimfiles(session_dir)
    bases = cli.check_base_origins(session_dir)
    assert cli.main(["check-session", session_dir]) == (1 if stim or bases else 0)
    assert os.stat(os.path.join(session_dir, "mrSession.mat")).st_mtime_ns == stamp


# ----------------------------------------------------------------------------------------------
# check-session: stimfile links MATLAB's analyses read wrongly (review of 2026-12-06): a
# concatenation whose runs and stimfiles do not pair, a scan whose several stimfiles differ
# ----------------------------------------------------------------------------------------------
@pytest.fixture
def stim_session(tmp_path, monkeypatch):
    """Raw 1-4 (10 frames, no junk frames), Concatenation 1 of Raw 1-3, Averages 1 of Raw 1-2;
    stimvol files in Etc -- sv1 and sv2 hold the same events (one stimulus sequence), sv3 and sv4
    others -- and Raw k linked to svk (Raw 4 to sv3)."""
    from mrpytools.analysis.average import average_tseries
    from mrpytools.analysis.concat import concat_tseries
    rng = np.random.default_rng(2)
    v = make_session(str(tmp_path), [100 + rng.normal(size=(3, 3, 2, 10)).astype(np.float32)
                                     for _ in range(4)], junk=0, monkeypatch=monkeypatch)
    etc = tmp_path / "Etc"
    etc.mkdir()
    events = {1: [[2.0, 6.0], [4.0]], 2: [[2.0, 6.0], [4.0]], 3: [[3.0, 7.0], [4.0]],
              4: [[3.0, 8.0], [5.0]]}
    for k, (a, b) in events.items():
        matfile.savemat(str(etc / f"sv{k}.mat"), {"stimvol": [np.array(a), np.array(b)],
                                                  "stimNames": ["a", "b"]})
    for s, k in ((1, 1), (2, 2), (3, 3), (4, 3)):
        view_set(v, "stimFileName", f"sv{k}.mat", s, 1)
    view_set(v, "curGroup", 1)
    concat_tseries(v, default_params=True, scan_list=[1, 2, 3])
    view_set(v, "curGroup", 1)
    average_tseries(v, default_params=True, scan_list=[1, 2])
    yield v, tmp_path
    mlr.reset()


def test_check_session_stimfiles_clean(stim_session, capsys):
    """One stimfile per run, an average's stimfiles of one sequence: nothing found; the open
    session stays open (a view of it made and deleted), nothing written."""
    v, root = stim_session
    stamp = os.stat(root / "mrSession.mat").st_mtime_ns
    assert cli.check_stimfiles(str(root)) == ([], [])
    assert mlr.is_open and not mlr.read_only and view_get(v, "nScans", 1) == 4
    assert cli.main(["check-session", str(root)]) == 0
    assert "no stimfile link that MATLAB's analyses read wrongly" in capsys.readouterr().out
    assert os.stat(root / "mrSession.mat").st_mtime_ns == stamp


def test_check_session_reports_a_run_without_a_stimfile_and_a_differing_average(stim_session,
                                                                              capsys):
    """Raw 2 unlinked: the concatenation's run 2 has no stimfile (MATLAB's getStimvol misplaces
    the later runs' events) -- named, with its consequence; Raw 2 linked to sv3: the average's
    stimfiles differ (an analysis takes sv1's events) -- noted, with how, not counted (an average
    may be made for another purpose: the user's decision of 2026-12-06). From a fresh process too
    (the session opened read-only and closed again)."""
    v, root = stim_session
    view_set(v, "stimFileName", "", 2, 1)
    (where, text), = cli.check_stimfiles(str(root))[0]
    assert where == "Concatenation scan 1 (3 runs)"
    assert text.startswith("run 2 (Raw scan 2) has no stimfile. MATLAB's getStimvol takes the "
                           "stimfiles in order: the events of the runs after a missing one go "
                           "into the run before them and the last run gets none, without a "
                           "word: event-related and GLM analyses MATLAB made of this scan are "
                           "wrong."), text
    view_set(v, "stimFileName", "sv3.mat", 2, 1)
    found, notes = cli.check_stimfiles(str(root))
    assert found == [] and notes == [(
        "Averages scan 1, an average of 2 scans",
        "an average of 2 scans with a stimfile each (sv1.mat, sv3.mat), whose events differ "
        "(sv3.mat: condition a: 2 of 2 events at other volumes, by up to 1 volume): an "
        "event-related or GLM analysis of this scan uses sv1.mat's events (MATLAB's getStimvol "
        "without a word, mrPyTools with a warning) -- right if the scans averaged were runs of "
        "one stimulus sequence; otherwise analyse the runs as a concatenation.")]
    stamp = os.stat(root / "mrSession.mat").st_mtime_ns
    mlr.reset()                                                # (a fresh process: none open)
    assert cli.main(["check-session", str(root)]) == 0         # (a note: not counted)
    out = capsys.readouterr().out
    assert "Averages scan 1, an average of 2 scans: an average of 2 scans" in out
    assert "no stimfile link that MATLAB's analyses read wrongly" in out
    assert not mlr.is_open and os.stat(root / "mrSession.mat").st_mtime_ns == stamp


def test_check_session_reports_a_run_linked_to_two_and_a_concatenation_linked_itself(
        stim_session):
    """Raw 3 linked to two stimfiles: the concatenation's run 3 has two (MATLAB's getStimvol
    stops) -- a finding --, and Raw 3 itself has two whose events differ (an analysis takes the
    first's) -- a note; the concatenation linked itself to one stimfile: MATLAB reads it as run
    1's."""
    v, root = stim_session
    view_set(v, "stimFileName", ["sv3.mat", "sv4.mat"], 3, 1)
    found, notes = cli.check_stimfiles(str(root))
    found, notes = dict(found), dict(notes)
    assert found == {"Concatenation scan 1 (3 runs)": (
        "run 3 (Raw scan 3) has 2 (sv3.mat, sv4.mat). A run with several stimfiles stops "
        "MATLAB's getStimvol with an error (pRF (v2) takes one for each scan of a run that is an "
        "average of scans).")}
    assert notes["Raw scan 3"].startswith("linked to 2 stimfiles (sv3.mat, sv4.mat), whose "
                                          "events differ (sv4.mat: condition a: 1 of 2 events at "
                                          "another volume, by up to 1 volume; condition b: 1 of 1 "
                                          "event at another volume, by up to 1 volume)")
    view_set(v, "stimFileName", "sv3.mat", 3, 1)
    gc = int(view_get(v, "groupNum", "Concatenation"))
    view_set(v, "stimFileName", "sv1.mat", 1, gc)
    assert cli.check_stimfiles(str(root))[0] == [(
        "Concatenation scan 1 (3 runs)",
        "linked itself to 1 stimfile (sv1.mat), not its runs. MATLAB's getStimvol reads it as "
        "run 1's: the events within run 1's frames are kept and every later one removed, "
        "without a word: event-related and GLM analyses MATLAB made of this scan are wrong.")]


def test_check_session_notes_a_stimfile_it_cannot_read(stim_session):
    """A linked stimfile that is gone: the scans that read it are noted as not checked (the rest
    checked), not reported as findings."""
    v, root = stim_session
    os.remove(root / "Etc" / "sv2.mat")
    found, notes = cli.check_stimfiles(str(root))
    assert found == []
    assert [w for w, _ in notes] == ["Averages scan 1, an average of 2 scans"]
    assert notes[0][1].startswith("not checked: ")


def test_mgl_stimfiles_compared_trial_by_trial():
    """mgl stimfiles of an average are compared whatever variable an analysis names: the
    trials' volumes, then every parameter's and randVar's values (getTaskParameters)."""
    a = [(np.array([3.0, 9.0, 15.0]), {"parameter.dir": np.array([1.0, 2.0, 1.0])})]
    assert cli._mgl_differences(a, a) == ""
    b = [(np.array([3.0, 10.0, 15.0]), {"parameter.dir": np.array([1.0, 2.0, 1.0])})]
    assert cli._mgl_differences(a, b) == "1 of 3 trials at other volumes, by up to 1 volume"
    c = [(np.array([3.0, 9.0, 15.0]), {"parameter.dir": np.array([2.0, 1.0, 1.0])})]
    assert cli._mgl_differences(a, c) == "other values of dir"
    assert cli._mgl_differences(a, [(np.array([3.0]), {})]) == "1 trials against 3"
    assert cli._mgl_differences(a, a + a) == "2 task phases against 1"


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


# ----------------------------------------------------------------------------------------------
# mrpytools init (gui/initapp.py): the folder is checked before Qt starts
# ----------------------------------------------------------------------------------------------
def test_init_refuses_a_folder_not_laid_out_for_mrinit(tmp_path, capsys, monkeypatch):
    """`mrpytools init` on a folder mrInit cannot make a session of -- none, no Raw/TSeries, no
    NIfTI image it can use there (a '.' in the name is ignored) --: exit status 1, what is wrong
    and the layout expected on stderr, nothing created or changed, and all of it before Qt
    (PySide6 cannot be imported here)."""
    import sys
    from test_mrinit import _write
    monkeypatch.setitem(sys.modules, "PySide6", None)          # (importing it would raise)
    assert cli.main(["init", str(tmp_path / "nope")]) == 1
    err = capsys.readouterr().err
    assert f"there is no folder {tmp_path / 'nope'}" in err and not (tmp_path / "nope").exists()
    assert cli.main(["init", str(tmp_path)]) == 1
    err = capsys.readouterr().err
    assert f"mrpytools init: {tmp_path} has no Raw/TSeries folder" in err
    assert "<session>/Raw/TSeries   one 3-D or 4-D NIfTI file per scan" in err
    assert "<session>/Etc           mgl stimfiles yymmdd_stimNN.mat" in err
    assert err.rstrip().endswith("Nothing was created or changed.")
    assert list(tmp_path.iterdir()) == []
    ts = tmp_path / "Raw" / "TSeries"
    ts.mkdir(parents=True)
    monkeypatch.chdir(tmp_path)                                 # (the default: the current folder)
    assert cli.main(["init"]) == 1
    assert f"there is no NIfTI image in {ts}" in capsys.readouterr().err
    _write(str(ts / "run.01.nii"), (3, 3, 2, 4))
    stamp = os.stat(ts / "run.01.nii").st_mtime_ns
    assert cli.main(["init", str(tmp_path)]) == 1
    assert ("it ignores run.01.nii (a '.' in the name other than the extension's)"
            in capsys.readouterr().err)
    assert sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*")) == \
        ["Raw", os.path.join("Raw", "TSeries"), os.path.join("Raw", "TSeries", "run.01.nii")]
    assert os.stat(ts / "run.01.nii").st_mtime_ns == stamp


def test_init_without_pyside6_says_what_to_install(tmp_path, capsys, monkeypatch):
    """A session folder laid out for mrInit but no PySide6 (the 'gui' extra): what to install,
    exit status 1, nothing created or changed."""
    import sys
    from test_mrinit import _init_session
    monkeypatch.setitem(sys.modules, "PySide6", None)
    root = _init_session(tmp_path / "s", stimfiles=False)
    before = sorted(str(p) for p in tmp_path.rglob("*"))
    assert cli.main(["init", root]) == 1
    err = capsys.readouterr().err
    assert "mrpytools init: the dialogs need PySide6" in err and "pip install -e '.[gui]'" in err
    assert sorted(str(p) for p in tmp_path.rglob("*")) == before


def test_init_last_line_says_what_happened(tmp_path):
    """`mrpytools init`'s last line and exit status, from mrSession.mat before and after
    (gui/initapp.py _summary): saved (the scans counted in the file, the command that opens the
    session -- quoted for the shell when the path needs it), cancelled, nothing saved, the old
    file kept, an error before or after the save."""
    from mrpytools.core.mrinit import mr_init
    from mrpytools.gui import initapp
    from test_mrinit import _init_session
    root = _init_session(tmp_path / "my session", stimfiles=False)
    f = os.path.join(root, "mrSession.mat")
    sp, gp = mr_init(home_dir=root, just_get_params=True, default_params=True)
    before = initapp._stat(f)
    mr_init(sp, gp, home_dir=root, make_readme=False)
    after = initapp._stat(f)
    assert before is None and after is not None
    assert initapp._summary(root, before, after, (sp, gp), None, False) == (
        f"(mrInit) Saved {f} with 3 scan(s) in group Raw. Open the session with: "
        f"mrpytools gui '{root}'", 0)
    assert initapp._summary(root, after, after, (None, None), None, True) == \
        (f"(mrInit) Cancelled: nothing saved in {root}", 1)
    assert initapp._summary(root, None, None, (None, None), None, False) == \
        (f"(mrInit) Nothing saved in {root} (see the messages above)", 1)
    assert initapp._summary(root, after, after, (sp, gp), None, False) == \
        (f"(mrInit) Nothing saved: {f} was kept as it was", 1)
    error = RuntimeError("x")
    assert initapp._summary(root, None, None, None, error, False) == \
        (f"(mrInit) Stopped by an error: nothing saved in {root}", 1)
    assert initapp._summary(root, None, after, None, error, False) == \
        (f"(mrInit) Stopped by an error after saving {f} (see the error above)", 1)
    mr_init(sp, gp, home_dir=root, make_readme=False, overwrite=True)    # (a new file)
    assert initapp._summary(root, after, initapp._stat(f), (sp, gp), None, False)[1] == 0


def test_init_is_a_subcommand(capsys):
    """`mrpytools init [session]` is registered, with its help."""
    with pytest.raises(SystemExit) as e:
        cli.main(["init", "--help"])
    assert e.value.code == 0
    out = capsys.readouterr().out
    assert "usage: mrpytools init [-h] [session]" in out and "Raw/TSeries" in out
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    assert "init" in capsys.readouterr().out


def test_gui_without_mrsession_says_how_to_make_one(tmp_path, capsys, monkeypatch):
    """`mrpytools gui` on a folder without mrSession.mat (refused before Qt starts) names
    `mrpytools init`."""
    import sys
    monkeypatch.setitem(sys.modules, "PySide6", None)
    assert cli.main(["gui", str(tmp_path)]) == 1
    err = capsys.readouterr().err.splitlines()
    assert err == [f"No mrSession.mat in {tmp_path}",
                   f"To create a session from the NIfTI files in "
                   f"{os.path.join(str(tmp_path), 'Raw', 'TSeries')}: mrpytools init {tmp_path}"]


def test_init_refuses_compressed_nifti_files(tmp_path, capsys, monkeypatch):
    """A Raw/TSeries holding x.nii.gz (and no x.nii): mrInit would make a scan of it whose time
    series cannot be read (cbiReadNiftiHeader: no support for zipped NIfTI; io/nifti.py the
    same), so `mrpytools init` says so -- with gunzip -- before Qt starts: exit status 1,
    nothing created or changed. With the decompressed twin beside it the .gz is not listed."""
    import gzip
    import shutil
    import sys
    from test_mrinit import _write
    monkeypatch.setitem(sys.modules, "PySide6", None)
    ts = tmp_path / "Raw" / "TSeries"
    ts.mkdir(parents=True)
    _write(str(ts / "run01.nii"), (3, 3, 2, 4))
    with open(ts / "run01.nii", "rb") as fi, gzip.open(ts / "run02.nii.gz", "wb") as fo:
        shutil.copyfileobj(fi, fo)
    before = sorted((str(p), os.stat(p).st_mtime_ns) for p in tmp_path.rglob("*"))
    assert cli.main(["init", str(tmp_path)]) == 1
    err = capsys.readouterr().err
    assert f"{ts} holds compressed NIfTI files (run02.nii.gz)" in err and "gunzip" in err
    assert "(.nii or .hdr/.img, not" in err and err.rstrip().endswith("Nothing was created or changed.")
    assert sorted((str(p), os.stat(p).st_mtime_ns) for p in tmp_path.rglob("*")) == before
    from mrpytools.gui.initapp import check_layout
    shutil.copyfile(ts / "run01.nii", ts / "run02.nii")          # (gunzip -k: both kept)
    assert check_layout(str(tmp_path)) is None


# ----------------------------------------------------------------------------------------------
# mrpytools init: an error after Yes to 'Overwrite?', Ctrl-C, what main puts back (2026-12-05)
# ----------------------------------------------------------------------------------------------
def test_init_last_line_after_an_error_that_followed_the_move(tmp_path, monkeypatch):
    """Yes to 'Overwrite?' moves mrSession.mat to mrSession.old.mat; when the save then fails
    (a full disk), the session has no mrSession.mat: the last line says so -- not 'nothing
    saved'."""
    from mrpytools.core.mrinit import mr_init
    from mrpytools.gui import initapp
    from mrpytools.io import matfile
    from test_mrinit import _init_session
    root = _init_session(tmp_path / "s", stimfiles=False)
    f = os.path.join(root, "mrSession.mat")
    sp, gp = mr_init(home_dir=root, just_get_params=True, default_params=True)
    mr_init(sp, gp, home_dir=root, make_readme=False)
    before = initapp._stat(f)

    def full_disk(*args, **kwargs):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(matfile, "savemat", full_disk)
    with pytest.raises(OSError) as e:
        mr_init(sp, gp, home_dir=root, make_readme=False, overwrite=True)
    after = initapp._stat(f)
    assert after is None and os.path.isfile(os.path.join(root, "mrSession.old.mat"))
    assert initapp._summary(root, before, after, None, e.value, False) == (
        "(mrInit) Stopped by an error after moving mrSession.mat to mrSession.old.mat: the "
        "session has no mrSession.mat now (see the error above)", 1)
    assert initapp._summary(root, before, before, None, e.value, False) == \
        (f"(mrInit) Stopped by an error: nothing saved in {root}", 1)


def test_init_ctrl_c_ends_the_program_while_mrinit_runs():
    """While mr_init runs, SIGINT has its default action (Ctrl-C in the terminal ends the
    program; Python's handler would only set a flag that nothing reads while a dialog waits);
    the handler before is put back afterwards. Outside the main thread nothing is set."""
    import signal
    import threading
    from mrpytools.gui import initapp
    before = signal.getsignal(signal.SIGINT)
    restore = initapp._sigint_default()
    try:
        assert signal.getsignal(signal.SIGINT) is signal.SIG_DFL
    finally:
        restore()
    assert signal.getsignal(signal.SIGINT) is before
    made = []
    t = threading.Thread(target=lambda: made.append(initapp._sigint_default()))
    t.start()
    t.join()
    made[0]()
    assert signal.getsignal(signal.SIGINT) is before


def _fake_qt(monkeypatch, app_error=None):
    """Stand-ins for what gui/initapp.py main uses of PySide6 -- QApplication, Qt's message
    handler, qVersion -- and for gui/dialogs.py's QtUI (a HeadlessUI): main's control flow in the
    sandbox, which has no Qt (tests/test_gui.py runs main with the real dialogs). Returns the
    handlers installed, in turn, the interfaces made and the handler there before main."""
    import types
    from mrpytools.core.ui import HeadlessUI
    installed, uis, before = [], [], object()
    current = [before]

    class QApplication:
        made = None

        def __init__(self, argv):
            QApplication.made = self

        @staticmethod
        def instance():
            if app_error is not None:
                raise app_error
            return QApplication.made

        def setApplicationName(self, name):  # noqa: N802
            self.name = name

    def install(handler):
        installed.append(handler)
        old, current[0] = current[0], handler
        return old
    pyside = types.ModuleType("PySide6")
    pyside.QtCore = types.SimpleNamespace(qInstallMessageHandler=install, qVersion=lambda: "6.x")
    pyside.QtWidgets = types.SimpleNamespace(QApplication=QApplication)
    monkeypatch.setitem(sys.modules, "PySide6", pyside)

    class QtUI(HeadlessUI):
        def __init__(self, window):
            super().__init__()
            uis.append(self)
    dialogs = types.ModuleType("mrpytools.gui.dialogs")
    dialogs.QtUI = QtUI
    monkeypatch.setitem(sys.modules, "mrpytools.gui.dialogs", dialogs)
    return installed, uis, before


def test_init_main_reports_an_error_and_puts_back_what_it_changed(tmp_path, monkeypatch, capsys):
    """main with mr_init failing: the error reported (QtUI's error dialog), the last line
    '(mrInit) Stopped by an error: nothing saved in <session>', exit status 1; SIGINT's default
    action while mr_init ran, the handler before afterwards; sys.excepthook, threading.excepthook
    and Qt's message handler as they were before main. After Yes to 'Overwrite?' moved the file
    and the save failed: the line says the session has no mrSession.mat now."""
    import signal
    import threading
    from mrpytools.core import mrinit
    from mrpytools.core.ui import reset_logging
    from mrpytools.gui import initapp
    from test_mrinit import _init_session
    installed, uis, before = _fake_qt(monkeypatch)
    root = _init_session(tmp_path / "s", stimfiles=False)
    inside = []

    def failing(home_dir=None, **kwargs):
        inside.append(signal.getsignal(signal.SIGINT))
        raise RuntimeError("disk on fire")
    monkeypatch.setattr(mrinit, "mr_init", failing)
    hooks, sigint = (sys.excepthook, threading.excepthook), signal.getsignal(signal.SIGINT)
    try:
        assert initapp.main([root]) == 1
    finally:
        reset_logging()
    assert capsys.readouterr().out.splitlines()[-1] == \
        f"(mrInit) Stopped by an error: nothing saved in {root}"
    assert [e.text for e in uis[0].errors] == ["(mrInit) RuntimeError: disk on fire"]
    assert inside == [signal.SIG_DFL] and signal.getsignal(signal.SIGINT) is sigint
    assert (sys.excepthook, threading.excepthook) == hooks
    assert len(installed) == 2 and installed[1] is before
    assert sorted(os.listdir(root)) == ["Raw"]

    def moved_then_failed(home_dir=None, **kwargs):
        os.replace(os.path.join(home_dir, "mrSession.mat"),
                   os.path.join(home_dir, "mrSession.old.mat"))
        raise OSError(28, "No space left on device")
    with open(os.path.join(root, "mrSession.mat"), "wb") as fh:
        fh.write(b"the old session")
    monkeypatch.setattr(mrinit, "mr_init", moved_then_failed)
    try:
        assert initapp.main([root]) == 1
    finally:
        reset_logging()
    assert capsys.readouterr().out.splitlines()[-1] == (
        "(mrInit) Stopped by an error after moving mrSession.mat to mrSession.old.mat: the "
        "session has no mrSession.mat now (see the error above)")
    assert [e.text for e in uis[1].errors] == \
        ["(mrInit) OSError: [Errno 28] No space left on device"]
    assert (sys.excepthook, threading.excepthook) == hooks and installed[-1] is before


def test_init_main_puts_the_hooks_back_when_qt_cannot_start(tmp_path, monkeypatch):
    """An error between install_excepthook and mr_init -- here QApplication failing -- still puts
    sys.excepthook and threading.excepthook back (the try starts right after the hooks are
    installed), and no message handler was installed to put back."""
    import threading
    from mrpytools.core.ui import reset_logging
    from mrpytools.gui import initapp
    from test_mrinit import _init_session
    installed, uis, _ = _fake_qt(monkeypatch, app_error=RuntimeError("cannot connect to display"))
    root = _init_session(tmp_path / "s", stimfiles=False)
    hooks = (sys.excepthook, threading.excepthook)
    try:
        with pytest.raises(RuntimeError, match="cannot connect to display"):
            initapp.main([root])
    finally:
        reset_logging()
    assert (sys.excepthook, threading.excepthook) == hooks
    assert installed == [] and uis == []


# ------------------------------------------------- mrpytools set-stimfile (2026-12-05)
# edit/setstimfile.py terminal_main: MATLAB's setStimfile in the terminal (its listing, its
# question answered through input, which these tests replace); tests/test_setstimfile.py has
# the rest (tests/test_setstimfile.py make_session: four scans, three mgl stimfiles in Etc).
def test_set_stimfile_is_a_subcommand(capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["set-stimfile", "--help"])
    assert e.value.code == 0
    out = capsys.readouterr().out
    assert "usage: mrpytools set-stimfile [-h] [session]" in out
    assert "default: the current folder" in " ".join(out.split())     # (wrapped at the width)
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    assert "set-stimfile" in capsys.readouterr().out


def test_set_stimfile_refuses_a_folder_without_mrsession(tmp_path, capsys):
    assert cli.main(["set-stimfile", str(tmp_path)]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert f"mrpytools set-stimfile: {tmp_path} has no mrSession.mat" in captured.err
    assert f"mrpytools init {tmp_path}" in captured.err
    assert cli.main(["set-stimfile", str(tmp_path / "nowhere")]) == 2
    assert f"there is no folder {tmp_path / 'nowhere'}" in capsys.readouterr().err
    assert os.listdir(tmp_path) == []


def test_set_stimfile_in_the_terminal(tmp_path, capsys, monkeypatch):
    """The answers typed in the terminal (input replaced): an array, Enter (asked again), y --
    saved, exit status 0; then q and end of input: nothing saved, exit status 1; the current
    folder by default."""
    from mrpytools.edit.setstimfile import PROMPT
    from test_setstimfile import S1, S2, S3, links, make_session
    root = make_session(tmp_path / "s")
    answers, asked = iter(["[2 1 0 3]", "", "y"]), []
    monkeypatch.setattr("builtins.input", lambda prompt="": asked.append(prompt) or next(answers))
    monkeypatch.chdir(root)
    assert cli.main(["set-stimfile"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert asked == [PROMPT] * 3 and links(root) == [S2, S1, "", S3]
    assert out[:2] == ["1: wedges cw", "   Filename: run01.nii GroupName: Raw"]
    assert "To change the association, make an array that contains the" in out
    assert out[-2:] == ["(setStimfile) Nothing entered. The association shown above is unchanged "
                        "(y saves it, q quits without saving).",
                        "(setStimfile) Saving stimfile association"]
    assert not mlr.is_open
    monkeypatch.setattr("builtins.input", lambda prompt="": "q")
    assert cli.main(["set-stimfile", root]) == 1

    def end_of_input(prompt=""):
        raise EOFError
    monkeypatch.setattr("builtins.input", end_of_input)
    assert cli.main(["set-stimfile", root]) == 1
    assert capsys.readouterr().out.splitlines()[-1] == "(setStimfile) End of input: nothing saved"
    assert links(root) == [S2, S1, "", S3]


def test_set_stimfile_ctrl_c_and_a_changed_session(tmp_path, capsys, monkeypatch):
    """Ctrl-C at the question: exit status 130, nothing saved. mrSession.mat changed by another
    program while the question waited (MATLAB saving it): the save asks whether to overwrite --
    Cancel in the terminal -- so nothing is written, the other program's file stays, exit status
    1 with the reason."""
    from test_setstimfile import links, make_session
    root = make_session(tmp_path / "s")
    session_file = os.path.join(root, "mrSession.mat")

    def interrupt(prompt=""):
        raise KeyboardInterrupt
    monkeypatch.setattr("builtins.input", interrupt)
    assert cli.main(["set-stimfile", root]) == 130
    assert capsys.readouterr().out.splitlines()[-1] == "(setStimfile) Interrupted: nothing saved"
    assert links(root) == ["", "", "", ""]

    def changed_meanwhile(prompt=""):
        d = matfile.loadmat(session_file)
        d["session"].description = "changed by MATLAB"
        matfile.savemat(session_file, {"session": d["session"], "groups": d["groups"]})
        return "y"
    monkeypatch.setattr("builtins.input", changed_meanwhile)
    assert cli.main(["set-stimfile", root]) == 1
    last = capsys.readouterr().out.splitlines()[-1]
    assert last.startswith("(setStimfile) Not saved: ")
    assert matfile.loadmat(session_file)["session"].description == "changed by MATLAB"
    assert links(root) == ["", "", "", ""] and not mlr.is_open


def test_set_stimfile_an_oserror_during_the_save(tmp_path, capsys, monkeypatch):
    """R6: an OSError while mrSession.mat is written (a full disk: half the file written, then
    ENOSPC; a rename refused) -- exit status 1, '(setStimfile) Not saved: <reason> (mrSession.mat
    is unchanged)', no traceback; mrSession.mat as it was, no temporary file left (the save
    writes a temporary file beside it and renames it into place)."""
    import errno
    from mrpytools.io import matfile as M
    from test_setstimfile import links, make_session
    root = make_session(tmp_path / "s")
    session_file = os.path.join(root, "mrSession.mat")
    with open(session_file, "rb") as fh:
        before = fh.read()
    real = M.savemat

    def full_disk(path, variables, *a, **k):
        real(path, variables, *a, **k)
        with open(path, "r+b") as fh:                           # (half of it, then the error)
            fh.truncate(os.path.getsize(path) // 2)
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), path)
    monkeypatch.setattr("builtins.input", lambda prompt="": "y")
    monkeypatch.setattr(M, "savemat", full_disk)
    assert cli.main(["set-stimfile", root]) == 1
    captured = capsys.readouterr()
    last = captured.out.splitlines()[-1]
    assert last.startswith(f"(setStimfile) Not saved: {os.strerror(errno.ENOSPC)}: "
                           f"{os.path.realpath(root)}/.mrpy_")
    assert last.endswith(".mat (mrSession.mat is unchanged)")
    assert "Traceback" not in captured.out + captured.err
    with open(session_file, "rb") as fh:
        assert fh.read() == before
    assert sorted(os.listdir(root)) == ["Etc", "Raw", "Readme.txt", "mrSession.mat"]
    monkeypatch.setattr(M, "savemat", real)

    def no_rename(src, dst):
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), dst)
    monkeypatch.setattr("mrpytools.io.session.os.replace", no_rename)
    assert cli.main(["set-stimfile", root]) == 1
    assert capsys.readouterr().out.splitlines()[-1] == (
        f"(setStimfile) Not saved: {os.strerror(errno.EACCES)}: {os.path.realpath(session_file)} "
        "(mrSession.mat is unchanged)")
    with open(session_file, "rb") as fh:
        assert fh.read() == before
    assert sorted(os.listdir(root)) == ["Etc", "Raw", "Readme.txt", "mrSession.mat"]
    assert links(root) == ["", "", "", ""] and not mlr.is_open


def test_set_stimfile_a_changed_session_explained_for_the_terminal(tmp_path, capsys, monkeypatch):
    """R6: mrSession.mat changed by another program while the question waited: the message says
    what happened and what to do in the terminal -- not the Python advice of
    SessionChangedError ('in memory only', save_session(force=True))."""
    from test_setstimfile import make_session
    root = make_session(tmp_path / "my session")
    session_file = os.path.join(root, "mrSession.mat")

    def changed_meanwhile(prompt=""):
        d = matfile.loadmat(session_file)
        d["session"].description = "changed by MATLAB"
        matfile.savemat(session_file, {"session": d["session"], "groups": d["groups"]})
        return "y"
    monkeypatch.setattr("builtins.input", changed_meanwhile)
    assert cli.main(["set-stimfile", root]) == 1
    out = capsys.readouterr().out
    assert out.splitlines()[-1] == (
        "(setStimfile) Not saved: another program changed mrSession.mat since this command read "
        "it (MATLAB's mrLoadRet saving the session, for example), so nothing was saved and that "
        f"program's changes are kept. Run the command again: mrpytools set-stimfile '{root}'")
    assert "force=True" not in out and "in memory only" not in out
    assert matfile.loadmat(session_file)["session"].description == "changed by MATLAB"
