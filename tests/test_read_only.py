"""The GUI's --read-only (the user's decision of 2026-12-02): nothing is written into the session.

core/mlr.py ``mlr.read_only`` is the session-level truth (the GUI's --read-only sets it, or a
script: ``open_session(folder, read_only=True)``; the session's close clears it, but remembers the
folder, which open_session opens read-only again for the rest of the process -- since
2026-12-07). Above the writers, the registry marks what writes
(plugins/registry.py ``writes_session``: every analysis by default, the commands that add scans or
groups or save mrSession.mat, rules for Spike detection and View/Modify Params & Recompute, the
makeFlat interrogator) and the window refuses those before they run (``read_only_refusal``,
``interrogator_read_only_refusal``: the window's use of them is tested in tests/test_gui.py, on
the Mac). Below, every writer refuses whatever calls it: io/writeguard.py's guard, installed by
core/mlr.py, raises ReadOnlySessionError for the session itself or a path inside its folder, and
nothing is written -- checked here on synthetic sessions in tmp_path by a snapshot of every file
and folder (size and modification time), as tests/conftest.py's data guard does for the example
data. Files outside the session's folder are still written. Scripts and tests that never set the
flag write as before (the rest of the suite)."""

import os
import sys

import numpy as np
import pytest

from mrpytools.core import mlr as M
from mrpytools.core.mlr import (READ_ONLY_WHAT, ReadOnlySessionError, check_writable,
                                close_session, mlr, open_session, read_only_message)
from mrpytools.core.validate import isanalysis
from mrpytools.core.view import view_get, view_set
from mrpytools.io import matfile, nifti, writeguard
from mrpytools.io.matfile import MatStruct
from mrpytools.plugins import registry as R
from mrpytools.plugins.registry import AnalysisType, MenuCommand

# ----------------------------------------------------------------------------------------------
# the classification of the built-in registry entries (plugins/builtin.py; pRFv2 separately)
# ----------------------------------------------------------------------------------------------
#: the entries a read-only session refuses whatever the view shows
WRITERS = {
    "motionComp", "motionCompWithinScan", "motionCompBetweenScans", "sliceTimeCorrect",
    "applyMotionCompTransform", "averageTSeries", "concatTSeries",
    "timeSeriesStats", "corAnal", "eventRelated", "eventRelatedGlm", "glmAnalysis",
    "importGroupMenuItem", "importTSeriesMenuItem",
    "addScanMenuItem", "pasteScanMenuItem", "deleteScanMenuItem", "sformScanMenuItem",
    "scan2BaseMenuItem", "linkStimfileMenuItem", "unlinkStimfileMenuItem", "setStimfile",
}
#: the entries whose writing depends on the view: a rule
RULES = {"recomputeAnalysis": R.recompute_writes_session,
         "plotSpikeDetection": "spike_detection_writes"}


def _tree(root):
    """Every file and folder under ``root``: {relative path: (size, mtime_ns)} (conftest.py's
    data guard)."""
    out = {}
    for dirpath, dirnames, filenames in os.walk(root):
        for name in dirnames + filenames:
            p = os.path.join(dirpath, name)
            st = os.lstat(p)
            out[os.path.relpath(p, root)] = (st.st_size, st.st_mtime_ns)
    st = os.lstat(root)
    out["."] = (st.st_size, st.st_mtime_ns)
    return out


def _install(v, **fields):
    view_set(v, "newAnalysis", isanalysis(MatStruct(groupName="Raw", **fields))[1])


@pytest.fixture
def session(tmp_path, monkeypatch):
    """A synthetic session (two scans) in tmp_path/s, its anatomy loaded as a base, and a folder
    beside it (tmp_path/out) for the files written outside it. The session is made read-only by
    the tests themselves; closed at the end (which clears the flag; conftest forgets the folder
    before the next test)."""
    from _session_factory import make_session
    from mrpytools.io.anat import load_anat
    rng = np.random.default_rng(0)
    root = tmp_path / "s"
    v = make_session(str(root), [rng.normal(100, 5, (4, 5, 3, 8)).astype(np.float32)
                                 for _ in range(2)], monkeypatch=monkeypatch)
    anat = root / "Anatomy"
    anat.mkdir()
    nifti.write_nifti(str(anat / "anat.nii"), rng.normal(100, 5, (8, 10, 6)).astype(np.float32),
                      MatStruct(qform44=np.diag([1.0, 1.0, 1.5, 1.0]), qform_code=1.0,
                                sform44=np.diag([1.0, 1.0, 1.5, 1.0]), sform_code=1.0),
                      "float32")
    load_anat(v, "anat.nii", str(anat))
    roi = MatStruct(name="r1", voxelSize=np.array([[1.0, 1.0, 1.5]]), xform=np.eye(4),
                    coords=np.array([[1.0, 2.0], [1.0, 2.0], [1.0, 1.0], [1.0, 1.0]]),
                    color="red", notes="", sformCode=1.0, vol2mag=np.eye(4), vol2tal=None,
                    viewType="Volume", createdBy="", createdOnBase="anat",
                    createdFromSession="", displayOnBase="anat", subjectID="", branchNum=None)
    view_set(v, "newROI", roi)
    out = tmp_path / "out"
    out.mkdir()
    yield v, root, out
    mlr.read_only = False
    close_session()


# ----------------------------------------------------------------------------------------------
# the flag and the message
# ----------------------------------------------------------------------------------------------
def test_the_flag_sticks_to_the_folder(session):
    """Since 2026-12-07 (mrDispOverlay's window from scripts) read-only sticks to the folder for
    the process: a session closed read-only is opened read-only again -- by open_session, and by
    mr_globals / new_view when they open the current folder's session themselves -- until
    open_session(folder, read_only=False); one closed writable is forgotten."""
    v, root, _ = session
    assert mlr.read_only is False                 # (open_session: writable)
    mlr.read_only = True
    open_session(str(root))                       # (closes it read-only: opened read-only again)
    assert mlr.read_only is True
    close_session()
    assert mlr.read_only is False and not mlr.is_open
    assert M.read_only_folders() == [os.path.realpath(str(root))]
    open_session(str(root))
    assert mlr.read_only is True
    close_session()
    cwd = os.getcwd()
    try:
        os.chdir(str(root))
        M.mr_globals()                            # (the current folder's session, implicitly)
        assert mlr.is_open and mlr.read_only is True
    finally:
        os.chdir(cwd)
    open_session(str(root), read_only=False)      # (writable, and forgotten)
    assert mlr.read_only is False and M.read_only_folders() == []
    close_session()
    open_session(str(root))
    assert mlr.read_only is False
    open_session(str(root), read_only=True)       # (read-only at once, and remembered)
    assert mlr.read_only is True and M.read_only_folders() == [os.path.realpath(str(root))]


def test_an_implicit_open_after_a_read_only_session_is_read_only(session, tmp_path):
    """Once a session closed read-only in the process, mr_globals (new_view, mr_disp_overlay's
    window when no session is open) opens ANY folder read-only, with a warning naming the
    folders: a script that opened one session read-only by path, whose window then closed the
    session, would otherwise open the current folder's -- another session, writable -- at its
    next call (the technical review of docs/mr_disp_overlay.md, 2026-12-08). Before any
    read-only session, an implicit open is writable as always; open_session(...,
    read_only=False) still writes."""
    from _session_factory import make_session
    from mrpytools.core.view import new_view
    v, root, _ = session
    other = tmp_path / "other"
    rng = np.random.default_rng(1)
    make_session(str(other), [rng.normal(100, 5, (2, 2, 2, 4)).astype(np.float32)])
    close_session()
    cwd = os.getcwd()
    warned = []
    try:
        os.chdir(str(other))
        M.mr_globals()                            # (no read-only session yet: writable)
        assert mlr.is_open and mlr.read_only is False
        close_session()
        open_session(str(root), read_only=True)
        close_session()                           # (as the window's mrQuit)
        saved_warn = mlr.warn
        mlr.warn = warned.append
        try:
            w = new_view()                        # (the current folder: 'other')
        finally:
            mlr.warn = saved_warn
        assert w is not None and mlr.home_dir == os.path.abspath(str(other))
        assert mlr.read_only is True
        assert len(warned) == 1 and warned[0].startswith(
            f"(mrGlobals) No session was open: opened the current folder's session, "
            f"{os.path.abspath(str(other))}, read-only") and os.path.realpath(str(root)) in warned[0]
        with pytest.raises(ReadOnlySessionError):
            check_writable(what="x")
        open_session(str(other), read_only=False)
        assert mlr.read_only is False
    finally:
        os.chdir(cwd)


def test_read_only_message():
    assert read_only_message("Correlation analysis") == (
        "Correlation analysis: not run -- the session is open read-only (--read-only), and "
        "it writes into the session. Open the session without --read-only to run it.")
    assert READ_ONLY_WHAT in read_only_message("X")
    assert "and it saves" in read_only_message("X", "it saves")


def test_the_prf_driver_and_the_window_say_the_same():
    """pRF's own refusal (its driver's second line, analysis/prf/driver.py) has the text the
    window shows for the registration (read_only_refusal), and window_read_only follows the
    session's flag."""
    from mrpytools.analysis.prf import driver as D
    from mrpytools.analysis.prf import stimulus as S
    from mrpytools.plugins import pRFv2
    pRFv2.register()
    assert D.READ_ONLY_MESSAGE == read_only_message(R.menu_entry("pRF").title)
    assert not S.window_read_only()
    mlr.read_only = True
    try:
        assert S.window_read_only() and S.window_read_only(object())
        assert R.read_only_refusal("pRF") == D.READ_ONLY_MESSAGE
    finally:
        mlr.read_only = False


# ----------------------------------------------------------------------------------------------
# the registry
# ----------------------------------------------------------------------------------------------
def test_every_analysis_writes():
    """An AnalysisType writes into the session by default (its install saves its file): every
    built-in one, and pRF (v2) -- a read-only session refuses each."""
    from mrpytools.plugins import pRFv2
    pRFv2.register()
    analyses = R.analysis_types()
    assert {a.name for a in analyses} >= {"timeSeriesStats", "corAnal", "eventRelated",
                                          "eventRelatedGlm", "glmAnalysis", "pRF"}
    for a in analyses:
        assert a.writes_session is True and R.entry_writes_session(a), a.name
    a = AnalysisType(name="x", type="xAnal", label="X", run=lambda v: None)
    assert a.writes_session is True and a.recompute_writes_session is True
    assert MenuCommand(name="y", label="Y", run=lambda v: None).writes_session is False


def test_the_builtin_commands_are_classified():
    """The built-in entries that write -- statically, or by a rule -- are exactly these; every
    other item stays usable in a read-only window (it reads, installs in memory, or writes a
    file the user chooses: io/writeguard.py refuses one inside the session's folder)."""
    from mrpytools.plugins import builtin
    entries = {e.name: e for e in list(R.analysis_types()) + list(R.commands())}
    static = {n for n, e in entries.items() if e.writes_session is True}
    ruled = {n: e.writes_session for n, e in entries.items()
             if not isinstance(e.writes_session, bool)}
    # (his Mac runs the suite in one process: a plugin an earlier test file imported has added
    # its own entries -- pRFv2's analysis 'pRF', which writes the session -- as test_plugins
    # allows edit/combinebase.py's registration)
    if "pRF" in entries:
        assert entries["pRF"].writes_session is True
        static.discard("pRF")
    assert static == WRITERS
    assert set(ruled) == set(RULES)
    assert ruled["recomputeAnalysis"] is R.recompute_writes_session
    assert ruled["plotSpikeDetection"] is builtin.spike_detection_writes
    kept = set(entries) - static - set(ruled)
    assert {"transformOverlaysMenuItem", "transformRoiMenuItem", "importOverlayMenuItem",
            "importFlatMenuItem", "importSurfaceMenuItem", "importFreeSurferMenuItem",
            "useCurrentScanMenuItem", "mlrExportSurface", "mlrExportForAnalysis",
            "exportOverlayMenuItem", "exportROIMenuItem", "exportImageMenuItem",
            "copyScanMenuItem", "editStimfileMenuItem", "scanViewInMlrVolMenuItem",
            "dicomInfoMenuItem", "infoScanMenuItem", "selectPluginMenuItem",
            "loadFromVolumeDirectoryROIMenuItem", "importROIMenuItem",
            "plotMeanTseriesCurrentCurrent", "flatViewerMenuItem", "viewIn3DMenuItem",
            "calcDistMenuItemSeg", "plotsDisplayEPIImages"} <= kept
    assert R.check_registry() == []


def test_the_mlranatomy_items_write_nothing():
    from mrpytools.plugins.registry import load_plugins
    (anat,) = load_plugins(["mlrAnatomy"])
    anat.register()
    for name in ("mlrAnatomyMakePlaneBase", "mlrAnatomyImportFreesurferLabel"):
        assert R.entry_writes_session(name) is False, name


def test_writes_session_values_and_rules():
    with pytest.raises(TypeError, match="writes_session"):
        MenuCommand(name="a", label="A", run=lambda v: None, writes_session=None)
    with pytest.raises(TypeError, match="writes_session"):
        MenuCommand(name="a", label="A", run=lambda v: None, writes_session=1)
    with pytest.raises(TypeError):
        MenuCommand(name="a", label="A", run=lambda v: None, writes_session="not a reference")
    with pytest.raises(TypeError, match="recompute_writes_session"):
        AnalysisType(name="x", type="xAnal", label="X", run=lambda v: None,
                     recompute_writes_session=1)
    ok = MenuCommand(name="a", label="A", run=lambda v: None,
                     writes_session="mrpytools.plugins.builtin:spike_detection_writes")
    assert not isinstance(ok.writes_session, bool)
    R.register_command(MenuCommand(name="ruleYes", label="Rule yes", menu="/Plots",
                                   run=lambda v: None, writes_session=lambda v: v == "w"))
    R.register_command(MenuCommand(name="ruleBroken", label="Rule broken", menu="/Plots",
                                   run=lambda v: None, writes_session=lambda v: 1 / 0))
    assert R.entry_writes_session("ruleYes", "w") and not R.entry_writes_session("ruleYes", "r")
    assert R.entry_writes_session("ruleBroken", "w")      # a failing rule: refused (safe side)
    assert R.entry_writes_session("nothing") is False
    assert R.check_registry() == []


def test_read_only_refusal():
    """None while the session is writable; in a read-only one the message for a writer -- its
    title -- and None for an item that writes nothing."""
    assert R.read_only_refusal("corAnal") is None
    mlr.read_only = True
    try:
        assert R.read_only_refusal("corAnal") == read_only_message("Correlation analysis")
        assert R.read_only_refusal("averageTSeries") == read_only_message("Average time series")
        assert R.read_only_refusal(R.menu_entry("glmAnalysis")) == \
            read_only_message("GLM analysis (v2)")
        for name in WRITERS:
            assert R.read_only_refusal(name) == read_only_message(R.menu_entry(name).title)
        assert R.read_only_refusal("plotMeanTseriesCurrentCurrent") is None
        assert R.read_only_refusal("exportOverlayMenuItem") is None
        assert R.read_only_refusal("noSuchItem") is None
    finally:
        mlr.read_only = False


def test_the_makeflat_interrogator_writes():
    """makeFlat writes a flat patch beside the surfaces and installs it: a read-only session
    refuses its click, saying so; the plotting interrogators run."""
    assert R.interrogator_writes_session("makeFlat") and R.interrogator_writes_session(" makeFlat")
    assert R.INTERROGATORS.options["makeFlat"] == {"background": True}        # (unchanged)
    for name in R.interrogator_names():
        if name != "makeFlat":
            assert not R.interrogator_writes_session(name), name
    assert R.interrogator_read_only_refusal("makeFlat") is None
    mlr.read_only = True
    try:
        text = R.interrogator_read_only_refusal("makeFlat")
        assert text == read_only_message("makeFlat", "it writes a flat patch into the "
                                                     "surfaces' folder and installs it as a base")
        assert R.interrogator_read_only_refusal("corAnalPlot") is None
        assert R.interrogator_read_only_refusal("noSuchOne") is None
    finally:
        mlr.read_only = False


def test_register_interrogator_writes_session_and_the_snapshot():
    before = R.snapshot()
    R.register_interrogator("writerPlot", lambda *a, **k: None, writes_session=True)
    assert R.interrogator_writes_session("writerPlot")
    assert "writerPlot" not in R.INTERROGATORS.options
    with pytest.raises(TypeError, match="writes_session"):
        R.register_interrogator("badPlot", lambda *a, **k: None, writes_session=" ")
    R.register_interrogator("writerPlot", lambda *a, **k: None, replace=True)   # again: no flag
    assert not R.interrogator_writes_session("writerPlot")
    R.register_interrogator("writerPlot", lambda *a, **k: None, replace=True,
                            writes_session="it writes")
    R.restore(before)
    assert not R.interrogator_writes_session("writerPlot") and R.snapshot() == before


def test_the_spike_detection_rule(session):
    """Spike detection writes when the current scan has no stored spike information (it
    computes and saves it), not when it only shows a stored one; mlrSpikeDetector itself refuses
    to compute in a read-only session (the figure's Recompute button), before its dialog."""
    from mrpytools.plot import spikes as SP
    from mrpytools.plugins.builtin import spike_detection_writes
    v, root, _ = session
    assert spike_detection_writes(v) and spike_detection_writes(None)
    info = MatStruct(criterion=4.0, currentCriterion=4.0, n=0.0)
    view_set(v, "spikeInfo", info, 1, 1)
    assert not spike_detection_writes(v)
    view_set(v, "curScan", 2)
    assert spike_detection_writes(v)
    mlr.read_only = True
    asked, said = [], []
    mlr.ui.params_dialog = lambda *a, **k: asked.append(a[0])
    mlr.warn = said.append                   # (the fixture's make_session silenced mlr.warn)
    before = _tree(root)
    assert SP.mlr_spike_detector(v, 2, 1, dispfigs=False) is None
    assert SP.mlr_spike_detector(v, 1, 1, dispfigs=False, recompute=True) is None
    assert asked == [] and said == [read_only_message("Spike detection")] * 2
    stored = SP.mlr_spike_detector(v, 1, 1, dispfigs=False)        # a stored one: shown
    assert stored is not None and float(stored.criterion) == 4.0
    assert _tree(root) == before


def test_the_recompute_rule(session):
    """View/Modify Params & Recompute is refused before it runs only for a registration that
    recomputes and saves without the job runner (none of the built-ins): a background one --
    corAnal, GLM_v2 (which takes over eventRelated's and eventRelatedGlm's) -- runs, its dialogs
    show the parameters and only the recompute after OK is refused (recompute_analysis:
    test_recompute_shows_the_parameters_and_refuses_the_recompute); pRF's only shows the
    parameters; nothing to recompute: no write (the command says so)."""
    from mrpytools.plugins import pRFv2
    pRFv2.register()
    v, _, _ = session
    assert R.recompute_writes_session(v) is False                  # no analysis
    assert R.recompute_writes_session(None) is True
    _install(v, name="ca", type="corAnal", guiFunction="corAnalGUI")
    assert R.recompute_writes_session(v) is False                  # (background: shown)
    _install(v, name="glmc", type="glmcAnal", guiFunction="eventRelatedGlmGUI")
    assert R.recompute_writes_session(v) is False                  # (GLM_v2 takes it over)
    _install(v, name="ts", type="timeSeriesStats", guiFunction="timeSeriesStatsGUI")
    assert R.recompute_writes_session(v) is False                  # (not recomputable)
    _install(v, name="prf", type="pRFAnal", guiFunction="pRFGUI")
    assert R.recompute_writes_session(v) is False                  # (shows its parameters)
    ran = []
    R.register_analysis(AnalysisType(name="slowAnal", type="slowAnal", label="Slow",
                                     title="Slow analysis", gui_function="slowGUI",
                                     run=lambda v, **k: ran.append("run")))   # (no runner)
    _install(v, name="slow", type="slowAnal", guiFunction="slowGUI")
    assert R.recompute_writes_session(v) is True                   # refused before its dialog
    mlr.read_only = True
    assert R.read_only_refusal("recomputeAnalysis", v) == \
        read_only_message("View/Modify Params & Recompute")
    with pytest.raises(ReadOnlySessionError, match="nothing was shown, computed or saved"):
        R.recompute_analysis(v)
    assert ran == []
    _install(v, name="ca2", type="corAnal", guiFunction="corAnalGUI")
    assert R.read_only_refusal("recomputeAnalysis", v) is None


# ----------------------------------------------------------------------------------------------
# the guard
# ----------------------------------------------------------------------------------------------
def test_inside(tmp_path):
    s = tmp_path / "ses"
    (s / "Raw").mkdir(parents=True)
    (tmp_path / "ses2").mkdir()
    (tmp_path / "elsewhere").mkdir()
    assert writeguard.inside(s, s) and writeguard.inside(s / "Raw" / "x.nii", s)
    assert writeguard.inside(str(s / "new" / "deeper" / "y.mat"), str(s))     # (not there yet)
    assert writeguard.inside(str(s / "Raw" / ".." / "z.mat"), s)
    assert not writeguard.inside(tmp_path / "ses2" / "x.mat", s)             # (a prefix only)
    assert not writeguard.inside(tmp_path / "x.mat", s)
    # through links: the session reached by a link, a link in the session pointing outside
    link = tmp_path / "link"
    os.symlink(s, link)
    assert writeguard.inside(link / "Raw" / "a.mat", s) and writeguard.inside(s / "a", link)
    os.symlink(tmp_path / "elsewhere", s / "out")
    assert writeguard.inside(s / "out" / "b.mat", s)                         # (as written)
    assert writeguard.inside(tmp_path / "elsewhere" / "b.mat", s) is False
    assert writeguard.inside(None, s) is False and writeguard.inside("", s) is False
    if sys.platform == "darwin":
        assert writeguard.inside(str(s).upper() + "/x.mat", s)


def test_inside_by_the_file_system(tmp_path, monkeypatch):
    """Beyond the strings, inside() compares the folder's identity (os.stat's device and inode)
    with the path's and each existing folder above it, and searches the folder for another name
    of a file with several hard links: another name of the session's folder that symbolic links
    do not explain -- macOS's /System/Volumes/Data/... firmlink of /Users, a name in another
    Unicode normalization -- and a hard link to a session file are inside."""
    import unicodedata
    s = tmp_path / "ses"
    (s / "Raw").mkdir(parents=True)
    (s / "Raw" / "f.mat").write_bytes(b"x")
    out = tmp_path / "out"
    out.mkdir()
    # a hard link outside the session to a file inside it; one whose other name is outside too;
    # a plain file outside
    os.link(s / "Raw" / "f.mat", out / "hard.mat")
    (out / "mine.mat").write_bytes(b"y")
    os.link(out / "mine.mat", out / "mine2.mat")
    assert writeguard.inside(out / "hard.mat", s)
    assert not writeguard.inside(out / "mine.mat", s) and not writeguard.inside(out / "mine2.mat", s)
    assert not writeguard.inside(out / "new.mat", s)
    # an alias of the folder that the strings miss -- realpath does not resolve a firmlink: a
    # symbolic link stands in for one, with realpath made blind to it
    os.symlink(s, tmp_path / "alias")
    monkeypatch.setattr(os.path, "realpath", os.path.abspath)
    assert writeguard.inside(tmp_path / "alias" / "Raw" / "new" / "deeper.mat", s)   # (not there)
    assert writeguard.inside(tmp_path / "alias", s)
    assert not writeguard.inside(tmp_path / "out" / "z.mat", s)
    monkeypatch.undo()
    # a search with more entries than MAX_LINK_SEARCH takes the file as inside (the safe side)
    monkeypatch.setattr(writeguard, "MAX_LINK_SEARCH", 1)
    assert writeguard.inside(out / "mine.mat", s)
    monkeypatch.undo()
    # the names in NFD and NFC are one on macOS's disks: compared normalized there
    nfc, nfd = unicodedata.normalize("NFC", "séance"), unicodedata.normalize("NFD", "séance")
    assert nfc != nfd
    if sys.platform == "darwin":
        assert writeguard._norm("/a/" + nfc) == writeguard._norm("/a/" + nfd)
        assert writeguard.inside(str(tmp_path / nfd / "x.mat"), str(tmp_path / nfc))


def test_the_guard_refuses_only_a_read_only_session(session):
    v, root, out = session
    assert writeguard.installed() is M._read_only_guard
    writeguard.check_write(None)                                    # (writable: nothing)
    writeguard.check_write(root / "x.mat")
    writeguard.check_write(out / "x.mat", anywhere=True)
    mlr.read_only = True
    with pytest.raises(ReadOnlySessionError, match="nothing is written into it") as e:
        writeguard.check_write(None, what="Thing")
    assert e.value.path is None and str(e.value).startswith("Thing: not written")
    assert e.value.declined and e.value.summary == str(e.value)
    assert not isinstance(e.value, OSError)
    with pytest.raises(ReadOnlySessionError, match="is in its folder") as e:
        check_writable(root / "Raw" / "y.mat")
    assert str(e.value).startswith("y.mat: not written") and e.value.path == root / "Raw" / "y.mat"
    check_writable(out / "z.mat", what="Outside")                  # (outside: nothing)
    # anywhere: the session's data outside its folder (makeFlat's patch, the FreeSurfer files)
    with pytest.raises(ReadOnlySessionError, match="also outside its folder") as e:
        check_writable(out / "patch.off", what="makeFlat: patch.off", anywhere=True)
    assert str(e.value).startswith("makeFlat: patch.off: not written") and str(out) in str(e.value)
    with pytest.raises(ReadOnlySessionError, match="is in its folder"):
        writeguard.check_write(root / "Etc" / "a.off", anywhere=True)
    home = mlr.home_dir
    mlr.home_dir = None                                             # (no folder to protect)
    try:
        check_writable(root / "a.mat", what="Somewhere")
        with pytest.raises(ReadOnlySessionError):
            check_writable(what="The session")
        with pytest.raises(ReadOnlySessionError, match="also outside"):
            check_writable(root / "a.mat", anywhere=True)
    finally:
        mlr.home_dir = home


def test_what_is_keyword_only():
    """check_write and check_writable take the path first and ``what`` by keyword only (they
    had opposite orders: a name passed where the path goes would have been compared as a
    path)."""
    with pytest.raises(TypeError):
        writeguard.check_write(None, "Thing")
    with pytest.raises(TypeError):
        check_writable("Thing", "/a/path")


def test_a_refusal_is_reported_as_a_warning(headless_ui):
    """report_error shows ReadOnlySessionError as a warning (the status bar and the log), not as
    an error dialog: the user chose read-only."""
    from mrpytools.core.ui import report_error
    text = report_error(ReadOnlySessionError("X: not written -- ..."), title="Save")
    assert text == "X: not written -- ..." and headless_ui.warnings[-1] == text
    assert headless_ui.errors == []


# ----------------------------------------------------------------------------------------------
# the safety net: each writer, called in a read-only session, raises and writes nothing
# ----------------------------------------------------------------------------------------------
def test_the_session_writers_refuse_and_write_nothing(session):
    from mrpytools.edit import filesave as FS
    from mrpytools.io import session as SIO
    from mrpytools.roi import ops as ROPS
    v, root, out = session
    _install(v, name="ca", type="corAnal", guiFunction="corAnalGUI",
             overlays=None, params=MatStruct(groupName="Raw"))
    analysis = view_get(v, "analysis")
    mlr.read_only = True
    before = _tree(root)
    questions = []
    mlr.ui.ask_question = lambda *a, **k: questions.append(a) or "Overwrite"
    for call in (lambda: M.save_session(),
                 lambda: M.save_session(force=True),
                 lambda: FS.save_analysis(v, confirm=True),
                 lambda: FS.save_all_analyses(v),
                 lambda: FS.save_base(v),
                 lambda: FS.save_base(v, save_as=str(root / "Anatomy" / "copy.nii")),
                 lambda: ROPS.save_roi(v, 1, confirm=False),
                 lambda: ROPS.save_roi(v, 1, path=str(root / "ROIs2")),
                 lambda: SIO.save_session(str(root), mlr.session, mlr.groups),
                 lambda: SIO.PendingSessionFile(str(root), mlr.session, mlr.groups),
                 lambda: SIO.keep_overwritten_copy(str(root)),
                 lambda: SIO.save_analysis_file(analysis, home_dir=str(root)),
                 lambda: SIO.save_roi_file(view_get(v, "roi", 1), str(root / "ROIs")),
                 lambda: SIO.save_base_sidecar(view_get(v, "base"), str(root / "Anatomy" / "b.nii")),
                 lambda: SIO.save_last_view(str(root), MatStruct(viewType="Volume"))):
        with pytest.raises(ReadOnlySessionError):
            call()
    with pytest.raises(ReadOnlySessionError, match="^Average time series: not run"):
        M.check_session_file("Average time series")
    assert questions == [] and mlr.unsaved_change is None
    assert _tree(root) == before


def test_new_scans_groups_and_their_folders_are_refused(session):
    from mrpytools.edit import scans as ES
    from mrpytools.io import tseries as TS
    v, root, out = session
    n_scans, n_groups = view_get(v, "nScans"), len(mlr.groups)
    data = np.zeros((4, 5, 3, 8), np.float32)
    ext = out / "ext.nii"
    nifti.write_nifti(str(ext), data, None, "float32")
    mlr.read_only = True
    before = _tree(root)
    for call in (lambda: TS.save_new_tseries(v, data),
                 lambda: TS.save_new_tseries(v, str(ext)),
                 lambda: TS.save_new_tseries_file(v, str(ext)),
                 lambda: TS.append_tseries(v, data, 1, view_get(v, "scanParams", 1)),
                 lambda: TS.copy_nifti_file(str(ext), str(root / "Raw" / "TSeries" / "c.nii")),
                 lambda: TS.link_file(str(ext), str(root / "Raw" / "TSeries" / "l.nii")),
                 lambda: TS.move_file(str(ext), str(root / "Raw" / "TSeries" / "m.nii")),
                 lambda: TS.move_file(str(root / "Raw" / "TSeries" / "run01.nii"),
                                      str(out / "moved.nii")),
                 lambda: view_set(v, "newGroup", "Averages"),
                 lambda: view_set(v, "renameGroup", "Renamed"),
                 lambda: ES.add_scan(v, str(ext))):
        with pytest.raises(ReadOnlySessionError):
            call()
    assert view_get(v, "nScans") == n_scans and len(mlr.groups) == n_groups
    assert view_get(v, "groupNames") == ["Raw"]
    assert _tree(root) == before and ext.is_file()


def test_the_generic_writers_refuse_inside_the_session_only(session):
    """savemat, the NIfTI and TIFF writers, the MAT splicer, mlrImageSave, mlrExportOFF,
    mrReadme and mrSliceExport refuse a path inside the read-only session's folder -- before
    anything, a temporary file or folder included -- and write one outside it."""
    from mrpytools.core.mrinit import mr_readme
    from mrpytools.edit.exports import mr_slice_export
    from mrpytools.io import matsplice, mlrimage, surfexport, tiff
    v, root, out = session
    src = out / "src.mat"
    matfile.savemat(str(src), {"myscreen": MatStruct(volnum=1.0), "view": MatStruct(
        baseVolumes=None)})
    img = np.zeros((4, 4, 3), np.uint8)
    off = MatStruct(vtcs=np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]]),
                    tris=np.array([[1.0, 2, 3]]))
    mlr.read_only = True
    before = _tree(root)
    inside = root / "Etc"
    for call in (lambda: matfile.savemat(str(inside / "a.mat"), {"x": 1.0}),
                 lambda: matfile.savemat(str(root / "a.mat"), {"x": 1.0}, atomic=False),
                 lambda: nifti.write_nifti(str(root / "Anatomy" / "w.nii"), np.zeros((2, 2, 2))),
                 lambda: nifti.write_header(MatStruct(), str(root / "Anatomy" / "anat.nii")),
                 lambda: nifti.NiftiFrameWriter(str(root / "f.nii"), (2, 2, 2, 2)),
                 lambda: tiff.write_tiff(str(root / "Images" / "i.tif"), img),
                 lambda: matsplice.replace_struct_fields(str(src), str(inside / "s.mat"),
                                                         "myscreen", {"volnum": 2.0}),
                 lambda: matsplice.remove_struct_array_elements(str(src), str(inside / "r.mat"),
                                                                "view", "baseVolumes", [0]),
                 lambda: mlrimage.image_save(str(root / "Anatomy" / "m.nii"), np.zeros((2, 2, 2)),
                                             None),
                 lambda: surfexport.mlr_export_off(str(root / "surf.obj"), off),
                 lambda: mr_readme(mlr.session, mlr.groups, str(root)),
                 lambda: mr_slice_export(v, fname=str(root / "Images" / "montage.tif"),
                                         show=False)):
        with pytest.raises(ReadOnlySessionError):
            call()
    assert _tree(root) == before
    # outside the session's folder they write
    matfile.savemat(str(out / "a.mat"), {"x": 1.0})
    nifti.write_nifti(str(out / "w.nii"), np.zeros((2, 2, 2)))
    tiff.write_tiff(str(out / "i.tif"), img)
    matsplice.replace_struct_fields(str(src), str(out / "s.mat"), "myscreen", {"volnum": 2.0})
    assert surfexport.mlr_export_off(str(out / "surf.obj"), off) == str(out / "surf.obj")
    for name in ("a.mat", "w.nii", "i.tif", "s.mat", "surf.obj"):
        assert (out / name).is_file(), name
    assert _tree(root) == before


def test_files_the_user_names_outside_the_session_are_written(session):
    """In a read-only session the commands that write a file the user chooses -- Save As...,
    an ROI saved elsewhere -- still write it there."""
    from mrpytools.edit import filesave as FS
    from mrpytools.roi import ops as ROPS
    v, root, out = session
    mlr.read_only = True
    before = _tree(root)
    path = FS.save_base(v, confirm=False, save_as=str(out / "anatcopy.nii"))
    assert path == str(out / "anatcopy.nii") and (out / "anatcopy.mat").is_file()
    assert ROPS.save_roi(v, 1, confirm=False, path=str(out)) == str(out / "r1.mat")
    assert _tree(root) == before


def test_the_freesurfer_conversion_is_refused(session, tmp_path):
    """Import FreeSurfer subject's conversion writes the subject's surfRelax folder (the user's
    data, outside the session): a read-only session refuses it, as makeFlat's patch."""
    from mrpytools.io.freesurfer import mlr_import_freesurfer
    subject = tmp_path / "subj"
    (subject / "surf").mkdir(parents=True)
    (subject / "mri").mkdir()
    mlr.read_only = True
    with pytest.raises(ReadOnlySessionError, match="^Import FreeSurfer subject: not run"):
        mlr_import_freesurfer(str(subject), default_params=True)
    assert sorted(os.listdir(subject)) == ["mri", "surf"]


def test_a_writable_session_writes_as_before(session):
    """The flag off (scripts, tests, the GUI without --read-only): the same writers write."""
    from mrpytools.edit import filesave as FS
    from mrpytools.roi import ops as ROPS
    v, root, out = session
    assert not mlr.read_only
    assert M.save_session().endswith("mrSession.mat")
    assert ROPS.save_roi(v, 1, confirm=False) == str(root / "ROIs" / "r1.mat")
    saved = FS.save_base(v, confirm=False)                  # (the niftiFileExtension: .img)
    assert os.path.splitext(saved)[0] == str(root / "Anatomy" / "anat") and os.path.isfile(saved)
    view_set(v, "newGroup", "Averages")
    assert (root / "Averages" / "TSeries").is_dir()
    matfile.savemat(str(root / "a.mat"), {"x": 1.0})
    assert (root / "a.mat").is_file()


# ----------------------------------------------------------------------------------------------
# the review's findings of 2026-12-02 (each: what the read-only session refuses now)
# ----------------------------------------------------------------------------------------------
def test_the_cli_says_what_read_only_does(monkeypatch):
    """`mrpytools gui --read-only` documents the flag as `python -m mrpytools.gui --read-only`
    does (it said 'do not save mrLastView.mat on quit')."""
    import argparse
    from mrpytools import cli
    from mrpytools.gui import app as gui_app
    helps = {}
    real = argparse._ActionsContainer.add_argument

    def spy(self, *args, **kw):
        if "--read-only" in args:
            helps[getattr(self, "prog", None)] = kw.get("help")
        return real(self, *args, **kw)
    monkeypatch.setattr(argparse._ActionsContainer, "add_argument", spy)
    for argv, call in ((["--help"], gui_app.main), (["gui", "--help"], cli.main)):
        with pytest.raises(SystemExit):
            call(argv)
    assert helps["mrpytools gui"] == helps["python -m mrpytools.gui"]
    assert helps["mrpytools gui"].startswith("write nothing into the session")


def test_import_freesurfer_label_makes_no_folder_in_the_session(session):
    """mlrImportFreesurferLabel's saveDir inside a read-only session is refused before the folder
    is made (it made an empty one, then the save was refused); outside it is written."""
    from mrpytools.roi.fslabel import _save_rois
    v, root, out = session
    roi = view_get(v, "roi", 1)
    mlr.read_only = True
    before = _tree(root)
    with pytest.raises(ReadOnlySessionError, match="saveDir"):
        _save_rois(str(root / "ROIs" / "fs"), [roi])
    assert _tree(root) == before
    _save_rois(str(out / "fs"), [roi])
    assert (out / "fs" / "r1.mat").is_file()


def test_save_stim_image_refuses_a_stimfile_of_the_session(session):
    """pRF's saveStimImage (write_stim_image: a temporary file beside the stimfile, renamed onto
    it) refuses a stimfile inside a read-only session's folder: as written, through a link in
    the session to a file elsewhere, and through a link elsewhere to a file in the session --
    nothing written, no temporary file either."""
    from mrpytools.analysis.prf.stimulus import write_stim_image
    v, root, out = session
    etc = root / "Etc"
    etc.mkdir(exist_ok=True)
    matfile.savemat(str(etc / "stim.mat"), {"myscreen": MatStruct(volnum=1.0)})
    matfile.savemat(str(out / "outside.mat"), {"myscreen": MatStruct(volnum=1.0)})
    os.symlink(out / "outside.mat", etc / "linked.mat")
    os.symlink(etc / "stim.mat", out / "toin.mat")
    stim = np.zeros((2, 2, 3))
    mlr.read_only = True
    before, before_out = _tree(root), _tree(out)
    for p in (etc / "stim.mat", etc / "linked.mat", out / "toin.mat"):
        with pytest.raises(ReadOnlySessionError, match="^saveStimImage: "):
            write_stim_image(str(p), stim)
    assert _tree(root) == before and _tree(out) == before_out
    assert write_stim_image(str(out / "outside.mat"), stim) == str(out / "outside.mat")
    assert "pRFStimImage" in matfile.loadmat(str(out / "outside.mat"))


def test_makeflat_writes_no_patch_wherever_it_goes(session):
    """makeFlat's writePatchOFF goes into the subject's surfRelax folder, outside the session:
    a read-only session refuses it all the same (check_write ``anywhere``), before anything is
    written."""
    from mrpytools.analysis.makeflat import write_patch_off
    v, root, out = session
    params = MatStruct(path=str(out), flatFileName="s_left_Flat.off",
                       innerCoordsFileName="s_left_WM.off")
    mlr.read_only = True
    with pytest.raises(ReadOnlySessionError, match="^makeFlat: the flat patch s_left_Flat.off: "
                                                   "not written .* also outside its folder"):
        write_patch_off(MatStruct(), params)
    assert os.listdir(out) == []


def test_the_freesurfer_writers_refuse_wherever_they_write(session):
    """Import FreeSurfer subject's writers (freeSurfer2off / writeOFF's OFF files, saveVFF,
    mri_convert's NIfTI) each refuse while the session is read-only, wherever the file goes --
    not only through mlr_import_freesurfer's check at its top; writable, they write."""
    from mrpytools.io import freesurfer as FSURF
    v, root, out = session
    surf = MatStruct(vtcs=np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]]),
                     tris=np.array([[1.0, 2, 3]]), Nvtcs=3.0, Ntris=1.0)
    mri = MatStruct(vol=np.zeros((2, 2, 2), np.float32), type=3.0, M=np.eye(4),
                    delta=np.ones(3), mr_parms=None)
    calls = (lambda: FSURF.write_off(surf, str(out / "w.off")),
             lambda: FSURF._write_off_binary(str(out / "b.off"), surf.vtcs, surf.tris - 1),
             lambda: FSURF.save_vff(str(out / "c"), np.array([1.0, -2.0])),
             lambda: FSURF.mri_write_nifti(mri, str(out / "a.nii")),
             lambda: FSURF.mri_write_nifti(mri, str(out / "p.img")))
    mlr.read_only = True
    for call in calls:
        with pytest.raises(ReadOnlySessionError, match="FreeSurfer conversion: .* also outside"):
            call()
    assert os.listdir(out) == []
    mlr.read_only = False
    for call in calls:
        call()
    assert sorted(os.listdir(out)) == ["a.nii", "b.off", "c.vff", "p.hdr", "p.img", "w.off"]


def test_mr_save_view_keeps_a_refusal_a_warning(session, headless_ui):
    """mrLastView.mat in a read-only session: ReadOnlySessionError goes on as it is ('declined',
    a warning) -- it was wrapped into MatlabError, which opened an error dialog."""
    from mrpytools.core.lastview import mr_save_view
    from mrpytools.core.ui import report_error
    v, root, out = session
    mlr.read_only = True
    before = _tree(root)
    with pytest.raises(ReadOnlySessionError) as e:
        mr_save_view(v)
    assert e.value.declined and str(e.value).startswith("mrLastView.mat: not written")
    report_error(e.value, "Could not save mrLastView.mat:", title="mrQuit")   # (closeEvent's)
    assert headless_ui.errors == []
    assert headless_ui.warnings[-1] == "Could not save mrLastView.mat: " + str(e.value)
    assert _tree(root) == before
    mlr.read_only = False
    assert mr_save_view(v) == str(root / "mrLastView.mat")


def test_the_exception_hook_shows_a_refusal_without_its_prefix(headless_ui):
    """An exception nobody caught (a Qt callback's) reaches core/ui.py's hook: a declined one --
    a refused write -- is the warning's text alone; anything else keeps '(uncaught
    exception)'."""
    from mrpytools.core.ui import install_excepthook
    restore = install_excepthook()
    try:
        err = ReadOnlySessionError("x.nii: not written -- the session is open read-only")
        sys.excepthook(type(err), err, None)
        assert headless_ui.warnings[-1] == str(err) and headless_ui.errors == []
        sys.excepthook(ValueError, ValueError("boom"), None)
        assert headless_ui.errors[-1].text == "(uncaught exception) ValueError: boom"
        headless_ui.errors.clear()
    finally:
        restore()


def test_mlrvol_save_buttons_report_a_refusal_as_a_warning(session, headless_ui, monkeypatch):
    """mlrVol's Save volume and Save alignment buttons report what fails themselves (as Edit
    Stimfile's buttons): a file inside the read-only session's folder is a warning -- no
    '(uncaught exception)' from the global hook --, another error the error dialog titled
    mlrVol."""
    from mrpytools.plot import mlrvol as MV
    v, root, out = session
    rng = np.random.default_rng(1)
    files = [out / "a.nii", out / "b.nii"]
    for f in files:
        nifti.write_nifti(str(f), rng.normal(100, 5, (6, 5, 4)).astype(np.float32),
                          MatStruct(qform44=np.eye(4), qform_code=1.0, sform44=np.eye(4),
                                    sform_code=1.0), "float32")

    def button(disp, name):
        row = next(r for r in disp.controls_params_info() if r[0] == name)
        return row[row.index("callback") + 1]
    one = MV.mlr_vol(str(files[0]), verbose=0)
    two = MV.mlr_vol(str(files[0]), str(files[1]), verbose=0)
    try:
        monkeypatch.setattr(headless_ui, "put_file",
                            lambda *a, **k: str(root / "Anatomy" / "saved.nii"))
        monkeypatch.setattr(headless_ui, "params_dialog", lambda title, info, *a, **k: (
            None if k.get("callback") is not None else {r[0]: r[1] for r in info}))
        mlr.read_only = True
        before = _tree(root)
        for disp, name in ((one, "save"), (two, "saveAlignment")):
            assert button(disp, name)() is None, name
            assert headless_ui.warnings[-1].startswith(
                "saved.nii: not written -- the session is open read-only"), name
        assert headless_ui.errors == [] and _tree(root) == before
        monkeypatch.setattr(one, "save_vol", lambda *a, **k: 1 / 0)
        assert button(one, "save")() is None
        assert [e.title for e in headless_ui.errors] == ["mlrVol"]
        headless_ui.errors.clear()
    finally:
        for disp in (one, two):
            disp.close(save_prefs=False)


def test_the_session_setters_refuse_before_changing_the_session(session, monkeypatch):
    """viewSet deleteScan, deleteGroup (before its 'Are you sure' question), remove_group,
    stimFilename, newScan and updateScan refuse a read-only session before mrSession's groups
    change (they changed them, then the save was refused), as newGroup and renameGroup do."""
    from mrpytools.core.viewset_session import remove_group
    from mrpytools.io.matfile import as_list
    v, root, out = session
    view_set(v, "newGroup", "Averages")                    # (writable: a group to delete)
    view_set(v, "curGroup", 1)

    def state():
        return ([(g.name, len(as_list(g.get("scanParams"))), len(as_list(g.get("auxParams"))))
                 for g in as_list(mlr.groups)],
                view_get(v, "nScans"), view_get(v, "stimFileName", 1), view_get(v, "curScan"))
    asked = []
    monkeypatch.setattr(mlr, "ask", lambda *a, **k: asked.append(a) or "Yes")
    mlr.read_only = True
    before, files = state(), _tree(root)
    for call in (lambda: view_set(v, "deleteScan", 1),
                 lambda: view_set(v, "deleteGroup", "Averages"),
                 lambda: remove_group(v, 2),
                 lambda: view_set(v, "stimFilename", "x.mat", 1),
                 lambda: view_set(v, "newScan", MatStruct(fileName="run01.nii")),
                 lambda: view_set(v, "updateScan", MatStruct(fileName="run01.nii"), 1)):
        with pytest.raises(ReadOnlySessionError):
            call()
        assert state() == before
    assert asked == [] and _tree(root) == files


def test_a_leaked_read_only_flag_1_left_set():
    """(With the next test.) tests/conftest.py clears ``mlr.read_only`` after every test: this
    one leaves it set, as a test failing before its ``finally`` would."""
    mlr.read_only = True


def test_a_leaked_read_only_flag_2_is_cleared():
    assert mlr.read_only is False


def test_recompute_shows_the_parameters_and_refuses_the_recompute(session, headless_ui):
    """View/Modify Params & Recompute in a read-only session (the main session's call of
    2026-12-02, open to the user's veto): the analysis' dialog shows its parameters; after OK
    the recompute is refused -- ReadOnlySessionError, a warning; nothing computed, installed or
    saved --; Cancel just cancels."""
    from mrpytools.analysis.coranal import cor_anal
    v, root, out = session
    assert cor_anal(v, default_params=True) is not None     # (writable: computed and saved)
    analysis = view_get(v, "analysis")
    shown = []
    headless_ui.coranal_dialog = lambda group, params: shown.append(params) or params
    mlr.read_only = True
    before = _tree(root)
    with pytest.raises(ReadOnlySessionError, match=r"^View/Modify Params & Recompute: "
                                                   r"Correlation analysis not recomputed .*its "
                                                   r"parameters were only shown") as e:
        R.recompute_analysis(v)
    assert e.value.declined and len(shown) == 1
    assert view_get(v, "analysis") is analysis and _tree(root) == before
    headless_ui.coranal_dialog = lambda group, params: shown.append(params)    # (Cancel)
    assert R.recompute_analysis(v).result is None and len(shown) == 2
    assert _tree(root) == before


def test_the_base_transforms_change_the_base_in_memory_only(session):
    """Edit > Base Anatomy > Transforms > sform and base2scan in a read-only session (the main
    session's call of 2026-12-02, open to the user's veto): the base -- the view's, not
    mrSession.mat's -- changes in memory, MATLAB's incidental save of mrSession.mat is skipped
    and the text says that nothing was saved; writable, they save as before."""
    from mrpytools.edit import transforms as TR
    v, root, out = session
    mlr.read_only = True
    before = _tree(root)
    sform = np.array(view_get(v, "baseSform"), dtype=float)
    sform[0, 3] += 2.0
    text = TR.edit_base_sform(v, sform, 1)
    assert text.startswith("Changed the sform of anat") and TR.READ_ONLY_NOT_SAVED in text
    np.testing.assert_array_equal(view_get(v, "baseSform"), sform)
    text = TR.edit_base2scan(v, np.array(view_get(v, "base2scan"), dtype=float))
    assert TR.READ_ONLY_NOT_SAVED in text and _tree(root) == before
    mlr.read_only = False
    text = TR.edit_base_sform(v, sform, 1)
    assert "in memory: File > Base anatomy > Save writes anat" in text
    assert TR.READ_ONLY_NOT_SAVED not in text


def test_scan_transforms_from_a_script_refuse_before_memory_changes(session):
    """Edit > Scan > Transforms > sform / scan2base called from a script in a read-only session
    refuse before the scan's sform changes in memory (the window refuses the menu items before
    their dialogs; the scan's sform lives in mrSession.mat)."""
    from mrpytools.edit import transforms as T
    v, root, _out = session
    sform = np.array(view_get(v, "scanSform"), dtype=float)
    mlr.read_only = True
    before = _tree(root)
    with pytest.raises(ReadOnlySessionError, match="sform"):
        T.edit_scan_sform(v, sform=2 * sform)
    with pytest.raises(ReadOnlySessionError, match="sform"):
        T.edit_scan2base(v, scan2base=np.eye(4))
    assert np.array_equal(np.asarray(view_get(v, "scanSform"), dtype=float), sform)
    assert _tree(root) == before


def test_mr_init_refuses_before_moving_mrsession(session, monkeypatch):
    """mrInit over an existing mrSession.mat in a read-only session refuses before the old file is
    moved to mrSession.old.mat (it moved it, then the guarded save was refused)."""
    from mrpytools.core import mrinit as MI
    v, root, _out = session
    mlr.read_only = True
    before = _tree(root)
    monkeypatch.setattr(MI, "_askuser", lambda *a, **k: True)
    with pytest.raises(ReadOnlySessionError):
        MI.mr_init(home_dir=str(root), default_params=True)
    assert _tree(root) == before and (root / "mrSession.mat").is_file()
