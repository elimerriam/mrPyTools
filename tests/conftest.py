import os

import pytest

import _reference          # (the MATLAB reference suites; imports no mrpytools module itself)

# Strict arrays for the whole suite (core/memo.py): arrays installed in the view model or held by
# a memo cache are made read-only, so code that modifies one in place -- which would leave the
# id()-keyed display caches serving stale results -- raises instead. Set before any mrpytools
# import, since the flag is read when core/memo.py is imported; MRPY_STRICT_ARRAYS=0 turns it off.
os.environ.setdefault("MRPY_STRICT_ARRAYS", "1")

# Nothing in the suite may write the user's log file (core/ui.py configure_logging; '' = no file).
os.environ.setdefault("MRPY_LOG_FILE", "")

DEFAULT_SESSION = os.path.expanduser("~/data/s001720171026")

# A second example session: a 7T event-related experiment (10 runs concatenated) that carries a
# MATLAB-computed eventRelated analysis in Concatenation/erAnal, used as the reference for the
# event-related port. Set MRPY_TEST_ER_SESSION to point somewhere else.
DEFAULT_ER_SESSION = [
    os.path.expanduser("~/data/CB_data/CBPatient4_7T_20240228_scan3/CBPatient4_20240228_scan3"),
    os.path.expanduser("~/dataLocal/CB_data/CBPatient4_7T_20240228_scan3/CBPatient4_20240228_scan3"),
]

# A third: a 7T retinotopy session (Raw scans 1-8 with mglRetinotopy stimfiles that hold
# MATLAB-saved pRFStimImage variables, scans 9-10 an MT localizer; Concatenation scan 1 = Raw 1-8),
# the data of the pRFv2 port (2026-12-01). Set MRPY_TEST_PRF_SESSION to point somewhere else.
DEFAULT_PRF_SESSION = [
    os.path.expanduser("~/data/CB_data/CBPatient4_scan2_retinotopy"),
    os.path.expanduser("~/dataLocal/CB_data/CBPatient4_scan2_retinotopy"),
]


def _session_dir():
    p = os.environ.get("MRPY_TEST_SESSION", DEFAULT_SESSION)
    return p if os.path.isfile(os.path.join(p, "mrSession.mat")) else None


# --- MATLAB reference status (tests/_reference.py) ---------------------------------------------
# Every comparison with MATLAB is marked pytest.mark.matlab_reference(<suite>) and gets its file
# through _reference.reference(<suite>). These hooks count what happened to each suite's tests and
# print the "MATLAB references" section at the end of the run; --require-reference (or
# MRPY_REQUIRE_REFERENCE=1) turns a missing reference into failed tests, and a file that is not
# the one validation/reference_manifest.json records into a failed run (after the tests ran).
# (tests/test_reference_status.py runs this block in a pytest of its own.)
def pytest_addoption(parser):
    parser.addoption(_reference.REQUIRE_OPTION, action="store_true", default=False,
                     help="fail the tests whose MATLAB reference file (validation/reference_*.mat) "
                          "is missing, and the run if a file compared is not the one "
                          "validation/reference_manifest.json records (also: "
                          f"{_reference.REQUIRE_ENV}=1)")


def pytest_configure(config):
    config.addinivalue_line("markers", f"{_reference.MARKER}(name): compares with MATLAB's "
                                       "validation/reference_<name>.mat (tests/_reference.py)")
    _reference.TRACKER.reset()
    _reference.TRACKER.configure(config.getoption(_reference.REQUIRE_OPTION))


def pytest_collection_finish(session):
    # after -k / -m / --deselect have removed what this run does not select (pytest's own
    # pytest_collection_modifyitems runs after a conftest's: only session.items is final here)
    _reference.TRACKER.collected(session.items)


def pytest_runtest_logreport(report):
    _reference.TRACKER.report(report)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtestloop(session):
    outcome = yield
    if outcome.excinfo is None:
        _reference.TRACKER.finish(session)


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    _reference.TRACKER.summary(terminalreporter)
# --- end of the MATLAB reference status ---------------------------------------------------------


# --- the example data are read-only --------------------------------------------------------------
# The example sessions and FreeSurfer subjects are the user's data (and MATLAB's stored outputs in
# them are the validation references): no test may write into them -- tests copy what they need
# to tmp_path. A run records every file and folder under them (size, mtime) before the tests and
# fails, naming what changed, if anything was written, added or removed (on 2026-11-25 a
# corAnal.mat in the example session was found rewritten by mrPyTools; nothing caught it).
_DATA_SNAPSHOT: dict = {}
_DATA_CHANGES: list = []


def _data_roots() -> list:
    roots = [_session_dir(), _er_session_dir(), _prf_session_dir()]
    for env, default in (("MRPY_TEST_SURFRELAX", "~/dataLocal/freesurfer/s0017b/surfRelax"),
                         ("MRPY_TEST_FREESURFER", "~/dataLocal/freesurfer/CBPatient4_7T")):
        p = os.environ.get(env) or os.path.expanduser(default)
        if os.path.isdir(p):
            # a surfRelax folder: watch its whole FreeSurfer subject (a stray file once landed in
            # s0017b/s0017b/surfRelax, beside the folder the tests read)
            if os.path.basename(os.path.normpath(p)) == "surfRelax":
                p = os.path.dirname(os.path.normpath(p))
            roots.append(p)
    return [os.path.realpath(r) for r in roots if r]


def _data_snapshot(roots) -> dict:
    out = {}
    for root in roots:
        for dirpath, dirnames, filenames in os.walk(root):
            for name in dirnames + filenames:
                p = os.path.join(dirpath, name)
                try:
                    st = os.lstat(p)
                except OSError:
                    continue
                out[p] = (st.st_size, st.st_mtime_ns)
    return out


class _DataGuard:
    """Prints what changed in the example data at the end of the run (registered as its own
    plugin so that the MATLAB reference block above stays self-contained)."""

    def pytest_terminal_summary(self, terminalreporter):
        _report_data_changes(terminalreporter)


def pytest_sessionstart(session):
    _DATA_CHANGES.clear()
    _DATA_SNAPSHOT.clear()
    if os.environ.get("MRPY_CHECK_DATA", "1") != "0":
        _DATA_SNAPSHOT.update(_data_snapshot(_data_roots()))
        if not session.config.pluginmanager.has_plugin("mrpytools-data-guard"):
            session.config.pluginmanager.register(_DataGuard(), "mrpytools-data-guard")


def pytest_sessionfinish(session, exitstatus):
    if not _DATA_SNAPSHOT:
        return
    roots = sorted({r for r in _data_roots()})
    after = _data_snapshot(roots)
    for p in sorted(set(_DATA_SNAPSHOT) | set(after)):
        before, now = _DATA_SNAPSHOT.get(p), after.get(p)
        if before != now:
            what = "added" if before is None else "removed" if now is None else "changed"
            _DATA_CHANGES.append(f"{what}: {p}")
    if _DATA_CHANGES:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


def _report_data_changes(terminalreporter):
    if _DATA_CHANGES:
        terminalreporter.section("THE EXAMPLE DATA WERE MODIFIED", red=True, bold=True)
        for line in _DATA_CHANGES[:50]:
            terminalreporter.line(line, red=True)
        if len(_DATA_CHANGES) > 50:
            terminalreporter.line(f"... and {len(_DATA_CHANGES) - 50} more", red=True)
        terminalreporter.line("A test wrote into the read-only example data (tests must copy what "
                              "they need to tmp_path); the run fails.", red=True)
# --- end of the read-only data check ---------------------------------------------------------


@pytest.fixture(autouse=True)
def _isolated_prefs(tmp_path_factory, monkeypatch):
    """Every test starts from MATLAB's default preferences, not from the ~/.mrDefaults.mat of
    whoever runs the suite (the work Mac's sets selectedROIColor 'black', for example, and the
    sandbox has none). Tests that need a prefs file point MRPY_MRDEFAULTS at their own."""
    from mrpytools.core import prefs
    path = tmp_path_factory.getbasetemp() / "isolated_mrDefaults.mat"
    if path.exists():                      # a test saved prefs here: start the next one clean
        path.unlink()
    monkeypatch.setenv("MRPY_MRDEFAULTS", str(path))
    prefs.reload_prefs()
    yield


@pytest.fixture(autouse=True)
def headless_ui():
    """Every test runs with a fresh recording HeadlessUI as ``mlr.ui`` (core/ui.py), and the old
    hooks follow it: whatever a test assigned to them (``mlr.warn = ...``, ``mlr.ask = ...``)
    ends with the test, so no test needs to save and restore them. Ask for this fixture to look
    at the calls (``headless_ui.calls``, ``.warnings``, ``.messages``).

    Strict about errors: a test fails if something reported an error through the interface
    (``mlr.ui.error`` / ``report_error``) and the test did not clear ``headless_ui.errors``."""
    from mrpytools.core.mlr import mlr
    from mrpytools.core.ui import HeadlessUI
    mlr.reset_hooks()
    ui = HeadlessUI()
    previous = mlr.install_ui(ui)
    yield ui
    mlr.install_ui(previous)
    mlr.reset_hooks()
    if ui.errors:
        pytest.fail("errors were reported through mlr.ui during the test (clear headless_ui.errors "
                    "if they were expected):\n\n" + "\n\n".join(f"{e.text}\n{e.details}"
                                                              for e in ui.errors), pytrace=False)


@pytest.fixture(autouse=True)
def _isolated_registry():
    """Whatever a test registers in the analysis registry (plugins/registry.py: analyses, menu
    commands, interrogators, reconcile/merge functions) ends with the test."""
    from mrpytools.plugins import registry
    state = registry.snapshot()
    yield
    registry.restore(state)


@pytest.fixture(autouse=True)
def _fresh_spline_nan_warnings():
    """render/interpn.py says its spline-with-NaN warning once a minute, analysis/stimvol.py its
    warning about an average's differing stimfiles once per average: every test starts as if
    neither had been said."""
    from mrpytools.analysis import stimvol
    from mrpytools.render import interpn
    interpn._spline_nan_said.clear()
    stimvol._WARNED_AVERAGES.clear()
    yield


@pytest.fixture(autouse=True)
def _fresh_read_only_folders():
    """core/mlr.py remembers the session folders whose session closed read-only in the process
    (open_session opens them read-only again): every test starts with none remembered."""
    from mrpytools.core import mlr as mlr_module
    mlr_module._read_only_folders.clear()
    yield


@pytest.fixture(autouse=True)
def _session_writable_after_the_test():
    """core/mlr.py ``mlr.read_only`` (the GUI's --read-only) ends with the test that set it --
    one that failed before its own ``finally``, or a read-only window whose close was refused,
    would otherwise leave every later test's writes refused. (Torn down after the other fixtures,
    the windows' included: autouse fixtures are set up first.)"""
    yield
    from mrpytools.core.mlr import mlr
    mlr.read_only = False


def _er_session_dir():
    env = os.environ.get("MRPY_TEST_ER_SESSION")
    for p in ([env] if env else DEFAULT_ER_SESSION):
        if os.path.isfile(os.path.join(p, "mrSession.mat")):
            return p
    return None


def _prf_session_dir():
    env = os.environ.get("MRPY_TEST_PRF_SESSION")
    for p in ([env] if env else DEFAULT_PRF_SESSION):
        if os.path.isfile(os.path.join(p, "mrSession.mat")):
            return p
    return None


@pytest.fixture(scope="session")
def prf_session_dir():
    """The retinotopy session of the pRFv2 port (DEFAULT_PRF_SESSION; read only: the data guard
    watches it)."""
    p = _prf_session_dir()
    if p is None:
        pytest.skip("retinotopy session not available (set MRPY_TEST_PRF_SESSION)")
    return p


@pytest.fixture(scope="session")
def session_dir():
    p = _session_dir()
    if p is None:
        pytest.skip("example session not available (set MRPY_TEST_SESSION)")
    return p


@pytest.fixture(scope="session")
def er_session_dir():
    p = _er_session_dir()
    if p is None:
        pytest.skip("event-related example session not available (set MRPY_TEST_ER_SESSION)")
    return p


@pytest.fixture(scope="session")
def reference_phase0():
    """MATLAB reference values written by validation/phase0_check.m (suite 'phase0' of
    tests/_reference.py: skipped -- failed with --require-reference -- if absent)."""
    return _reference.reference("phase0")
