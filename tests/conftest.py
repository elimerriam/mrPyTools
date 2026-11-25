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


def _er_session_dir():
    env = os.environ.get("MRPY_TEST_ER_SESSION")
    for p in ([env] if env else DEFAULT_ER_SESSION):
        if os.path.isfile(os.path.join(p, "mrSession.mat")):
            return p
    return None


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
