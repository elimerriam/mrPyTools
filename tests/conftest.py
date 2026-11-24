import os

import pytest

# Strict arrays for the whole suite (core/memo.py): arrays installed in the view model or held by
# a memo cache are made read-only, so code that modifies one in place -- which would leave the
# id()-keyed display caches serving stale results -- raises instead. Set before any mrpytools
# import, since the flag is read when core/memo.py is imported; MRPY_STRICT_ARRAYS=0 turns it off.
os.environ.setdefault("MRPY_STRICT_ARRAYS", "1")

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
    """MATLAB reference values written by validation/phase0_check.m (skip if absent)."""
    from mrpytools.io import matfile
    path = os.path.join(os.path.dirname(__file__), "..", "validation", "reference_phase0.mat")
    if not os.path.isfile(path):
        pytest.skip("validation/reference_phase0.mat not found (run validation/phase0_check.m in MATLAB)")
    return matfile.loadmat(path)["ref"]
