import os

import pytest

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
