import os

import pytest

DEFAULT_SESSION = os.path.expanduser("~/data/s001720171026")


def _session_dir():
    p = os.environ.get("MRPY_TEST_SESSION", DEFAULT_SESSION)
    return p if os.path.isfile(os.path.join(p, "mrSession.mat")) else None


@pytest.fixture(scope="session")
def session_dir():
    p = _session_dir()
    if p is None:
        pytest.skip("example session not available (set MRPY_TEST_SESSION)")
    return p


@pytest.fixture(scope="session")
def reference_phase0():
    """MATLAB reference values written by validation/phase0_check.m (skip if absent)."""
    from mrpytools.io import matfile
    path = os.path.join(os.path.dirname(__file__), "..", "validation", "reference_phase0.mat")
    if not os.path.isfile(path):
        pytest.skip("validation/reference_phase0.mat not found (run validation/phase0_check.m in MATLAB)")
    return matfile.loadmat(path)["ref"]
