"""Smoke test for validation/perf_check.py: the timing script must keep working as the render
pipeline is refactored (its patch targets are module attributes that renames would break)."""

import importlib.util
import os

import pytest

from test_interrogators import sess  # noqa: F401  (session fixture)
from test_roi_surface import surf    # noqa: F401  (surface base on that session)

SCRIPT = os.path.join(os.path.dirname(__file__), "..", "validation", "perf_check.py")


@pytest.fixture(scope="module")
def perf():
    spec = importlib.util.spec_from_file_location("perf_check", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_patch_targets_exist(perf):
    import importlib
    for _, modname, attr, _ in perf.TARGETS:
        assert hasattr(importlib.import_module(modname), attr), f"{modname}.{attr} is gone"


def test_times_a_surface_base(perf, surf, capsys):  # noqa: F811
    perf.time_base(surf, 1, repeats=2)
    out = capsys.readouterr().out
    assert "surface" in out and "refresh_display" in out
    for label in ("base", "overlay (all)", "colour/alpha (rest)", "viewGet baseSurface"):
        assert label in out
    assert "vertices" in out
