"""Tests for core/memo.py: the registry of memo caches, strict read-only arrays (the check of the
rule the caches rely on), and the cache invalidation on close_session / delete_view.

The suite runs in strict mode (conftest.py sets MRPY_STRICT_ARRAYS=1), so every other test also
checks that the code it exercises never modifies a stored or cached array in place.
"""

import ast
import os
import subprocess
import sys

import numpy as np
import pytest

from mrpytools.core import memo
from mrpytools.core.mlr import close_session, mlr
from mrpytools.core.view import _ensure_handlers, delete_view, new_view, view_get, view_set
from mrpytools.io.matfile import MatStruct, MatStructArray

from test_viewset_analysis import DIMS, _cell, _install, env  # noqa: F401  (fixture)

PKG = os.path.dirname(os.path.dirname(os.path.abspath(memo.__file__)))      # src/mrpytools
SRC = os.path.dirname(PKG)

# every module-level memo cache, with its own size limit (render.base.compute_base keeps 4 since
# 2026-11-28: the bases one redraw draws -- the multi-axis display's three slices and the
# multiDisplay surfaces drawn with them)
EXPECTED_CACHES = {
    "render.base.compute_base": 4,
    "render.overlay.complex_field": 4,
    "render.rois.get_roi_base_coords": 16,
    "render.imgproc.rotate_plan": 4,
    "core.viewget_base_roi.depth_coords": 4,
    "core.viewget_base_roi.surface_vtcs": 4,
    "render.multibase.alt_surface": 8,
    "render.surfcontours.surface_slice": 50,
    "render.surfcontours.triangle_index": 4,
    "render.surfcontours.base_vertices": 4,
    "gui.mainscene.faces": 8,
    "gui.mainscene.face_order": 8,
    "gui.mainscene.items": 24,
    "gui.mainscene.roi_faces": 64,
    "gui.mainscene.roi_meshes": 64,
}


def _import_cache_modules():
    import mrpytools.render.display  # noqa: F401  (base, overlay, imgproc)
    import mrpytools.render.rois  # noqa: F401
    import mrpytools.render.multibase  # noqa: F401
    import mrpytools.render.surfcontours  # noqa: F401
    import mrpytools.gui.mainscene  # noqa: F401  (Qt-free)
    _ensure_handlers()                           # viewget_base_roi


@pytest.fixture(autouse=True)
def _strict():
    """These tests check strict mode itself, so they run with it on even when the suite was
    started with MRPY_STRICT_ARRAYS=0."""
    previous = memo.set_strict(True)
    yield
    memo.set_strict(previous)


# ------------------------------------------------------------------------------- layering
def test_memo_imports_only_the_standard_library_numpy_and_matfile():
    for node in ast.walk(ast.parse(open(memo.__file__).read())):
        if isinstance(node, ast.Import):
            for a in node.names:
                top = a.name.split(".")[0]
                assert top == "numpy" or top in sys.stdlib_module_names, a.name
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                top = (node.module or "").split(".")[0]
                assert top == "numpy" or top in sys.stdlib_module_names, node.module
            else:
                assert (node.level, node.module) == (2, "io.matfile"), (node.level, node.module)


# ------------------------------------------------------------------------------- strict mode
def _strict_in_a_fresh_process(value):
    env = {k: x for k, x in os.environ.items() if k != "MRPY_STRICT_ARRAYS"}
    if value is not None:
        env["MRPY_STRICT_ARRAYS"] = value
    env["PYTHONPATH"] = SRC + os.pathsep + env.get("PYTHONPATH", "")
    code = "import mrpytools.core.memo as m; print(m.strict())"
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                          check=True).stdout.strip()


def test_strict_mode_is_off_unless_the_environment_turns_it_on():
    """Off by default, so the GUI never raises because of it (conftest.py turns it on here)."""
    assert _strict_in_a_fresh_process(None) == "False"
    assert _strict_in_a_fresh_process("0") == "False"
    assert _strict_in_a_fresh_process("1") == "True"


def test_freeze_marks_every_reachable_array_read_only_and_copies_nothing():
    a, b, c, d, e = (np.zeros(3) for _ in range(5))
    cell = _cell(b, MatStruct(x=c))
    s = MatStruct(a=a, cell=cell, sa=MatStructArray([MatStruct(y=d), MatStruct(y=None)]),
                  more=[{"e": e}], name="n", n=1.0)
    assert memo.freeze(s) is s and s.a is a
    for x in (a, b, c, d, e, cell):
        assert not x.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        a[0] = 1.0
    with pytest.raises(ValueError, match="read-only"):
        cell[0, 0] = None                      # a frozen cell cannot be edited either
    a2 = a.copy()                              # the way to get a modified version
    a2[0] = 1.0
    assert a[0] == 0.0


def test_freeze_does_nothing_when_strict_mode_is_off():
    previous = memo.set_strict(False)
    try:
        x = np.zeros(3)
        memo.freeze(MatStruct(x=x))
        assert x.flags.writeable
    finally:
        memo.set_strict(previous)


def test_viewset_installs_bases_analyses_overlays_and_rois_read_only(env):  # noqa: F811
    """What viewSet stores is shared with the caller (nothing is copied) and frozen, so an
    in-place edit -- which the id()-keyed display caches would not notice -- raises."""
    v, _, _ = env
    data = np.zeros(DIMS)
    q = np.diag([2.0, 2.0, 3.0, 1.0])
    view_set(v, "newBase", MatStruct(data=data, hdr=MatStruct(sform44=q, qform44=q, sform_code=1.0),
                                     name="b", permutationMatrix=np.eye(3)))
    assert view_get(v, "baseData") is data and not data.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        view_get(v, "baseData")[0, 0, 0] = 1.0

    ovs = _install(v)
    r2 = ovs[0].data[0, 0]
    assert view_get(v, "overlay", 1).data[0, 0] is r2 and not r2.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        r2[0, 0, 0] = 1.0
    view_set(v, "curOverlay", 1)
    view_set(v, "overlayDataReplace", r2 + 1.0)            # the supported way: a new array
    np.testing.assert_array_equal(view_get(v, "overlayData", 1, 1), r2 + 1.0)

    coords = np.array([[1.0, 2.0], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0]])
    view_set(v, "newROI", MatStruct(name="r", voxelSize=np.array([[2.0, 2.0, 3.0]]), xform=q,
                                    coords=coords))
    assert view_get(v, "roiCoords", 1) is coords and not coords.flags.writeable
    view_set(v, "roiCoords", coords[:, :1], 1)             # replaced, not edited
    assert view_get(v, "roiCoords", 1).shape == (4, 1) and coords.shape == (4, 2)

    view_set(v, "curCoords", np.array([[1.0, 2.0, 1.0]]))
    with pytest.raises(ValueError, match="read-only"):
        view_get(v, "curCoords")[0, 0] = 3.0


# ------------------------------------------------------------------------------- registry
def test_memo_cache_keeps_its_size_limit_and_freezes_its_entries():
    c = memo.MemoCache("test", limit=2)                   # (not registered)
    arrays = [np.zeros(2) for _ in range(3)]
    for k, x in enumerate(arrays):
        assert c.put(k, (x, k)) == (x, k)
    assert list(c) == [1, 2]                              # the oldest entry went first
    assert not arrays[2].flags.writeable                  # inputs and results of an entry
    unlimited = memo.MemoCache("test-unlimited")
    for k in range(50):
        unlimited.put(k, k)
    assert len(unlimited) == 50


def test_memo_cache_drops_the_least_recently_used_entry():
    """A lookup that finds an entry makes it the newest (LRU, not insertion order): a redraw that
    uses as many entries as the limit -- render/base.py's four: the multi-axis display's three
    slices and a multiDisplay surface -- keeps the ones it uses at every redraw."""
    c = memo.MemoCache("test-lru", limit=3)
    for k in "abc":
        c.put(k, k.upper())
    assert c.get("a") == "A"                              # a hit: now the newest
    c.put("d", "D")                                       # full: the least recently used goes
    assert list(c) == ["c", "a", "d"]
    assert c["c"] == "C" and list(c) == ["a", "d", "c"]   # indexing counts as a use too
    assert c.get("b") is None and c.get("b", 0) == 0      # (gone; a miss changes nothing)
    assert list(c) == ["a", "d", "c"]
    with pytest.raises(KeyError):
        c["b"]
    # replacing an entry evicts nothing else and makes it the newest
    c.put("a", "A2")
    assert list(c) == ["d", "c", "a"] and c.get("a") == "A2" and len(c) == 3
    # the multi-axis pattern: three slices and a surface in four entries, one slice changing at
    # each redraw -- every entry the next redraw needs is still there
    c = memo.MemoCache("test-redraw", limit=4)
    misses = []

    def use(key):
        if c.get(key) is None:
            misses.append(key)
            c.put(key, key)

    for step in range(6):
        for key in (("sagittal", 0), ("coronal", 0), ("axial", step), "surface"):
            use(key)
    assert misses == [("sagittal", 0), ("coronal", 0), ("axial", 0), "surface"] + \
        [("axial", s) for s in range(1, 6)]


def test_every_display_cache_is_registered_with_its_own_limit():
    _import_cache_modules()
    registered = memo.registered()
    assert {name: registered[name].limit for name in EXPECTED_CACHES} == EXPECTED_CACHES


def test_no_module_level_cache_bypasses_the_registry():
    """A module-level dict or set named like a cache must be a registered MemoCache, or
    close_session would not empty it."""
    offenders = []
    for root, _, files in os.walk(PKG):
        for fn in files:
            if not fn.endswith(".py"):
                continue
            path = os.path.join(root, fn)
            for node in ast.parse(open(path).read()).body:
                if isinstance(node, ast.Assign):
                    targets, value = node.targets, node.value
                elif isinstance(node, ast.AnnAssign):
                    targets, value = [node.target], node.value
                else:
                    continue
                plain = isinstance(value, (ast.Dict, ast.Set)) or (
                    isinstance(value, ast.Call) and isinstance(value.func, ast.Name)
                    and value.func.id in ("dict", "set", "OrderedDict", "defaultdict"))
                for t in targets:
                    if isinstance(t, ast.Name) and "CACHE" in t.id.upper() and plain:
                        offenders.append(f"{os.path.relpath(path, PKG)}:{node.lineno} {t.id}")
    assert not offenders, offenders


def _fill_every_cache():
    for name, cache in memo.registered().items():
        cache.put(("test entry", name), np.zeros(1))


def test_close_session_empties_every_registered_cache(env):  # noqa: F811
    v, _, _ = env
    _import_cache_modules()
    from mrpytools.render.imgproc import mr_im_rotate
    mr_im_rotate(np.ones((3, 4)), 30.0)                   # a real entry as well
    _fill_every_cache()
    assert all(memo.registered().values())
    close_session()
    assert not any(memo.registered().values()), \
        {name: len(c) for name, c in memo.registered().items() if c}


def test_delete_view_empties_every_registered_cache(env):  # noqa: F811
    v, _, _ = env
    other = new_view()
    _import_cache_modules()
    _fill_every_cache()
    delete_view(other)
    assert mlr.is_open                                   # v is still open
    assert not any(memo.registered().values())
