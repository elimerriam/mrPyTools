"""The SurfRelax .off / .vff readers and importSurfaceOFF.

The strong test here is test_import_matches_the_stored_base: the example session's
Anatomy/0017b_left_WM.mat was written by MATLAB's importSurfaceOFF from the .off files in
s0017b/surfRelax, so re-importing those files must reproduce its coordMap exactly. It skips
unless both the session and that surfRelax directory are reachable (set MRPY_TEST_SURFRELAX).

Run against the real files on 2026-11-24 (MRPY_TEST_SURFRELAX pointing at a local copy of
s0017b/surfRelax): everything passes, including the stored-base comparison.
"""

import os

import numpy as np
import pytest

from mrpytools.io import matfile
from mrpytools.io.surface import (array2world, combine_surfaces, import_surface_off, load_surf_off,
                                  load_vff, surf_viewer_params, world2array,
                                  xform_surface_world2array)
from mrpytools.io.matfile import MatStruct

DEFAULT_SURFRELAX = [
    # a local copy only: the originals are on an NFS mount (which ~/data may also lead to), and
    # listing that from the sandbox hung its file share (HANDOFF.md); copy to ~/dataLocal first
    os.path.expanduser("~/dataLocal/freesurfer/s0017b/surfRelax"),
]


def _surfrelax():
    env = os.environ.get("MRPY_TEST_SURFRELAX")
    for p in ([env] if env else DEFAULT_SURFRELAX):
        if p and os.path.isdir(p):
            return p
    return None


@pytest.fixture(scope="module")
def surfrelax():
    p = _surfrelax()
    if p is None:
        pytest.skip("s0017b/surfRelax not available (set MRPY_TEST_SURFRELAX)")
    return p


# ------------------------------------------------------------------- the formats, synthetic
def _write_off(path, vtcs, tris):
    """An OFF BINARY file in the format freeSurfer2off writes (big endian, 0-based faces)."""
    with open(path, "wb") as f:
        f.write(b"OFF BINARY\n")
        f.write(np.asarray([len(vtcs), len(tris), 0], dtype=">i4").tobytes())
        f.write(np.asarray(vtcs, dtype=">f4").tobytes())
        faces = np.column_stack([np.full(len(tris), 3), np.asarray(tris), np.zeros(len(tris))])
        f.write(np.asarray(faces, dtype=">i4").tobytes())


def test_load_surf_off_roundtrip(tmp_path):
    vtcs = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0], [0.0, 0.0, 1.0]])
    tris = np.array([[0, 1, 2], [1, 2, 3]])
    p = str(tmp_path / "s.off")
    _write_off(p, vtcs, tris)
    surf = load_surf_off(p)
    assert surf.Nvtcs == 4 and surf.Ntris == 2 and surf.Nedges == 0
    assert np.array_equal(surf.vtcs, vtcs)
    assert np.array_equal(surf.tris, tris + 1)          # 1-based for MATLAB
    assert surf.filename == p


def test_load_surf_off_header_only(tmp_path):
    p = str(tmp_path / "s.off")
    _write_off(p, np.zeros((5, 3)), np.zeros((2, 3), dtype=int))
    surf = load_surf_off(p, load_only_header=True)
    assert surf.Nvtcs == 5 and "vtcs" not in surf


def test_load_surf_off_accepts_a_name_without_the_extension(tmp_path):
    p = str(tmp_path / "s.off")
    _write_off(p, np.zeros((3, 3)), np.zeros((1, 3), dtype=int))
    assert load_surf_off(str(tmp_path / "s")) is not None


def test_load_surf_off_missing_file_returns_none(tmp_path):
    assert load_surf_off(str(tmp_path / "nope.off")) is None


def test_load_vff(tmp_path):
    p = str(tmp_path / "c.vff")
    vals = np.array([10, 20, 30, 40], dtype=">u2")
    with open(p, "wb") as f:
        # saveVFF.m ends the header with a form feed on a line of its own: fwrite(f,12) + '\n'
        f.write(b"ncaa;\nsize=4 1 1;\nbits=16;\nvalue=0 0.5;\nbyte_order=big_endian;\n\x0c\n")
        f.write(vals.tobytes())
    data, hdr = load_vff(p)
    assert hdr.bits == 16 and np.array_equal(np.ravel(hdr["size"]), [1, 4, 1])  # MATLAB swaps
    # 16-bit values carry scale and offset: (v - (65535 - offset)) * scale
    assert np.allclose(data, (vals.astype(float) - (2 ** 16 - 1 - 0)) * 0.5)


# ------------------------------------------------------------------------- the transforms
def test_array2world_matches_matlab():
    """diag(pixdim(2:4)) with translation -pixdim(6:8) - 1."""
    hdr = MatStruct(pixdim=np.array([[1.0, 2.0, 3.0, 4.0, 0.0, 10.0, 20.0, 30.0]]))
    x = array2world(hdr)
    assert np.array_equal(np.diag(x)[:3], [2.0, 3.0, 4.0])
    assert np.array_equal(x[:3, 3], [-11.0, -21.0, -31.0])
    assert np.allclose(world2array(hdr) @ x, np.eye(4))


def test_xform_surface_world2array_is_idempotent():
    hdr = MatStruct(pixdim=np.array([[1.0, 2.0, 2.0, 2.0, 0.0, 10.0, 10.0, 10.0]]))
    surf = MatStruct(filename="s.off", vtcs=np.array([[0.0, 0.0, 0.0], [2.0, 4.0, 6.0]]))
    once = np.asarray(xform_surface_world2array(surf, hdr).vtcs).copy()
    twice = np.asarray(xform_surface_world2array(surf, hdr).vtcs)
    assert np.allclose(once, twice), "originalVtcs should make a second call a no-op"
    # world = voxel*pixdim - origin - 1  =>  voxel = (world + origin + 1)/pixdim
    assert np.allclose(once[0], (0.0 + 10.0 + 1.0) / 2.0)


def test_combine_surfaces_shifts_the_second_hemispheres_triangles():
    a = MatStruct(filename="a", Nvtcs=3.0, Ntris=1.0,
                  vtcs=np.zeros((3, 3)), tris=np.array([[1.0, 2.0, 3.0]]))
    b = MatStruct(filename="b", Nvtcs=2.0, Ntris=1.0,
                  vtcs=np.ones((2, 3)), tris=np.array([[1.0, 2.0, 1.0]]))
    c = combine_surfaces(a, b)
    assert c.Nvtcs == 5 and c.Ntris == 2
    assert np.array_equal(c.tris, [[1, 2, 3], [4, 5, 4]])


# ------------------------------------------------- against the base MATLAB's import produced
@pytest.mark.session
def test_import_matches_the_stored_base(surfrelax, session_dir):
    """Re-importing the .off files reproduces the coordMap MATLAB's importSurfaceOFF wrote.

    Anatomy/0017b_left_WM.mat names the exact files it was built from, including the
    non-default choice of the inflated surface as outerSurface and the pial as outerCoords."""
    stored = matfile.loadmat(os.path.join(session_dir, "Anatomy", "0017b_left_WM.mat"))["base"]
    scm = stored["coordMap"]
    params = surf_viewer_params(os.path.join(surfrelax, str(scm.innerSurfaceFileName)))
    params.innerSurface = str(scm.innerSurfaceFileName)
    params.innerCoords = str(scm.innerCoordsFileName)
    params.outerSurface = str(scm.outerSurfaceFileName)
    params.outerCoords = str(scm.outerCoordsFileName)
    params.curv = str(scm.curvFileName)
    params.anatomy = str(scm.anatFileName)

    base = import_surface_off(None, params=params)
    assert base is not None
    cm = base.coordMap
    for field in ("innerCoords", "outerCoords", "innerVtcs", "outerVtcs", "tris", "coords"):
        got = np.asarray(cm[field], dtype=float)
        want = np.asarray(scm[field], dtype=float)
        assert got.shape == want.shape, f"{field}: {got.shape} vs MATLAB {want.shape}"
        assert np.abs(got - want).max() < 1e-6, \
            f"{field}: max difference {np.abs(got - want).max():.3e}"
    assert np.array_equal(np.ravel(cm.dims), np.ravel(np.asarray(scm.dims, dtype=float)))
    assert float(base.type) == float(stored["type"])
    assert np.asarray(base.data).shape[1] == np.asarray(scm.innerVtcs).shape[0]


@pytest.mark.session
def test_surf_viewer_params_pairs_wm_with_gm(surfrelax):
    p = surf_viewer_params(os.path.join(surfrelax, "0017b_left_WM.off"))
    assert p.innerSurface == "0017b_left_WM.off"
    assert p.outerSurface == "0017b_left_GM.off"
    assert p.curv.endswith(".vff") and "left" in p.curv
    assert p.anatomy.startswith("0017b_mprage_pp")


@pytest.mark.session
def test_both_hemispheres_concatenate(surfrelax):
    params = surf_viewer_params(os.path.join(surfrelax, "0017b_left_WM.off"))
    one = import_surface_off(None, params=params)
    both = import_surface_off(None, both_hemi=True, params=params)
    n1 = np.asarray(one.coordMap.innerVtcs).shape[0]
    assert np.asarray(both.coordMap.innerVtcs).shape[0] > n1
    assert np.asarray(both.data).shape[1] == np.asarray(both.coordMap.innerVtcs).shape[0]
