"""The SurfRelax .off / .vff readers and importSurfaceOFF.

The strong test here is test_import_matches_the_stored_base: the example session's left
white-matter surface base (Anatomy/*_left_WM.mat) was written by MATLAB's importSurfaceOFF from
the .off files in the example subject's surfRelax folder, so re-importing those files must
reproduce its coordMap exactly. It skips unless both the session and that surfRelax folder are
reachable (MRPY_TEST_SESSION, MRPY_TEST_SURFRELAX: tests/_example_data.py).

Run against the real files on 2026-11-24 (MRPY_TEST_SURFRELAX pointing at a local copy of the
example subject's surfRelax folder): everything passes, including the stored-base comparison.
"""

import os

import numpy as np
import pytest

from _example_data import data_path, find_name, find_one
from mrpytools.io import matfile
from mrpytools.io.surface import (array2world, combine_surfaces, import_surface_off, load_surf_off,
                                  load_vff, surf_viewer_params, world2array,
                                  xform_surface_world2array)
from mrpytools.io.matfile import MatStruct

# The example subject's surfRelax folder: MRPY_TEST_SURFRELAX (an environment variable or an entry
# of tests/local_data_paths.json). Point it at a local copy only: the originals may be on an NFS
# mount, and listing that from the sandbox hung its file share (HANDOFF.md).


def _surfrelax():
    return data_path("MRPY_TEST_SURFRELAX")


@pytest.fixture(scope="module")
def surfrelax():
    p = _surfrelax()
    if p is None:
        pytest.skip("the example subject's surfRelax folder not available (MRPY_TEST_SURFRELAX: "
                    "tests/_example_data.py)")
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

    The stored base (Anatomy/*_left_WM.mat) names the exact files it was built from, including
    the non-default choice of the inflated surface as outerSurface and the pial as outerCoords."""
    stored = matfile.loadmat(find_one(os.path.join(session_dir, "Anatomy"),
                                      "*_left_WM.mat"))["base"]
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
    wm = find_name(surfrelax, "*_left_WM.off")
    subject = wm[:-len("_left_WM.off")]           # (the subject's code: the files' common start)
    p = surf_viewer_params(os.path.join(surfrelax, wm))
    assert p.innerSurface == wm
    assert p.outerSurface == subject + "_left_GM.off"
    assert p.curv.endswith(".vff") and "left" in p.curv
    assert p.anatomy.startswith(subject + "_mprage_pp")


@pytest.mark.session
def test_both_hemispheres_concatenate(surfrelax):
    params = surf_viewer_params(find_one(surfrelax, "*_left_WM.off"))
    one = import_surface_off(None, params=params)
    both = import_surface_off(None, both_hemi=True, params=params)
    n1 = np.asarray(one.coordMap.innerVtcs).shape[0]
    assert np.asarray(both.coordMap.innerVtcs).shape[0] > n1
    assert np.asarray(both.data).shape[1] == np.asarray(both.coordMap.innerVtcs).shape[0]


# ---------------------------------------------- MATLAB's FreeSurfer surface offset (fixed)
def _fs_layout(tmp_path, inside_subject=True, d=0.5, n=8):
    """The files mlrImportFreeSurfer makes, for a d mm anatomy of n^3 voxels: .off surfaces
    holding what freeSurfer2off writes for tkregister RAS vertices v (``v - 1 + d*n/2``), a
    curvature file and the anatomy -- in ``<subject>/surfRelax`` beside ``<subject>/surf``, or
    in a plain directory. Returns (params for import_surface_off, v)."""
    from mrpytools.io import freesurfer as fs
    from mrpytools.io import nifti
    subj = tmp_path / "subj"
    sr = subj / "surfRelax" if inside_subject else tmp_path / "plain"
    sr.mkdir(parents=True)
    if inside_subject:
        (subj / "surf").mkdir()
    v = np.array([[0.0, 0, 0], [1, 0.5, -0.5], [-1, 1, 0.25], [0.5, -1, 1]])
    w = v - 1 + d * n / 2
    tris = np.array([[0, 1, 2], [0, 2, 3]])
    _write_off(str(sr / "s_left_WM.off"), w, tris)
    _write_off(str(sr / "s_left_GM.off"), w + 0.25, tris)
    fs.save_vff(str(sr / "s_left_Curv.vff"), np.zeros(len(v)))
    pd = np.ones((8, 1))
    pd[1:4, 0] = d
    q = np.diag([d, d, d, 1.0])
    h = MatStruct(pixdim=pd, xyzt_units=10.0, qform44=q, qform_code=1.0, sform44=q.copy(),
                  sform_code=1.0)
    nifti.write_nifti(str(sr / "s_mprage_pp.nii"), np.zeros((n, n, n), np.uint8), h, "uint8")
    params = MatStruct(path=str(sr), innerSurface="s_left_WM.off", innerCoords="Same as surface",
                       outerSurface="s_left_GM.off", outerCoords="Same as surface",
                       curv="s_left_Curv.vff", anatomy="s_mprage_pp.nii")
    return params, v


def _coords(base, field="innerCoords"):
    return np.asarray(base.coordMap[field], dtype=float).reshape(-1, 3)


def test_freesurfer_offset_is_one_over_voxel_size_minus_one():
    from mrpytools.io.surface import freesurfer_offset
    h = MatStruct(pixdim=np.array([1.0, 0.7, 0.7, 0.5, 1, 1, 1, 1]))
    np.testing.assert_allclose(freesurfer_offset(h), [1 / 0.7 - 1, 1 / 0.7 - 1, 1.0])
    assert not np.any(freesurfer_offset(MatStruct(pixdim=np.ones(8))))


def test_import_corrects_matlabs_freesurfer_offset(tmp_path):
    """In a FreeSurfer subject's surfRelax, a vertex at tkregister RAS v goes to the voxel that
    holds it, v/d + n/2 + 1 (1-based); MATLAB puts it 1/d - 1 voxels further on each axis, which
    fix_freesurfer_offset=False reproduces."""
    params, v = _fs_layout(tmp_path)                    # d = 0.5: MATLAB is 1 voxel off
    true = v / 0.5 + 8 / 2 + 1
    base = import_surface_off(None, params=params)
    np.testing.assert_allclose(_coords(base), true, atol=1e-5)
    np.testing.assert_allclose(np.ravel(base.coordMap.offsetCorrection), [1, 1, 1])
    matlab = import_surface_off(None, params=params, fix_freesurfer_offset=False)
    np.testing.assert_allclose(_coords(matlab), true + 1, atol=1e-5)
    assert "offsetCorrection" not in matlab.coordMap
    for field in ("outerCoords", "coords"):
        np.testing.assert_allclose(_coords(base, field), _coords(matlab, field) - 1, atol=1e-5)
    np.testing.assert_allclose(np.asarray(base.coordMap.innerVtcs),
                               np.asarray(matlab.coordMap.innerVtcs) - 1, atol=1e-5)


def test_import_outside_a_freesurfer_subject_keeps_matlabs_coordinates(tmp_path):
    """Without a FreeSurfer subject around them the surfaces may be SurfRelax's own, whose world
    coordinates importSurfaceOFF maps correctly: no correction unless asked for."""
    params, v = _fs_layout(tmp_path, inside_subject=False)
    np.testing.assert_allclose(_coords(import_surface_off(None, params=params)),
                               v / 0.5 + 8 / 2 + 2, atol=1e-5)
    np.testing.assert_allclose(
        _coords(import_surface_off(None, params=params, fix_freesurfer_offset=True)),
        v / 0.5 + 8 / 2 + 1, atol=1e-5)


def test_correct_surface_offset_on_a_matlab_made_base(tmp_path):
    from mrpytools.io.surface import correct_surface_offset
    params, v = _fs_layout(tmp_path)
    matlab = import_surface_off(None, params=params, fix_freesurfer_offset=False)
    fixed, offset = correct_surface_offset(matlab)
    np.testing.assert_allclose(offset, [1, 1, 1])
    want = import_surface_off(None, params=params)
    for field in ("innerCoords", "outerCoords", "coords", "innerVtcs", "outerVtcs"):
        np.testing.assert_allclose(np.asarray(fixed.coordMap[field], dtype=float),
                                   np.asarray(want.coordMap[field], dtype=float), atol=1e-5)
    assert "offsetCorrection" not in matlab.coordMap                 # the input is untouched
    np.testing.assert_allclose(_coords(matlab), v / 0.5 + 6, atol=1e-5)
    for already in (fixed, want):
        with pytest.raises(ValueError, match="already corrected"):
            correct_surface_offset(already)
    np.testing.assert_allclose(correct_surface_offset(matlab, voxel_size=0.25)[1], [3, 3, 3])


def test_cli_fix_surface_offset(tmp_path, capsys):
    from mrpytools.cli import main
    params, v = _fs_layout(tmp_path)
    matlab = import_surface_off(None, params=params, fix_freesurfer_offset=False)
    matlab.name = "s_left_WM"
    path = tmp_path / "s_left_WM.mat"
    matfile.savemat(str(path), {"base": matlab})
    assert main(["fix-surface-offset", str(path)]) == 0
    out_path = tmp_path / "s_left_WM_offsetFixed.mat"
    out = matfile.loadmat(str(out_path))["base"]
    assert str(out.name) == "s_left_WM_offsetFixed"
    np.testing.assert_allclose(_coords(out), v / 0.5 + 5, atol=1e-5)
    assert main(["fix-surface-offset", str(out_path)]) == 1          # already corrected
    assert main(["fix-surface-offset", str(path)]) == 1              # would overwrite
    assert "already corrected" in capsys.readouterr().out


def test_imported_base_has_the_permutation_matrix_not_a_tuple(tmp_path):
    """import_surface_off stored get_permutation_matrix's (matrix, indices) tuple (found while
    porting importFlatOFF)."""
    params, _ = _fs_layout(tmp_path)
    base = import_surface_off(None, params=params)
    pm = np.asarray(base.permutationMatrix, dtype=float)
    assert pm.shape == (3, 3) and np.allclose(np.abs(pm).sum(axis=0), 1)


def test_correcting_a_flat_base_keeps_outside_pixels_at_zero():
    from mrpytools.io.surface import correct_surface_offset
    coords = np.zeros((1, 2, 1, 3))
    coords[0, 0, 0] = [10.0, 20.0, 30.0]                 # one patch pixel, one outside (zeros)
    base = MatStruct(type=1.0, coordMap=MatStruct(innerCoords=coords, outerCoords=coords.copy()))
    fixed, offset = correct_surface_offset(base, voxel_size=0.5)
    got = np.asarray(fixed.coordMap.innerCoords)
    np.testing.assert_allclose(got[0, 0, 0], [9.0, 19.0, 29.0])
    assert not np.any(got[0, 1, 0])
