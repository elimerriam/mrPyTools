"""align/external.py: alignments computed by external programs (Compute Alignment with > ANTs /
AFNI / FSL FLIRT / FreeSurfer bbregister).

Three parts:

* no program needed -- the frames, every conversion against an independent construction (the
  programs' conventions written out point by point here, the module's matrices solved from
  points), the files' readers on fixtures written here, the command lines, the parameters and
  the search for the programs (fake installations under ``tmp_path``);
* the whole run with fake programs (a small Python script installed as ``flirt``,
  ``3dAllineate``, ``align_epi_anat.py``, ``antsRegistration``, ``bbregister``): the result in
  the state with Undo, the events, the messages, Stop, ``close()``, a failing program, a missing
  result, the questions, ``keepFiles``, the menu commands;
* the real programs, each test skipped with its reason when ``find_tool`` does not find the
  program: FLIRT's convention checked exactly with ``flirt -applyxfm`` on a linear ramp and its
  optimiser loosely; 3dAllineate with cardinal, oblique and mirrored headers; align_epi_anat.py
  on FreeSurfer's sample head; bbregister on FreeSurfer's fsaverage (its LTA convention exactly
  with ``tkregister2_cmdl --regheader``); ANTs (not installed where this was written).

Every temporary folder of a run is made under pytest's ``tmp_path`` (``tempfile.tempdir`` is
pointed there).
"""

from __future__ import annotations

import gzip
import itertools
import json
import os
import shlex
import struct
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np
import pytest

from mrpytools.align import external as E
from mrpytools.align import manual
from mrpytools.align import numerics as nm
from mrpytools.align.state import MENU_TAGS, new_state
from mrpytools.core.paramsinfo import defaults_of, parse_params_info
from mrpytools.io import nifti
from mrpytools.io.freesurfer import load_mgh
from mrpytools.io.matfile import MatStruct

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

LPS = np.diag([-1.0, -1.0, 1.0, 1.0])
POINTS = np.array([[0, 0, 0, 1], [7, 0, 0, 1], [0, 5, 0, 1], [0, 0, 3, 1.0]]).T   # 4 voxels


# ----------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def scratch(tmp_path, monkeypatch):
    """The runs' temporary folders go under tmp_path; no program found is remembered from one
    test to the next."""
    folder = tmp_path / "scratch"
    folder.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(folder))
    E.clear_tool_cache()
    yield folder
    E.clear_tool_cache()


def rot(axis, degrees):
    t = np.deg2rad(degrees)
    c, s = np.cos(t), np.sin(t)
    R = np.eye(4)
    i, j = [(1, 2), (0, 2), (0, 1)][axis]
    R[i, i], R[j, j], R[i, j], R[j, i] = c, c, -s, s
    return R


def rigid(rx, ry, rz, tx, ty, tz, centre=(0, 0, 0)):
    """A rotation about ``centre`` (degrees about x, y, z) followed by a translation (mm)."""
    to, back, shift = np.eye(4), np.eye(4), np.eye(4)
    to[:3, 3] = -np.asarray(centre, float)
    back[:3, 3] = centre
    shift[:3, 3] = [tx, ty, tz]
    return shift @ back @ rot(0, rx) @ rot(1, ry) @ rot(2, rz) @ to


def frame(R, vox, shape, centre=(0, 0, 0)):
    """A NIfTI frame: the rotation ``R`` (4x4; mirrored for a negative determinant) times the
    voxel sizes, the centre voxel ``(n - 1) / 2`` at ``centre`` (mm)."""
    M = np.eye(4)
    M[:3, :3] = np.asarray(R, float)[:3, :3] * np.asarray(vox, float)
    M[:3, 3] = np.asarray(centre, float) - M[:3, :3] @ ((np.asarray(shape, float) - 1) / 2)
    return M


MIRROR = np.diag([-1.0, 1.0, 1.0, 1.0])
OBLIQUE = rigid(12, -9, 17, 0, 0, 0)
TILTED = rigid(-20, 5, 8, 0, 0, 0)


def header(M, vox, qcode=1.0, scode=1.0, sform=None):
    pd = np.ones((8, 1))
    pd[1:4, 0] = vox
    return MatStruct(qform44=np.array(M, float), sform44=np.array(M if sform is None else sform,
                                                                    float),
                     qform_code=float(qcode), sform_code=float(scode), pixdim=pd)


def make_state(volume, source, G_d, vox_d, vox_s, xform, H_s=None):
    """A state with the two volumes 'loaded': the destination's header ``G_d``, the alignment
    ``xform``; counts the refreshes."""
    st = new_state()
    st.refreshes = 0

    def hook(s):
        s.refreshes += 1
    st.refresh_hook = hook
    st.volume, st.inplanes = volume, source
    st.vol_size, st.inplane_size = volume.shape, source.shape
    st.volume_voxel_size = np.array(vox_d, float)
    st.inplane_voxel_size = np.array(vox_s, float)
    st.volume_hdr = header(G_d, vox_d)
    st.inplane_hdr = header(np.asarray(G_d) @ np.asarray(xform) if H_s is None else H_s, vox_s)
    st.xform = np.array(xform, float)
    return st


def corner_error(Xa, Xb, shape, G):
    """mm between where two xforms put the source's 8 corners (in the destination's frame)."""
    n = np.asarray(shape, float) - 1
    c = np.array([[i, j, k, 1.0] for i in (0, n[0]) for j in (0, n[1]) for k in (0, n[2])]).T
    d = (G @ Xa @ c - G @ Xb @ c)[:3]
    return float(np.sqrt((d ** 2).sum(0)).max())


def affine_from_points(a, b):
    """The 4x4 that takes the four points ``a`` (4x4, homogeneous columns) to ``b``."""
    return b @ np.linalg.inv(a)


def polar_by_eigen(B):
    """The orthogonal polar factor of B without an SVD: ``B (B'B)^(-1/2)``."""
    w, V = np.linalg.eigh(B.T @ B)
    return B @ (V @ np.diag(1 / np.sqrt(w)) @ V.T)


def drive(run, answers=None, on_event=None):
    """Step a run to its end; answers: {key: choice} (default: the default button)."""
    events = []
    while True:
        ev = run.step()
        events.append(ev)
        if on_event is not None:
            on_event(ev)
        if ev[0] == "question":
            run.answer((answers or {}).get(ev[1], ev[4]))
        elif ev[0] == "done":
            return events


def blur(v, n):
    k = np.array([1, 4, 6, 4, 1]) / 16.0
    for _ in range(n):
        v = nm.conv_xyz_sep(v, k, k, k, "repeat", "same")
    return v


def phantom(shape, seed=0):
    """A head-like volume: 'white' and 'gray' blobs inside an ellipsoid, a scalp, noise."""
    rng = np.random.default_rng(seed)
    coarse, fine = blur(rng.random(shape), 6), blur(rng.random(shape), 2)
    X, Y, Z = np.meshgrid(*[np.linspace(-1, 1, n) for n in shape], indexing="ij")
    r2 = X ** 2 / 0.75 + Y ** 2 / 0.9 + Z ** 2 / 0.8
    head, brain = r2 < 0.85, r2 < 0.62
    tissue = np.where((coarse - np.median(coarse[brain]))
                      + 0.6 * (fine - np.median(fine[brain])) > 0, 150.0, 95.0)
    v = np.where(brain, tissue, np.where(head, 40.0, 5.0))
    v = np.where(head & ~brain & (r2 > 0.78), 120.0, v)
    return np.abs(blur(v, 1) + 2.0 * rng.normal(size=shape))


PHANTOMS: dict = {}     # (shape, seed) -> the phantom, made once


def phantom_case(dest_R=None, src_R=None, truth=(3, -2, 2.5, 3, -4, 3.5), seed=1,
                 dshape=(96, 110, 90), dvox=(1.5, 1.5, 1.5), sshape=(64, 64, 24),
                 svox=(2.5, 2.5, 3.0), invert=False):
    """A destination phantom and a source cut out of it where a known rigid motion of the head
    (``truth``: degrees and mm) puts it: ``(state, true xform, G_d)``; the state's alignment is
    the one of the two headers (the motion not known)."""
    if (tuple(dshape), seed) not in PHANTOMS:
        PHANTOMS[(tuple(dshape), seed)] = phantom(dshape, seed)
    V = PHANTOMS[(tuple(dshape), seed)].copy()
    G_d = frame(np.eye(4) if dest_R is None else dest_R, dvox, dshape, (5, -8, 12))
    H_s = frame(np.eye(4) if src_R is None else src_R, svox, sshape, (5, -8, 14))
    true = np.linalg.solve(G_d, np.linalg.inv(rigid(*truth, centre=(5, -8, 12))) @ H_s)
    S = nm.interp_volume(V, true, sshape)
    S[np.isnan(S)] = 0
    if invert:
        S = np.where(S > 20, 200.0 - S, S)
    S = S + 2.0 * np.random.default_rng(seed + 10).normal(size=S.shape)
    st = make_state(V, S, G_d, dvox, svox, np.linalg.solve(G_d, H_s), H_s)
    return st, true, G_d


# ----------------------------------------------------------------------------------------------
# the frames
# ----------------------------------------------------------------------------------------------
def test_destination_frame_is_the_qform_else_the_sform_made_rigid_else_the_voxel_sizes():
    vox, shape = (1.0, 1.5, 2.0), (30, 20, 10)
    q = frame(OBLIQUE, vox, shape, (3, 4, 5))
    s = frame(TILTED, vox, shape, (-7, 0, 2))
    # the qform as it is, whatever the sform
    np.testing.assert_array_equal(E.destination_frame(header(q, vox, sform=s), vox, shape), q)
    # no qform code: the sform; one that is a rotation with the voxel sizes is kept
    got = E.destination_frame(header(q, vox, qcode=0, sform=s), vox, shape)
    np.testing.assert_allclose(got, s, atol=1e-12)
    # a sform that scales and shears: the nearest rotation with the true voxel sizes, the centre
    # voxel where the sform puts it, the handedness kept
    for hand in (np.eye(4), MIRROR):
        skew = np.eye(4)
        skew[0, 1], skew[1, 1], skew[2, 0] = 0.05, 1.03, -0.02
        bad = skew @ frame(TILTED @ hand, vox, shape, (-7, 0, 2))
        got = E.destination_frame(header(q, vox, qcode=0, sform=bad), vox, shape)
        R = got[:3, :3] / np.array(vox)
        np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)
        assert np.sign(np.linalg.det(R)) == np.sign(np.linalg.det(bad[:3, :3]))
        np.testing.assert_allclose(R, polar_by_eigen(bad[:3, :3] / np.array(vox)), atol=1e-12)
        centre = np.append((np.array(shape) - 1) / 2, 1)
        np.testing.assert_allclose(got @ centre, bad @ centre, atol=1e-12)
    # neither code, or no header at all: the voxel sizes
    for hdr in (header(q, vox, qcode=0, scode=0), None, MatStruct()):
        np.testing.assert_array_equal(E.destination_frame(hdr, vox, shape), np.diag([*vox, 1.0]))


def test_nearest_rigid_pose_keeps_a_rigid_frame_and_the_centre_voxel():
    vox, shape = (2.5, 2.5, 3.0), (64, 48, 20)
    for hand in (np.eye(4), MIRROR):
        H = frame(TILTED @ hand, vox, shape, (10, -20, 30))
        np.testing.assert_allclose(E.nearest_rigid_pose(H, vox, shape), H, atol=1e-12)
    stretch = np.diag([1.04, 0.97, 1.0, 1.0])
    A = rigid(0, 0, 0, 1, 2, 3) @ OBLIQUE @ stretch @ frame(np.eye(4), vox, shape)
    H = E.nearest_rigid_pose(A, vox, shape)
    np.testing.assert_allclose(H[:3, :3] / np.array(vox), OBLIQUE[:3, :3], atol=1e-12)
    centre = np.append((np.array(shape) - 1) / 2, 1)
    np.testing.assert_allclose(H @ centre, A @ centre, atol=1e-12)
    # how far the two are apart at the corners: by hand for the corner (63, 47, 19)
    half = (np.array(shape) - 1) / 2 * np.array(vox)
    assert E.corner_displacement(H, A, shape) == pytest.approx(
        np.linalg.norm(half * [0.04, 0.03, 0.0]), abs=1e-9)


def test_alignment_frames_of_a_state():
    vox_d, vox_s = (1.0, 1.0, 1.0), (2.0, 2.0, 3.0)
    vol, src = np.zeros((40, 50, 30)), np.zeros((16, 20, 8))
    G_d = frame(OBLIQUE, vox_d, vol.shape, (1, 2, 3))
    H_s = frame(TILTED, vox_s, src.shape, (4, 0, -2))
    st = make_state(vol, src, G_d, vox_d, vox_s, np.linalg.solve(G_d, H_s))
    f = E.alignment_frames(st)
    assert f.shape_s == (16, 20, 8) and f.shape_d == (40, 50, 30)
    np.testing.assert_array_equal(f.G_d, G_d)
    np.testing.assert_allclose(f.H, H_s, atol=1e-10)
    assert f.rigid and f.misfit < 1e-10
    # the alignment in force is guiXform * xform
    st.gui_xform = np.linalg.solve(G_d, rigid(0, 0, 4, 1, 0, 0) @ G_d)
    f = E.alignment_frames(st)
    np.testing.assert_allclose(f.X0, st.gui_xform @ st.xform)
    np.testing.assert_allclose(f.H, rigid(0, 0, 4, 1, 0, 0) @ H_s, atol=1e-10)
    assert f.rigid
    # a 9-parameter alignment is not rigid: the frame is the nearest rigid one
    st.gui_xform = np.eye(4)
    st.xform = np.linalg.solve(G_d, H_s @ np.diag([1.03, 1.0, 0.98, 1.0]))
    f = E.alignment_frames(st)
    assert not f.rigid and f.misfit == pytest.approx(
        np.linalg.norm([15 * 2 * 0.03, 0, 7 * 3 * 0.02]) / 2, rel=0.2)
    # voxel sizes from the header when the state has none; 1 mm without either
    st.inplane_voxel_size = None
    np.testing.assert_array_equal(E.alignment_frames(st).vox_s, vox_s)
    st.inplane_hdr = None
    np.testing.assert_array_equal(E.alignment_frames(st).vox_s, [1, 1, 1])
    # no header: the destination's mm are its voxel sizes
    st.volume_hdr = None
    np.testing.assert_array_equal(E.alignment_frames(st).G_d, np.eye(4))
    st.xform = np.zeros((4, 4))
    with pytest.raises(ValueError, match="cannot be inverted"):
        E.alignment_frames(st)


def test_a_manual_rotation_of_a_destination_with_anisotropic_voxels_is_not_rigid_in_mm():
    """mrAlign's rotation fields turn the alignment in the destination's *voxels*: with voxels
    of 1 x 1 x 2 mm that is a shear in mm, which a 6-parameter run by a program says (it asks
    only after an alignment computed with scaling)."""
    vox_d, vox_s = (1.0, 1.0, 2.0), (2.0, 2.0, 2.0)
    vol, src = np.zeros((60, 60, 30)), np.zeros((20, 20, 20))
    G_d = frame(np.eye(4), vox_d, vol.shape)
    st = make_state(vol, src, G_d, vox_d, vox_s, np.linalg.solve(G_d, frame(np.eye(4), vox_s,
                                                                           src.shape)))
    assert E.alignment_frames(st).rigid
    st.gui.set_values("rot", [10, 0, 0])
    st.gui_xform = manual.get_gui_xform(st)
    f = E.alignment_frames(st)
    assert not f.rigid and f.misfit > 1.0


def test_nearest_cardinal_and_the_cardinal_frame():
    rng = np.random.default_rng(3)
    for trial in range(40):
        R = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        P = E.nearest_cardinal(R)
        # a signed permutation of R's handedness ...
        assert sorted(np.abs(P).sum(0)) == [1, 1, 1] and sorted(np.abs(P).sum(1)) == [1, 1, 1]
        assert np.linalg.det(P) * np.linalg.det(R) > 0
        # ... and none of the 48 signed permutations of that handedness is nearer
        best = max(np.sum(Q * R) for Q in (np.array([[s[c] * (perm[c] == r) for c in range(3)]
                                                     for r in range(3)], float)
                                           for perm in itertools.permutations(range(3))
                                           for s in itertools.product((1, -1), repeat=3))
                   if np.linalg.det(Q) * np.linalg.det(R) > 0)
        assert np.sum(P * R) == pytest.approx(best, abs=1e-12)
    vox, shape = (2.0, 2.5, 3.0), (20, 30, 12)
    H = frame(rot(2, 100) @ rot(0, 9) @ MIRROR, vox, shape, (5, 6, 7))
    H0 = E.cardinal_frame(H, vox, shape)
    # about 90 degrees about z, mirrored: x -> +y mirrored to -y ..., each axis one world axis
    np.testing.assert_allclose(np.abs(H0[:3, :3]), [[0, 2.5, 0], [2.0, 0, 0], [0, 0, 3.0]],
                               atol=1e-12)
    assert np.linalg.det(H0[:3, :3]) < 0 and E.is_cardinal(H0) and not E.is_cardinal(H)
    centre = np.append((np.array(shape) - 1) / 2, 1)
    np.testing.assert_allclose(H0 @ centre, H @ centre, atol=1e-12)
    # a frame that is cardinal already is its own cardinal frame
    np.testing.assert_allclose(E.cardinal_frame(H0, vox, shape), H0, atol=1e-12)


def test_is_cardinal_and_snap_cardinal():
    vox, shape = (1.0, 1.0, 1.5), (100, 80, 60)
    C = frame(rot(0, 90) @ MIRROR, vox, shape, (1, 2, 3))
    assert E.is_cardinal(C)
    nearly = rot(1, np.rad2deg(0.5e-4)) @ C               # 0.5e-4 rad off: still "plumb"
    assert E.is_cardinal(nearly) and not E.is_cardinal(rot(1, np.rad2deg(3e-4)) @ C)
    snapped = E.snap_cardinal(nearly, shape)
    D = snapped[:3, :3] / np.array(vox)
    assert set(np.unique(np.abs(D))) == {0.0, 1.0}          # exactly along the axes
    centre = np.append((np.array(shape) - 1) / 2, 1)
    np.testing.assert_allclose(snapped @ centre, nearly @ centre, atol=1e-12)
    np.testing.assert_allclose(snapped, C, atol=1e-2)


def test_cardinal_grid_covers_the_volume_at_its_own_voxel_sizes():
    vox, shape = (1.0, 1.5, 2.0), (40, 30, 20)
    M = frame(rot(2, 25) @ rot(0, -10) @ rot(1, 95), vox, shape, (10, 0, -5))
    grid, size = E.cardinal_grid(M, shape)
    assert E.is_cardinal(grid, 1e-12)
    # the grid's voxel sizes are the volume's, each along the world axis its own axis is nearest
    np.testing.assert_allclose(np.sqrt((grid[:3, :3] ** 2).sum(0)), vox)
    # every corner of the volume is inside the grid's box, which is not a voxel larger than
    # needed
    n = np.array(shape) - 1
    corners = np.array([[i, j, k, 1.0] for i in (0, n[0]) for j in (0, n[1])
                        for k in (0, n[2])]).T
    inside = np.linalg.solve(grid, M @ corners)[:3]
    assert np.all(inside >= -1e-9) and np.all(inside.max(1) <= np.array(size) - 1 + 1e-9)
    assert np.all(inside.min(1) < 1e-9) and np.all(inside.max(1) > np.array(size) - 2)
    # limited to a box (world mm): the part of the bounding box inside it
    world = (M @ corners)[:3]
    lo, hi = world.min(1), world.max(1)
    box = (lo + [4, -100, 6], hi - [3, -100, 0])
    grid2, size2 = E.cardinal_grid(M, shape, box)
    ends = (grid2 @ np.array([[0, 0, 0, 1], [size2[0] - 1, size2[1] - 1, size2[2] - 1, 1.0]]).T)
    got_lo, got_hi = ends[:3].min(1), ends[:3].max(1)
    np.testing.assert_allclose(got_lo, np.minimum(lo + [4, 0, 6], got_lo), atol=1e-9)
    assert np.all(got_lo >= lo + [4, 0, 6] - 2.0) and np.all(got_lo <= lo + [4, 0, 6] + 2.0)
    assert np.all(got_hi >= hi - [3, 0, 0] - 1e-9) and np.all(got_hi <= hi - [3, 0, 0] + 2.0)
    # a box that misses the volume altogether: the whole bounding box
    grid3, size3 = E.cardinal_grid(M, shape, (hi + 50, hi + 60))
    np.testing.assert_array_equal(grid3, grid)
    assert size3 == size


def test_resample_volume_is_trilinear_in_the_frames_and_zero_outside():
    vox, shape = (1.0, 1.5, 2.0), (24, 20, 16)
    M = frame(OBLIQUE, vox, shape, (3, -2, 1))
    a, b = np.array([0.7, -1.1, 0.4]), 50.0
    idx = np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"), -1)
    vol = (idx @ M[:3, :3].T + M[:3, 3]) @ a + b            # linear in the world's mm
    grid, size = E.cardinal_grid(M, shape)
    out = E.resample_volume(vol, M, grid, size)
    assert out.dtype == np.float32 and out.shape == size
    gidx = np.stack(np.meshgrid(*[np.arange(n) for n in size], indexing="ij"), -1)
    world = gidx @ grid[:3, :3].T + grid[:3, 3]
    inside = np.linalg.solve(M, np.concatenate([world, np.ones(size + (1,))], -1)
                             .reshape(-1, 4).T)[:3].T.reshape(size + (3,))
    ok = np.all((inside >= 0) & (inside <= np.array(shape) - 1), axis=-1)
    assert 0.2 < ok.mean() < 0.9
    np.testing.assert_allclose(out[ok], (world @ a + b)[ok], atol=1e-3)    # exact for a ramp
    far = np.any((inside < -1) | (inside > np.array(shape)), axis=-1)
    assert far.any() and np.all(out[far] == 0)
    # a NaN voxel counts as 0 (it does not spread NaN to its neighbours' samples)
    vol2 = vol.copy()
    vol2[5, 5, 5] = np.nan
    assert np.all(np.isfinite(E.resample_volume(vol2, M, grid, size)))


# ----------------------------------------------------------------------------------------------
# the conversions, each against the program's convention written out point by point
# ----------------------------------------------------------------------------------------------
def fsl_mm(index, vox, n_x, det):
    """FLIRT's own mm of a voxel: index times voxel size, the x index counted from the other
    end for a header with a positive determinant."""
    i, j, k = index[:3]
    return np.array([(n_x - 1 - i if det > 0 else i) * vox[0], j * vox[1], k * vox[2], 1.0])


@pytest.mark.parametrize("src_hand, dst_hand", [(1, 1), (1, -1), (-1, 1), (-1, -1)])
def test_flirt_conversion_round_trips_and_matches_fsl_coordinates(src_hand, dst_hand):
    vox_s, shape_s, vox_d, shape_d = (2.5, 2.5, 3.0), (64, 60, 24), (1.0, 1.5, 2.0), (90, 80, 70)
    H = frame(TILTED @ (MIRROR if src_hand < 0 else np.eye(4)), vox_s, shape_s, (4, 5, 6))
    G = frame(OBLIQUE @ (MIRROR if dst_hand < 0 else np.eye(4)), vox_d, shape_d, (1, 2, 3))
    X = np.linalg.solve(G, rigid(5, -3, 8, 2, -4, 6) @ H)
    F_s, F_d = E.fsl_frame(H, vox_s, shape_s), E.fsl_frame(G, vox_d, shape_d)
    # the frames: FLIRT's mm of four voxels, written out
    np.testing.assert_allclose(F_s @ POINTS, np.array(
        [fsl_mm(p, vox_s, shape_s[0], np.linalg.det(H[:3, :3])) for p in POINTS.T]).T, atol=1e-12)
    # the matrix FLIRT works with takes the source's FLIRT mm to the destination's
    M = E.flirt_init_matrix(X, F_s, F_d)
    a = np.array([fsl_mm(p, vox_s, shape_s[0], np.linalg.det(H[:3, :3])) for p in POINTS.T]).T
    b = np.array([fsl_mm(X @ p, vox_d, shape_d[0], np.linalg.det(G[:3, :3]))
                  for p in POINTS.T]).T
    np.testing.assert_allclose(M, affine_from_points(a, b), atol=1e-9)
    np.testing.assert_allclose(E.flirt_to_xform(M, F_s, F_d), X, atol=1e-9)
    # FLIRT's mm have one handedness whatever the headers' (that is what the count from the
    # other end is for): a rigid alignment is a proper rotation there, mirrored headers or not
    np.testing.assert_allclose(M[:3, :3].T @ M[:3, :3], np.eye(3), atol=1e-9)
    assert np.linalg.det(M[:3, :3]) == pytest.approx(1.0)


def test_afni_conversion_matches_dicom_coordinates():
    vox_s, shape_s, vox_d, shape_d = (2.5, 2.5, 3.0), (64, 60, 24), (1.0, 1.5, 2.0), (90, 80, 70)
    H0 = frame(rot(2, 90), vox_s, shape_s, (4, 5, 6))
    D0 = frame(rot(0, 90) @ MIRROR, vox_d, shape_d, (1, 2, 3))
    X = np.linalg.solve(D0, rigid(5, -3, 8, 2, -4, 6) @ H0)
    # 3dAllineate -base source -source destination: x_destination = M x_source in LPS mm
    a = LPS @ H0 @ POINTS
    b = LPS @ D0 @ X @ POINTS
    M = affine_from_points(a, b)
    np.testing.assert_allclose(E.xform_from_world(E.afni_to_world(M), H0, D0), X, atol=1e-9)
    # a destination file that is a resampled copy: its voxels -> the destination's, last
    other = rigid(0, 0, 0, 7, 8, 9) @ np.diag([2.0, 2.0, 2.0, 1.0])
    np.testing.assert_allclose(
        E.xform_from_world(E.afni_to_world(M), H0, D0, file_to_dst=other), other @ X, atol=1e-9)


@pytest.mark.parametrize("src_R, dst_R", [(np.eye(4), np.eye(4)), (MIRROR, np.eye(4)),
                                          (TILTED, OBLIQUE @ MIRROR)])
def test_itk_conversion_matches_itks_transform_of_points(src_R, dst_R):
    vox_s, shape_s, vox_d, shape_d = (2.5, 2.5, 3.0), (64, 60, 24), (1.0, 1.5, 2.0), (90, 80, 70)
    H = frame(src_R, vox_s, shape_s, (4, 5, 6))
    G = frame(dst_R, vox_d, shape_d, (1, 2, 3))
    X = np.linalg.solve(G, rigid(5, -3, 8, 2, -4, 6) @ np.diag([1.02, 1.0, 0.97, 1.0]) @ H)
    # ITK: p_moving = A (p_fixed - c) + c + t, the fixed image the destination, in LPS mm
    fixed = LPS @ G @ X @ POINTS
    moving = LPS @ H @ POINTS
    F = affine_from_points(fixed, moving)
    c = np.array([10.0, -20.0, 30.0])
    A = F[:3, :3]
    t = F[:3, 3] - c + A @ c
    for p_fixed, p_moving in zip(fixed.T, moving.T):
        np.testing.assert_allclose(A @ (p_fixed[:3] - c) + c + t, p_moving[:3], atol=1e-9)
    np.testing.assert_allclose(E.xform_from_world(E.itk_to_world(A, t, c), H, G), X, atol=1e-9)


def geometry(V, shape):
    """An LTA's volume geometry of the frame V (FreeSurfer's vox2ras)."""
    size = np.sqrt((V[:3, :3] ** 2).sum(0))
    mdc = V[:3, :3] / size
    return {"volume": np.array(shape, float), "voxelsize": size, "xras": mdc[:, 0],
            "yras": mdc[:, 1], "zras": mdc[:, 2],
            "cras": V[:3, :3] @ (np.array(shape, float) / 2) + V[:3, 3]}


def test_lta_conversion_of_both_types():
    vox_s, shape_s, vox_d, shape_d = (2.5, 2.5, 3.0), (72, 72, 36), (1.0, 1.0, 1.0), (64, 64, 64)
    H = frame(TILTED @ MIRROR, vox_s, shape_s, (4, 5, 6))
    V = frame(np.array([[-1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1.0]]), vox_d,
              (256, 256, 256))                              # orig.mgz: LIA, 1 mm
    G = frame(OBLIQUE, (0.8, 0.8, 1.2), shape_d, (1, 2, 3))    # the destination, same mm
    T = rigid(5, -3, 8, 2, -4, 6)                           # what bbregister found, in mm
    X = np.linalg.solve(G, T @ H)
    np.testing.assert_allclose(E.lta_geometry_frame(geometry(V, (256, 256, 256))), V, atol=1e-12)
    # type 0: the source file's voxels -> orig.mgz's voxels
    vox2vox = affine_from_points(POINTS, np.linalg.solve(V, T @ H @ POINTS))
    lta = {"type": 0, "matrix": vox2vox, "src": geometry(H, shape_s),
           "dst": geometry(V, (256, 256, 256))}
    np.testing.assert_allclose(E.lta_to_xform(lta, G), X, atol=1e-9)
    # ... without a geometry in the file: orig.mgz's frame given
    bare = {"type": 0, "matrix": vox2vox, "src": None, "dst": None}
    np.testing.assert_allclose(E.lta_to_xform(bare, G, orig_frame=V), X, atol=1e-9)
    with pytest.raises(ValueError, match="no destination geometry"):
        E.lta_to_xform(bare, G)
    # type 1: scanner mm -> scanner mm
    lta = {"type": 1, "matrix": T, "src": geometry(H, shape_s), "dst": None}
    np.testing.assert_allclose(E.lta_to_xform(lta, G), X, atol=1e-9)
    np.testing.assert_allclose(E.lta_to_xform({"type": 1, "matrix": T, "src": None, "dst": None},
                                              G, src_frame=H), X, atol=1e-9)
    # ... the frame the source file was written with counts, not how the LTA describes the
    # volume (a matrix between mm does not depend on that): another geometry in the file
    other = {"type": 1, "matrix": T, "src": geometry(H @ np.diag([0.5, 0.5, 0.5, 1.0]),
                                                      [2 * n for n in shape_s]), "dst": None}
    np.testing.assert_allclose(E.lta_to_xform(other, G, src_frame=H), X, atol=1e-9)
    with pytest.raises(ValueError, match="no source geometry"):
        E.lta_to_xform({"type": 1, "matrix": T, "src": None, "dst": None}, G)
    with pytest.raises(ValueError, match="type 14"):
        E.lta_to_xform({"type": 14, "matrix": T, "src": None, "dst": None}, G)


# ----------------------------------------------------------------------------------------------
# the files' readers
# ----------------------------------------------------------------------------------------------
def test_read_flirt_matrix(tmp_path):
    p = tmp_path / "out.mat"
    p.write_text("1 0 0 2.5  \n0 1 0 -3  \n0 0 1 4e-1  \n0 0 0 1  \n")
    np.testing.assert_array_equal(E.read_flirt_matrix(p), [[1, 0, 0, 2.5], [0, 1, 0, -3],
                                                           [0, 0, 1, 0.4], [0, 0, 0, 1]])
    p.write_text("1 0 0 2.5\n0 1 0 -3\n")
    with pytest.raises(ValueError, match="8 numbers"):
        E.read_flirt_matrix(p)
    p.write_text("Could not open matrix file\n")
    with pytest.raises(ValueError, match="not a FLIRT matrix"):
        E.read_flirt_matrix(p)
    with pytest.raises(OSError):
        E.read_flirt_matrix(tmp_path / "missing.mat")


def test_read_aff12(tmp_path):
    p = tmp_path / "out.aff12.1D"
    p.write_text("# 3dAllineate matrices (DICOM-to-DICOM, row-by-row):\n"
                 "      1 0 0 2.5   0 1 0 -3   0 0 1 0.4\n"
                 "      9 9 9 9 9 9 9 9 9 9 9 9\n")
    np.testing.assert_array_equal(E.read_aff12(p), [[1, 0, 0, 2.5], [0, 1, 0, -3],
                                                    [0, 0, 1, 0.4], [0, 0, 0, 1]])
    p.write_text("# only a comment\n\n")
    with pytest.raises(ValueError, match="no matrix"):
        E.read_aff12(p)
    p.write_text("1 0 0 2.5 0 1 0 -3\n")
    with pytest.raises(ValueError, match="8 numbers"):
        E.read_aff12(p)
    p.write_text("** FATAL ERROR\n")
    with pytest.raises(ValueError, match="not an aff12.1D"):
        E.read_aff12(p)


def lta_text(matrix, kind, src=None, dst=None):
    """An LTA file as FreeSurfer writes it (tkregister2_cmdl --ltaout)."""
    names = {0: "LINEAR_VOX_TO_VOX", 1: "LINEAR_RAS_TO_RAS"}
    lines = ["# transform file written by a test", f"type      = {kind} # {names.get(kind, '')}",
             "nxforms   = 1", "mean      = 0.0000 0.0000 0.0000", "sigma     = 1.0000", "1 4 4"]
    lines += [" ".join(f"{v:.15e}" for v in row) for row in matrix]
    for which, g in (("src", src), ("dst", dst)):
        lines.append(f"{which} volume info")
        if g is None:
            lines.append("valid = 0  # volume info invalid")
            continue
        lines += ["valid = 1  # volume info valid", f"filename = /somewhere/{which}.nii",
                  "volume = " + " ".join(str(int(v)) for v in g["volume"])]
        lines += [f"{k:<9} = " + " ".join(f"{v:.15e}" for v in g[k])
                  for k in ("voxelsize", "xras", "yras", "zras", "cras")]
    return "\n".join(lines + ["subject fake", "fscale 0.150000", ""])


def test_read_lta(tmp_path):
    H = frame(TILTED, (2.5, 2.5, 3.0), (72, 72, 36), (4, 5, 6))
    V = frame(np.array([[-1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1.0]]),
              (1, 1, 1), (256, 256, 256))
    M = np.linalg.solve(V, H)
    p = tmp_path / "out.lta"
    p.write_text(lta_text(M, 0, geometry(H, (72, 72, 36)), geometry(V, (256, 256, 256))))
    lta = E.read_lta(p)
    assert lta["type"] == 0 and lta["subject"] == "fake"
    np.testing.assert_allclose(lta["matrix"], M, rtol=1e-14)
    np.testing.assert_array_equal(lta["src"]["volume"], [72, 72, 36])
    np.testing.assert_allclose(E.lta_geometry_frame(lta["src"]), H, atol=1e-10)
    np.testing.assert_allclose(E.lta_geometry_frame(lta["dst"]), V, atol=1e-10)
    # a geometry that is not valid is no geometry; type 1
    p.write_text(lta_text(M, 1))
    lta = E.read_lta(p)
    assert lta["type"] == 1 and lta["src"] is None and lta["dst"] is None
    # not an LTA; a matrix cut short; a geometry without its numbers
    p.write_text("ERROR: could not open file\n")
    with pytest.raises(ValueError, match="not an LTA"):
        E.read_lta(p)
    p.write_text("type = 0\nnxforms = 1\n1 4 4\n1 0 0 0\n0 1 0 0\n")
    with pytest.raises(ValueError, match="4 rows of 4"):
        E.read_lta(p)
    p.write_text(lta_text(M, 0).replace("valid = 0  # volume info invalid",
                                        "valid = 1\nvolume = 72 72 36", 1))
    with pytest.raises(ValueError, match="incomplete"):
        E.read_lta(p)


def write_mat_v4(path, variables, order="<", precision=0, imaginary=False):
    """A MATLAB Level-4 MAT-file, written from its definition: per variable five int32 (type,
    rows, columns, imaginary flag, name length with its NUL), the name, the numbers column by
    column."""
    code = {0: "d", 1: "f", 2: "i", 3: "h", 4: "H", 5: "B"}[precision]
    with open(path, "wb") as f:
        for name, value in variables:
            a = np.atleast_2d(np.asarray(value, float))
            mopt = (1000 if order == ">" else 0) + 10 * precision
            f.write(struct.pack(order + "5i", mopt, a.shape[0], a.shape[1], int(imaginary),
                                len(name) + 1))
            f.write(name.encode("ascii") + b"\0")
            numbers = [float(v) if precision < 2 else int(v) for v in a.ravel(order="F")]
            for _part in range(2 if imaginary else 1):
                f.write(struct.pack(order + code * a.size, *numbers))


def test_read_mat_v4(tmp_path):
    p = tmp_path / "t.mat"
    a = np.array([[1.5, -2.0, 3.25], [4.0, 5.0, 6.0]])
    for order in "<>":
        write_mat_v4(p, [("first", a), ("x", [[7.0]]), ("empty", np.zeros((0, 0)))], order)
        got = E.read_mat_v4(p)
        assert list(got) == ["first", "x", "empty"]
        np.testing.assert_array_equal(got["first"], a)
        assert got["x"].shape == (1, 1) and got["x"][0, 0] == 7 and got["empty"].shape == (0, 0)
    for precision in (1, 2, 3, 4, 5):
        whole = np.array([[1, 2, 3], [4, 5, 200]])
        write_mat_v4(p, [("v", whole)], precision=precision)
        np.testing.assert_array_equal(E.read_mat_v4(p)["v"], whole)
    write_mat_v4(p, [("z", a), ("after", [[1.0, 2.0]])], imaginary=True)   # (the real parts)
    got = E.read_mat_v4(p)
    np.testing.assert_array_equal(got["z"], a)
    np.testing.assert_array_equal(got["after"], [[1.0, 2.0]])
    # what is not a Level-4 file
    p.write_bytes(b"MATLAB 5.0 MAT-file, Platform: MACI64" + b" " * 100)
    with pytest.raises(ValueError, match="Level-5"):
        E.read_mat_v4(p)
    p.write_bytes(b"#Insight Transform File V1.0\n#Transform 0\n")
    with pytest.raises(ValueError, match="not a MATLAB Level-4"):
        E.read_mat_v4(p)
    write_mat_v4(p, [("first", a)])
    whole_file = p.read_bytes()
    p.write_bytes(whole_file[:-8])
    with pytest.raises(ValueError, match="cut short"):
        E.read_mat_v4(p)
    p.write_bytes(whole_file + b"\0\0\0")
    with pytest.raises(ValueError, match="cut short"):
        E.read_mat_v4(p)
    p.write_bytes(struct.pack("<5i", 2000, 1, 1, 0, 2) + b"v\0" + struct.pack("<d", 1.0))
    with pytest.raises(ValueError, match="not a MATLAB Level-4"):      # (VAX numbers)
        E.read_mat_v4(p)


def test_read_itk_affine(tmp_path):
    p = tmp_path / "out_0GenericAffine.mat"
    params = np.arange(1.0, 13.0)
    for name, precision in (("AffineTransform_double_3_3", 0), ("AffineTransform_float_3_3", 1),
                            ("MatrixOffsetTransformBase_double_3_3", 0)):
        write_mat_v4(p, [(name, params.reshape(-1, 1)), ("fixed", [[10.0], [-20.0], [30.0]])],
                     precision=precision)
        A, t, c = E.read_itk_affine(p)
        np.testing.assert_array_equal(A, [[1, 2, 3], [4, 5, 6], [7, 8, 9]])   # row by row
        np.testing.assert_array_equal(t, [10, 11, 12])
        np.testing.assert_array_equal(c, [10, -20, 30])
    centre3 = ("fixed", np.zeros((3, 1)))
    write_mat_v4(p, [("Euler3DTransform_double_3_3", np.zeros((6, 1))), centre3])
    with pytest.raises(ValueError, match=r"Euler3DTransform_double_3_3 \(6 numbers\), fixed"):
        E.read_itk_affine(p)
    write_mat_v4(p, [("AffineTransform_double_2_2", np.zeros((6, 1))), centre3])
    with pytest.raises(ValueError, match="no 3-D affine transform"):
        E.read_itk_affine(p)
    write_mat_v4(p, [("AffineTransform_double_3_3", params.reshape(-1, 1))])
    with pytest.raises(ValueError, match="no 3-D affine transform"):
        E.read_itk_affine(p)


def test_write_volume_is_float32_without_nan_and_with_the_frame_in_both_forms(tmp_path):
    vox, shape = (2.5, 2.5, 3.0), (6, 5, 4)
    data = np.arange(120, dtype=float).reshape(shape)
    data[1, 2, 3], data[0, 0, 0], data[5, 4, 3] = np.nan, np.inf, -np.inf
    for hand in (np.eye(4), MIRROR):
        M = frame(TILTED @ hand, vox, shape, (10, -20, 30))
        held, pixdim = E.write_volume(tmp_path / "v.nii", data, M)
        back, hdr = nifti.read_nifti(str(tmp_path / "v.nii"))[:2]
        # the file is float32 (NIfTI datatype 16, 32 bits; read_nifti answers in double)
        assert int(np.ravel(hdr.datatype)[0]) == 16 and int(np.ravel(hdr.bitpix)[0]) == 32
        assert np.asarray(back).shape == shape
        expected = data.copy()
        expected[~np.isfinite(expected)] = 0
        np.testing.assert_array_equal(np.asarray(back), expected.astype(np.float32))
        assert float(np.ravel(hdr.qform_code)[0]) == 1 and float(np.ravel(hdr.sform_code)[0]) == 1
        np.testing.assert_allclose(np.asarray(hdr.qform44, float), M, atol=1e-4)
        np.testing.assert_allclose(np.asarray(hdr.sform44, float), M, atol=1e-5)
        # what is returned is what the file holds (float32), not what was asked for
        np.testing.assert_array_equal(held, np.asarray(hdr.sform44, float))
        np.testing.assert_array_equal(pixdim, np.ravel(hdr.pixdim)[1:4])
        np.testing.assert_allclose(pixdim, vox, rtol=1e-6)
    assert not np.isnan(data[0, 0, 0]) and np.isnan(data[1, 2, 3])     # (the input untouched)
    # a frame a qform cannot hold is refused instead of being written wrong
    sheared = frame(np.eye(4), vox, shape)
    sheared[0, 1] = 0.5
    with pytest.raises(ValueError, match="cannot hold this frame"):
        E.write_volume(tmp_path / "w.nii", data, sheared)
    with pytest.raises(ValueError, match="3-D"):
        E.write_volume(tmp_path / "w.nii", data[0], frame(np.eye(4), vox, shape))


# ----------------------------------------------------------------------------------------------
# the command lines
# ----------------------------------------------------------------------------------------------
def test_flirt_command():
    files = ["flirt", "-in", "s.nii", "-ref", "d.nii", "-omat", "o.mat", "-init", "i.mat"]
    assert E.flirt_command("flirt", "s.nii", "d.nii", "o.mat", "i.mat") == files + [
        "-dof", "6", "-cost", "corratio", "-searchcost", "corratio", "-nosearch"]
    assert E.flirt_command("flirt", "s.nii", "d.nii", "o.mat", "i.mat", 12, "normmi", "moderate",
                           ["-interp", "sinc"]) == files + [
        "-dof", "12", "-cost", "normmi", "-searchcost", "normmi", "-searchrx", "-20", "20",
        "-searchry", "-20", "20", "-searchrz", "-20", "20", "-interp", "sinc"]
    assert E.flirt_command("flirt", "s.nii", "d.nii", "o.mat", "i.mat", 7, "leastsq",
                           "full") == files + ["-dof", "7", "-cost", "leastsq", "-searchcost",
                                               "leastsq"]
    with pytest.raises(ValueError, match="search 'wide'"):
        E.flirt_command("flirt", "s.nii", "d.nii", "o.mat", "i.mat", search="wide")


def test_allineate_command():
    files = ["3dAllineate", "-base", "s.nii", "-source", "d.nii", "-1Dmatrix_save", "o.aff12.1D"]
    assert E.allineate_command("3dAllineate", "s.nii", "d.nii", "o.aff12.1D") == files + [
        "-warp", "shift_rotate", "-cost", "lpa+ZZ", "-source_automask+4", "-onepass"]
    assert E.allineate_command("3dAllineate", "s.nii", "d.nii", "o.aff12.1D", 9, "nmi",
                               "medium") == files + ["-warp", "shift_rotate_scale", "-cost",
                                                     "nmi", "-twopass"]
    assert E.allineate_command("3dAllineate", "s.nii", "d.nii", "o.aff12.1D", 12, "lpc", "large",
                               ["-nmatch", "50%"]) == files + [
        "-warp", "affine_general", "-cost", "lpc", "-source_automask+4", "-twopass", "-maxrot",
        "45", "-maxshf", "40", "-nmatch", "50%"]
    with pytest.raises(KeyError):
        E.allineate_command("3dAllineate", "s.nii", "d.nii", "o.aff12.1D", 7)


def test_align_epi_anat_command():
    fixed = ["python", "aea.py", "-anat", "d.nii", "-epi", "s.nii", "-epi_base", "0", "-volreg",
             "off", "-tshift", "off", "-deoblique", "off", "-suffix", "_al"]
    assert E.align_epi_anat_command("python", "aea.py", "s.nii", "d.nii") == fixed + [
        "-anat_has_skull", "yes", "-epi_strip", "3dAutomask", "-cost", "lpc+ZZ", "-rigid_body"]
    assert E.align_epi_anat_command("python", "aea.py", "s.nii", "d.nii", 9, "lpc", "medium",
                                    False, "3dSkullStrip") == fixed + [
        "-anat_has_skull", "no", "-epi_strip", "3dSkullStrip", "-cost", "lpc", "-Allineate_opts",
        "-weight_frac 1.0 -maxrot 6 -maxshf 10 -warp srs -source_automask+4", "-big_move"]
    assert E.align_epi_anat_command("python", "aea.py", "s.nii", "d.nii", 12, "nmi", "large",
                                    True, "None", ["-master_anat", "SOURCE"]) == fixed + [
        "-anat_has_skull", "yes", "-epi_strip", "None", "-cost", "nmi", "-large_move",
        "-master_anat", "SOURCE"]
    with pytest.raises(ValueError, match="7 degrees of freedom"):
        E.align_epi_anat_command("python", "aea.py", "s.nii", "d.nii", 7)


def test_bbregister_command():
    assert E.bbregister_command("bbregister", "bert", "/subjects", "s.nii", "o.lta", "tmp") == [
        "bbregister", "--s", "bert", "--sd", "/subjects", "--mov", "s.nii", "--init-header",
        "--t2", "--6", "--lta", "o.lta", "--tmp", "tmp"]
    assert E.bbregister_command("bbregister", "bert", "/subjects", "s.nii", "o.lta", "tmp", 12,
                                "t1", "coreg", ["--threads", "4"]) == [
        "bbregister", "--s", "bert", "--sd", "/subjects", "--mov", "s.nii", "--init-coreg",
        "--t1", "--12", "--lta", "o.lta", "--tmp", "tmp", "--threads", "4"]
    for wrong in ({"dof": 7}, {"contrast": "bold"}, {"init": "fsl"}):
        with pytest.raises(ValueError, match="FreeSurfer bbregister"):
            E.bbregister_command("bbregister", "bert", "/subjects", "s.nii", "o.lta", "tmp",
                                 **wrong)


def test_ants_command():
    start = ["antsRegistration", "-d", "3", "--float", "0", "-o", "out_", "-n", "Linear", "-w",
             "[0.005,0.995]", "-u", "0", "-z", "1"]
    levels = ["-c", "[1000x500x250x100,1e-6,10]", "-f", "8x4x2x1", "-s", "3x2x1x0vox"]
    mi = "MI[d.nii,s.nii,1,32,Regular,0.25]"          # the destination fixed, the source moving
    assert E.ants_command("antsRegistration", "s.nii", "d.nii", "out_") == (
        start + ["-t", "Rigid[0.1]", "-m", mi] + levels + ["-v", "1"])
    mattes = "Mattes[d.nii,s.nii,1,32,Regular,0.25]"
    assert E.ants_command("antsRegistration", "s.nii", "d.nii", "out_", 7, "Mattes") == (
        start + ["-t", "Rigid[0.1]", "-m", mattes] + levels
        + ["-t", "Similarity[0.1]", "-m", mattes] + levels + ["-v", "1"])
    cc = "CC[d.nii,s.nii,1,4,Regular,0.25]"
    assert E.ants_command("antsRegistration", "s.nii", "d.nii", "out_", 12, "CC",
                          ["--verbose"]) == (
        start + ["-t", "Rigid[0.1]", "-m", cc] + levels + ["-t", "Affine[0.1]", "-m", cc]
        + levels + ["-v", "1", "--verbose"])
    with pytest.raises(KeyError):
        E.ants_command("antsRegistration", "s.nii", "d.nii", "out_", 9)


# ----------------------------------------------------------------------------------------------
# the methods and their parameters
# ----------------------------------------------------------------------------------------------
def test_methods_are_the_menus_items_in_their_order():
    assert list(E.METHODS) == ["ants", "afni", "flirt", "bbregister"]
    labels = [m["label"] for m in E.METHODS.values()]
    assert labels == ["ANTs", "AFNI", "FSL FLIRT", "FreeSurfer bbregister"]
    assert [m["title"] for m in E.METHODS.values()] == ["Compute Alignment with " + label
                                                        for label in labels]
    tags = [tag for tag, *_ in MENU_TAGS["externalAlignmentMenu"][1]]
    assert list(E.MENU_COMMANDS) == tags == [key + "AlignmentMenuItem" for key in E.METHODS]
    assert set(E.TOOLS) == set(E.METHODS)
    assert {m: E.METHODS[m]["dof"] for m in E.METHODS} == {
        "ants": (6, 7, 12), "afni": (6, 9, 12), "flirt": (6, 7, 9, 12), "bbregister": (6, 9, 12)}


def test_default_params_follow_the_states_options():
    st = new_state()                    # Rigid-body alignment on, Reverse Contrast off
    assert E.default_params(st, "flirt") == {
        "dof": 6, "cost": "corratio", "search": "none", "extraOptions": "", "keepFiles": False}
    assert E.default_params(st, "ants") == {"dof": 6, "cost": "MI", "extraOptions": "",
                                            "keepFiles": False}
    assert E.default_params(st, "afni") == {
        "program": "3dAllineate", "dof": 6, "cost": "lpa+ZZ", "search": "small",
        "anatHasSkull": True, "epiStrip": "3dAutomask", "extraOptions": "", "keepFiles": False}
    assert E.default_params(st, "bbregister") == {
        "subject": "", "contrast": "t1", "dof": 6, "init": "header", "extraOptions": "",
        "keepFiles": False}
    # the dialog's order
    assert list(E.default_params(st, "afni")) == ["program", "dof", "cost", "search",
                                                  "anatHasSkull", "epiStrip", "extraOptions",
                                                  "keepFiles"]
    assert list(E.default_params(st, "bbregister")) == ["subject", "contrast", "dof", "init",
                                                        "extraOptions", "keepFiles"]
    # not rigid: the method's smallest other choice; Reverse Contrast: AFNI's cost, the source's
    # contrast for bbregister (FLIRT's and ANTs' measures work for either)
    st.rigid_body_alignment, st.reverse_contrast_alignment = False, True
    assert {m: E.default_params(st, m)["dof"] for m in E.METHODS} == {
        "ants": 7, "afni": 9, "flirt": 7, "bbregister": 9}
    assert E.default_params(st, "afni")["cost"] == "lpc+ZZ"
    assert E.default_params(st, "bbregister")["contrast"] == "t2"
    assert E.default_params(st, "flirt")["cost"] == "corratio"
    assert E.default_params(st, "ants")["cost"] == "MI"
    for name in ("default_params", "params_info", "check_params", "find_tool"):
        with pytest.raises(ValueError, match="no method 'spm'"):
            getattr(E, name)(*([st, "spm"] if name != "find_tool" else ["spm"]))


@pytest.mark.parametrize("method", list(E.METHODS))
def test_params_info_is_a_dialog_that_answers_the_defaults(method, headless_ui):
    from mrpytools.core.mlr import mlr
    for rigid, reverse in itertools.product((True, False), repeat=2):
        st = new_state()
        st.rigid_body_alignment, st.reverse_contrast_alignment = rigid, reverse
        defaults = E.default_params(st, method)
        info = E.params_info(st, method)
        assert [row[0] for row in info] == list(defaults)
        parsed = parse_params_info(info)
        for p in parsed:
            # a choice is a popup of all its choices, the default first; the rest a checkbox or
            # a text field; every row explains itself
            if p.name in E.METHODS[method]:
                assert p.kind == "popupmenu" and len(p.options) == len(E.METHODS[method][p.name])
                assert sorted(E.check_params(st, method, {p.name: o})[p.name] for o in p.options
                              ) == sorted(E.METHODS[method][p.name])
            else:
                assert p.kind == ("checkbox" if isinstance(defaults[p.name], bool) else "string")
            assert len(p.description) > 60 and p.editable and p.enable and p.contingent is None
        # what the dialog answers when nothing is changed is the defaults ...
        assert E.check_params(st, method, defaults_of(parsed)) == defaults
        # ... also through the (headless) dialog itself, as the menu item opens it
        answer = mlr.ui.params_dialog(E.METHODS[method]["title"], info, modal=True)
        assert E.check_params(st, method, answer) == defaults
    assert defaults_of(parse_params_info(E.params_info(new_state(), method)))["dof"] == (
        "6 (rigid body)")


def test_check_params_reads_the_dialogs_values_and_a_scripts():
    st = new_state()
    base = E.default_params(st, "flirt")
    assert E.check_params(st, "flirt") == base == E.check_params(st, "flirt", {})
    # a partial dict; popup entries as the dialog answers them; numbers as arrays or texts
    got = E.check_params(st, "flirt", {"dof": "12 (affine)", "search": "moderate (rotations up "
                                                                         "to 20 degrees)"})
    assert got == {**base, "dof": 12, "search": "moderate"}
    for dof in (9, 9.0, "9", np.array([[9.0]]), np.int64(9), "9 (rigid body and three scales)"):
        assert E.check_params(st, "flirt", {"dof": dof})["dof"] == 9
    for flag, value in ((1, True), (0, False), (np.array([[1.0]]), True), ("0", False),
                        (True, True), ("yes", True)):
        assert E.check_params(st, "flirt", {"keepFiles": flag})["keepFiles"] is value
    assert E.check_params(st, "afni", {"cost": "LPC+zz", "epiStrip": "none"}) == {
        **E.default_params(st, "afni"), "cost": "lpc+ZZ", "epiStrip": "None"}
    assert E.check_params(st, "flirt", {"extraOptions": "  -interp 'sinc'  "})[
        "extraOptions"] == "-interp 'sinc'"
    # a MatStruct (MATLAB's params struct, with its paramInfo); None and [] leave the default
    params = MatStruct(dof=np.array([[7.0]]), cost="normmi", paramInfo=[["dof", 6]])
    assert E.check_params(st, "flirt", params) == {**base, "dof": 7, "cost": "normmi"}
    assert E.check_params(st, "flirt", {"dof": None, "cost": np.zeros((0, 0))}) == base
    # what a method does not have
    for params, message in (({"doff": 6}, "no parameter 'doff'"),
                            ({"dof": 9.5}, "dof 9.5"), ({"dof": "rigid"}, "dof 'rigid'"),
                            ({"dof": True}, "dof True"), ({"cost": "bbr"}, "cost 'bbr'"),
                            ({"cost": 3}, "cost 3"), ({"search": ""}, "search ''"),
                            ({"keepFiles": "maybe"}, "keepFiles 'maybe'"),
                            ({"keepFiles": 2}, "keepFiles 2"),
                            ({"extraOptions": 5}, "extraOptions 5"),
                            ({"extraOptions": "-x 'unclosed"}, "cannot be split")):
        with pytest.raises(ValueError, match="FSL FLIRT: .*" + message):
            E.check_params(st, "flirt", params)
    with pytest.raises(ValueError, match=r"ANTs: dof 9 \(the degrees of freedom: 6, 7, 12\)"):
        E.check_params(st, "ants", {"dof": 9})
    with pytest.raises(ValueError, match=r"AFNI: dof 7 \(the degrees of freedom: 6, 9, 12\)"):
        E.check_params(st, "afni", {"dof": 7})
    with pytest.raises(ValueError, match="must be a dict"):
        E.check_params(st, "flirt", [("dof", 6)])
    # a run is not made of a method or of values that do not exist
    for method, params, message in (("spm", None, "no method 'spm'"),
                                    ("flirt", {"cost": "bbr"}, "cost 'bbr'")):
        with pytest.raises(ValueError, match=message):
            E.ExternalRun(st, method, params)


def test_guess_subject_is_the_parent_of_surfrelax(tmp_path):
    st = new_state()
    assert E.guess_subject(st) == "" and E.default_params(st, "bbregister")["subject"] == ""
    subject = tmp_path / "subjects" / "bert"
    (subject / "mri").mkdir(parents=True)
    (subject / "surfRelax").mkdir()
    st.volume_path = str(subject / "surfRelax" / "bert_mprage_pp.nii")
    assert E.guess_subject(st) == ""                        # (no mri/orig.mgz there)
    (subject / "mri" / "orig.mgz").write_bytes(b"")
    assert E.guess_subject(st) == str(subject)
    assert E.default_params(st, "bbregister")["subject"] == str(subject)
    assert E.params_info(st, "bbregister")[0][:2] == ["subject", str(subject)]
    st.volume_path = str(subject / "mri" / "T1.nii")
    assert E.guess_subject(st) == ""


# ----------------------------------------------------------------------------------------------
# fake programs
# ----------------------------------------------------------------------------------------------
FAKE_PROGRAM = '''#!@PYTHON@
"""A stand-in for an external program, written by tests/test_align_external.py. What it does is
in the JSON file $FAKE_CONF; every call is added to the file $FAKE_CALLS."""
import json
import os
import shutil
import signal
import subprocess
import sys
import time

name = os.path.basename(sys.argv[0])
here = os.path.dirname(os.path.abspath(sys.argv[0]))
args = sys.argv[1:]
conf = {}
if os.path.isfile(os.environ.get("FAKE_CONF", "")):
    with open(os.environ["FAKE_CONF"]) as f:
        conf = json.load(f)
if os.environ.get("FAKE_CALLS"):
    with open(os.environ["FAKE_CALLS"], "a") as f:
        f.write(json.dumps({"name": name, "here": here, "args": args, "cwd": os.getcwd(),
                            "stdin": sys.stdin.read(),
                            "env": {k: os.environ.get(k) for k in conf.get("env", [])}}) + "\\n")
if len(args) == 1 and args[0] in ("-version", "--version", "-help", "-h"):
    if os.path.exists(os.path.join(here, "BROKEN")):
        sys.stderr.write("dyld[1]: Library not loaded: libfake.dylib\\n  Referenced from: fake\\n")
        sys.exit(134)
    if conf.get("old") and args[0] == "--version":
        sys.stderr.write("ERROR: Invalid flag provided --version\\n")
        sys.exit(1)
    print(conf.get("version", name + " version 1.0 (fake)"))
    sys.exit(0)

print("fake", name, "starts")
mode = conf.get("mode", "ok")
if mode == "fail":
    for i in range(40):
        print("line", i)
    sys.stdout.flush()
    sys.stderr.write("ERROR: something went wrong\\n")
    sys.exit(3)
if mode == "sleep":
    # 'stubborn': this program ignores SIGTERM; 'stubborn_child': what it starts does (an
    # ignored signal stays ignored in a child), the program itself ends at SIGTERM
    if conf.get("stubborn_child"):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
    signal.signal(signal.SIGTERM, signal.SIG_IGN if conf.get("stubborn") else signal.SIG_DFL)
    with open(conf["pids"] + ".part", "w") as f:
        json.dump([os.getpid(), child.pid], f)
    os.replace(conf["pids"] + ".part", conf["pids"])
    time.sleep(600)


def after(flag):
    return args[args.index(flag) + 1]


if name == "flirt":
    out = after("-omat")
elif name == "3dAllineate":
    out = after("-1Dmatrix_save")
elif name == "antsRegistration":
    out = after("-o") + "0GenericAffine.mat"
elif name == "bbregister":
    out = after("--lta")
else:
    out = os.path.splitext(after("-anat"))[0] + "_al_mat.aff12.1D"
time.sleep(conf.get("seconds", 0))
if mode == "ok":
    shutil.copyfile(conf["result"], out)
elif mode == "garbage":
    with open(out, "w") as f:
        f.write("this is not a matrix\\n")
print("fake", name, "ends")
'''
CHECK_ARGS = (["-version"], ["--version"], ["-help"], ["-h"])


def install_fake(path, broken=False):
    """Install the fake program as ``path``; ``broken``: every program of its folder fails its
    version call as a binary with a missing library does."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(FAKE_PROGRAM.replace("@PYTHON@", sys.executable))
    path.chmod(0o755)
    if broken:
        (path.parent / "BROKEN").write_text("")
    return path


def isolate(monkeypatch, tmp_path):
    """No installation of this computer can be found: the packages' variables unset, no standard
    folder, nothing on the PATH."""
    for cfg in E.TOOLS.values():
        for name in (cfg["variable"],) + tuple(cfg["own"]):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setitem(cfg, "standard", ())
        monkeypatch.setitem(cfg, "python", False)
    monkeypatch.delenv("FS_LICENSE", raising=False)
    empty = tmp_path / "empty_path"
    empty.mkdir(exist_ok=True)
    monkeypatch.setenv("PATH", str(empty))
    E.clear_tool_cache()


@pytest.fixture
def fakes(tmp_path, monkeypatch):
    """A fake installation of each package, found through mrPyTools' variables; ``configure``
    says what the programs do, ``calls()`` / ``runs()`` what they were called with."""
    isolate(monkeypatch, tmp_path)
    base = tmp_path / "installs"
    fsl, afni, fs, ants = base / "fsl", base / "afni", base / "freesurfer", base / "ants"
    install_fake(fsl / "bin" / "flirt")
    (fsl / "etc").mkdir()
    (fsl / "etc" / "fslversion").write_text("9.8.7\n")
    install_fake(afni / "3dAllineate")
    install_fake(afni / "align_epi_anat.py")
    (afni / "AFNI_version.txt").write_text("AFNI_99.1.02\na fake build\n")
    install_fake(fs / "bin" / "bbregister")
    install_fake(fs / "bin" / "mri_segreg")
    (fs / "license.txt").write_text("a license\n")
    (fs / "build-stamp.txt").write_text("freesurfer-fake-9.9.9\n")
    install_fake(ants / "antsRegistration")
    for variable, folder in (("MRPY_FSLDIR", fsl), ("MRPY_AFNI_BIN", afni),
                             ("MRPY_FREESURFER_HOME", fs), ("MRPY_ANTS_BIN", ants)):
        monkeypatch.setenv(variable, str(folder))
    conf, calls = tmp_path / "fake_conf.json", tmp_path / "fake_calls.jsonl"
    monkeypatch.setenv("FAKE_CONF", str(conf))
    monkeypatch.setenv("FAKE_CALLS", str(calls))
    recorded = ["FSLDIR", "FSLOUTPUTTYPE", "FREESURFER_HOME", "SUBJECTS_DIR", "FSFAST_HOME",
                "MNI_DIR", "FSF_OUTPUT_FORMAT", "NO_FSFAST", "AFNI_NIFTI_TYPE_WARN",
                "AFNI_DONT_LOGFILE",
                "PATH"]

    def configure(**settings):
        settings.setdefault("env", recorded)
        conf.write_text(json.dumps({k: os.fspath(v) if isinstance(v, os.PathLike) else v
                                    for k, v in settings.items()}))

    def all_calls():
        return [json.loads(line) for line in calls.read_text().splitlines()] \
            if calls.exists() else []

    def runs():
        return [c for c in all_calls() if c["args"] not in CHECK_ARGS]

    configure()
    return SimpleNamespace(fsl=fsl, afni=afni, freesurfer=fs, ants=ants, configure=configure,
                           calls=all_calls, runs=runs, result=tmp_path / "fake_result",
                           pids=tmp_path / "fake_pids.json")


def small_case(dst_R=None, src_R=None, vox_d=(1.0, 1.5, 2.0), vox_s=(2.5, 2.5, 3.0),
               found=(3, -2, 4, 1.5, -2.5, 2)):
    """Two small volumes of random numbers (a fake program does not look at them): ``(state,
    G_d, H, T, target)`` -- the destination's frame, the source's frame under the state's
    alignment (rigid), the rigid motion in mm a program is to "find" (``found``: degrees, mm)
    and the xform that makes."""
    rng = np.random.default_rng(0)
    vol, src = rng.random((20, 24, 18)), rng.random((10, 12, 8))
    src[1, 2, 3] = np.nan
    G = frame(np.eye(4) if dst_R is None else dst_R, vox_d, vol.shape, (1, 2, 3))
    H = frame(np.eye(4) if src_R is None else src_R, vox_s, src.shape, (2, 1, 0))
    st = make_state(vol, src, G, vox_d, vox_s, np.linalg.solve(G, H))
    T = rigid(*found, centre=(2, 1, 0))
    return st, G, H, T, np.linalg.solve(G, T @ H)


def flirt_matrix_of(st, G, X, X0=None):
    """The matrix a FLIRT run on the state's two files works with for the xform ``X``, solved
    from four voxels' FLIRT mm; the source's file has the handedness of ``G @ X0`` (the
    alignment in force when the files are written; default: the state's now)."""
    X0 = st.composed_xform if X0 is None else X0
    det_s, det_d = np.linalg.det((G @ X0)[:3, :3]), np.linalg.det(G[:3, :3])
    vox_s, vox_d = st.inplane_voxel_size, st.volume_voxel_size
    a = np.array([fsl_mm(p, vox_s, st.inplanes.shape[0], det_s) for p in POINTS.T]).T
    b = np.array([fsl_mm(X @ p, vox_d, st.volume.shape[0], det_d) for p in POINTS.T]).T
    return affine_from_points(a, b)


def write_aff12(path, T):
    """The aff12.1D file of an AFNI program that found ``T`` (the source file's mm -> the
    destination file's, RAS): solved from four points in AFNI's LPS mm."""
    mm = np.array([[0, 0, 0, 1], [50, 0, 0, 1], [0, 40, 0, 1], [0, 0, 30, 1.0]]).T
    M = affine_from_points(LPS @ mm, LPS @ T @ mm)
    with open(path, "w") as f:
        f.write("# 3dAllineate matrices (DICOM-to-DICOM, row-by-row):\n")
        f.write(" ".join(f"{v:.17g}" for v in M[:3].ravel()) + "\n")


def write_itk(path, T, centre=(10.0, -20.0, 30.0)):
    """antsRegistration's 0GenericAffine.mat for ``T`` (the moving = source file's mm -> the
    fixed = destination file's, RAS): ITK's 12 parameters and centre take fixed LPS points to
    moving LPS points."""
    mm = np.array([[0, 0, 0, 1], [50, 0, 0, 1], [0, 40, 0, 1], [0, 0, 30, 1.0]]).T
    F = affine_from_points(LPS @ T @ mm, LPS @ mm)
    c = np.array(centre)
    A = F[:3, :3]
    t = F[:3, 3] - c + A @ c
    write_mat_v4(path, [("AffineTransform_double_3_3", np.r_[A.ravel(), t].reshape(-1, 1)),
                        ("fixed", c.reshape(-1, 1))])


def snapshot(st):
    return {"xform": np.array(st.xform, float), "gui_xform": np.array(st.gui_xform, float),
            "old_xform": st.old_xform, "trans": st.gui.get_values("trans").copy(),
            "rot": st.gui.get_values("rot").copy(), "rigid": st.xform_is_rigid_body,
            "corrected": (st.corrected_volume, st.corrected_inplanes), "refreshes": st.refreshes}


def assert_untouched(st, before):
    """The state's alignment exactly as it was, nothing marked as computing, no redraw asked."""
    np.testing.assert_array_equal(st.xform, before["xform"])
    np.testing.assert_array_equal(st.gui_xform, before["gui_xform"])
    assert st.old_xform is before["old_xform"]
    np.testing.assert_array_equal(st.gui.get_values("trans"), before["trans"])
    np.testing.assert_array_equal(st.gui.get_values("rot"), before["rot"])
    assert st.xform_is_rigid_body == before["rigid"]
    assert st.corrected_volume is before["corrected"][0]
    assert st.corrected_inplanes is before["corrected"][1]
    assert st.refreshes == before["refreshes"]
    assert not st.currently_computing_alignment and not st.stop_computing_alignment


def alive(pid) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def all_dead(pids, seconds=10.0) -> bool:
    """Whether every process has gone (a killed grandchild is reaped a moment later)."""
    deadline = time.monotonic() + seconds
    while any(alive(p) for p in pids):
        if time.monotonic() > deadline:
            return False
        time.sleep(0.05)
    return True


def step_until_the_program_runs(run, fakes):
    """Step a run until its (sleeping) fake program says it runs: the events, the program's pid
    and its child's."""
    events = []
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        ev = run.step()
        events.append(ev)
        assert ev[0] != "done", events
        if ev[:2] == ("progress", 0.1) and fakes.pids.exists():
            return events, json.loads(fakes.pids.read_text())
    raise AssertionError("the fake program did not start")


# ----------------------------------------------------------------------------------------------
# finding the programs
# ----------------------------------------------------------------------------------------------
def test_find_tool_tries_version_folders_first_newest_first(tmp_path, monkeypatch):
    isolate(monkeypatch, tmp_path)
    std = tmp_path / "Applications" / "fsl"
    for version in ("6.0.7.9", "6.0.7.10", "6.0.6", "old"):
        install_fake(std / version / "bin" / "flirt")
        (std / version / "etc").mkdir()
        (std / version / "etc" / "fslversion").write_text(version + "\n")
    install_fake(std / "bin" / "flirt")
    monkeypatch.setitem(E.TOOLS["flirt"], "standard", (str(std), str(tmp_path / "nowhere")))
    # numbers compared as numbers (6.0.7.10 is newer than 6.0.7.9); a folder that is not a
    # version is not an installation; the folder's own bin after its versions
    assert E.tool_candidates("flirt") == [
        (str(std), str(std / "6.0.7.10")), (str(std), str(std / "6.0.7.9")),
        (str(std), str(std / "6.0.6")), (str(std), str(std)),
        (str(tmp_path / "nowhere"), str(tmp_path / "nowhere"))]
    tool = E.find_tool("flirt")
    assert tool.method == "flirt" and tool.folder == str(std / "6.0.7.10")
    assert tool.programs == {"flirt": str(std / "6.0.7.10" / "bin" / "flirt")}
    assert tool.version == "FSL 6.0.7.10 (flirt version 1.0 (fake))" and tool.origin == str(std)
    assert tool.env == {"FSLDIR": str(std / "6.0.7.10"), "FSLOUTPUTTYPE": "NIFTI"}
    env = tool.environment({"EXTRA": "1"})
    assert env["FSLDIR"] == str(std / "6.0.7.10") and env["EXTRA"] == "1"
    assert env["PATH"] == os.environ["PATH"] and "FSLDIR" not in os.environ
    assert "6.0.7.10" in repr(tool)


def test_an_installation_that_does_not_run_is_passed_over_and_named(tmp_path, monkeypatch):
    isolate(monkeypatch, tmp_path)
    std = tmp_path / "Applications" / "fsl"
    install_fake(std / "7.1" / "bin" / "flirt", broken=True)
    install_fake(std / "7.0" / "bin" / "flirt")
    install_fake(std / "bin" / "flirt", broken=True)
    monkeypatch.setitem(E.TOOLS["flirt"], "standard", (str(std),))
    tool = E.find_tool("flirt")
    assert tool.folder == str(std / "7.0") and tool.version == "flirt version 1.0 (fake)"
    # none runs: where it looked, which are there but do not run and why, how to point to one
    (std / "7.0" / "bin" / "BROKEN").write_text("")
    E.clear_tool_cache()
    assert E.find_tool("flirt") is None
    text = E.tool_not_found_text("flirt")
    # what to do first (a status bar shows a warning's beginning), then how, then where it looked
    assert text.startswith("(externalAlignment) FSL FLIRT: flirt (FSL) was not found -- set "
                           "MRPY_FSLDIR to the folder that holds bin/flirt and choose the menu "
                           "item again. The variable is set in the shell before starting (tcsh: "
                           "setenv MRPY_FSLDIR /its/folder; bash, zsh: export "
                           "MRPY_FSLDIR=/its/folder) or in Python (os.environ['MRPY_FSLDIR'] = "
                           "'/its/folder'). Looked for bin/flirt in: $MRPY_FSLDIR (not set); "
                           f"$FSLDIR (not set); the PATH; {std} and its version folders.")
    assert text.index("MRPY_FSLDIR") < 70
    for folder in (std / "7.1", std / "7.0", std):
        assert (f"{folder / 'bin' / 'flirt'} is there but does not run: dyld[1]: Library not "
                "loaded: libfake.dylib (exit status 134).") in text
    # a program that does not answer in time, or cannot be started at all
    monkeypatch.setattr(E, "CHECK_TIMEOUT", 0.5)
    slow = std / "8.0" / "bin" / "flirt"
    slow.parent.mkdir(parents=True)
    slow.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(30)\n")
    slow.chmod(0o755)
    (std / "9.0" / "bin").mkdir(parents=True)
    (std / "9.0" / "bin" / "flirt").write_text("#!/no/such/interpreter -f\n")
    (std / "9.0" / "bin" / "flirt").chmod(0o755)
    assert E.find_tool("flirt") is None
    text = E.tool_not_found_text("flirt")
    assert f"{slow} is there but does not run: no answer within 0.5 s." in text
    assert "it is a script for '/no/such/interpreter -f': is that installed?" in text


def test_find_tool_order_is_variable_own_variable_path_standard(tmp_path, monkeypatch):
    isolate(monkeypatch, tmp_path)
    mine, own, onpath, std = (tmp_path / n for n in ("mine", "own", "onpath", "std"))
    for folder in (mine, own, onpath, std):
        install_fake(folder / "bin" / "flirt")
    monkeypatch.setitem(E.TOOLS["flirt"], "standard", (str(std),))
    tool = E.find_tool("flirt")
    assert (tool.folder, tool.origin) == (str(std), str(std))
    # (the environment the search reads has changed: a new search, nothing to clear)
    monkeypatch.setenv("PATH", str(onpath / "bin") + os.pathsep + os.environ["PATH"])
    tool = E.find_tool("flirt")
    assert (tool.folder, tool.origin) == (str(onpath), "the PATH")
    monkeypatch.setenv("FSLDIR", str(own))
    tool = E.find_tool("flirt")
    assert (tool.folder, tool.origin) == (str(own), "$FSLDIR")
    monkeypatch.setenv("MRPY_FSLDIR", str(mine))
    tool = E.find_tool("flirt")
    assert (tool.folder, tool.origin) == (str(mine), "$MRPY_FSLDIR")
    assert E.tool_candidates("flirt") == [("$MRPY_FSLDIR", str(mine)), ("$FSLDIR", str(own)),
                                          ("the PATH", str(onpath)), (str(std), str(std))]
    # the variable's installation does not run: the next one
    (mine / "bin" / "BROKEN").write_text("")
    E.clear_tool_cache()
    assert E.find_tool("flirt").folder == str(own)
    # a folder named twice is tried once
    monkeypatch.setenv("MRPY_FSLDIR", str(own))
    assert [f for _o, f in E.tool_candidates("flirt")] == [str(own), str(onpath), str(std)]
    # FSL also puts <FSLDIR>/share/fsl/bin on the PATH: the installation is three levels up
    shared = tmp_path / "newfsl"
    install_fake(shared / "share" / "fsl" / "bin" / "flirt")
    install_fake(shared / "bin" / "flirt")
    monkeypatch.setenv("PATH", str(shared / "share" / "fsl" / "bin"))
    monkeypatch.delenv("MRPY_FSLDIR")
    monkeypatch.delenv("FSLDIR")
    assert E.tool_candidates("flirt")[0] == ("the PATH", str(shared))
    assert E.find_tool("flirt").programs["flirt"] == str(shared / "bin" / "flirt")


def test_a_found_program_is_remembered_until_forgotten(fakes):
    def checks():
        return sum(1 for c in fakes.calls() if c["name"] == "flirt" and c["args"] in CHECK_ARGS)
    tool = E.find_tool("flirt")
    assert tool.folder == str(fakes.fsl) and tool.version == "FSL 9.8.7 (flirt version 1.0 (fake))"
    assert checks() == 1
    assert E.find_tool("flirt") is tool and checks() == 1           # not run again
    E.clear_tool_cache()
    assert E.find_tool("flirt") is not tool and checks() == 2
    # its file gone: searched for again (and not found)
    os.remove(fakes.fsl / "bin" / "flirt")
    assert E.find_tool("flirt") is None


def test_find_tool_for_afni_freesurfer_and_ants(fakes, monkeypatch, tmp_path):
    afni = E.find_tool("afni")
    assert afni.folder == str(fakes.afni) and afni.version == "AFNI 99.1.02"
    assert afni.programs == {"3dAllineate": str(fakes.afni / "3dAllineate"),
                             "align_epi_anat.py": str(fakes.afni / "align_epi_anat.py")}
    assert afni.env == {"AFNI_NIFTI_TYPE_WARN": "NO", "AFNI_DONT_LOGFILE": "YES"}
    assert afni.environment()["PATH"] == str(fakes.afni) + os.pathsep + os.environ["PATH"]
    assert [c["args"] for c in fakes.calls()] == [["-help"]]
    fs = E.find_tool("bbregister")
    assert fs.folder == str(fakes.freesurfer) and fs.version == "FreeSurfer freesurfer-fake-9.9.9"
    assert fs.programs == {"bbregister": str(fakes.freesurfer / "bin" / "bbregister"),
                           "mri_segreg": str(fakes.freesurfer / "bin" / "mri_segreg")}
    assert fs.env == {"FREESURFER_HOME": str(fakes.freesurfer),
                      "FSFAST_HOME": str(fakes.freesurfer / "fsfast"),
                      "MNI_DIR": str(fakes.freesurfer / "mni"), "FSF_OUTPUT_FORMAT": "nii",
                      "NO_FSFAST": "1"}     # (else FreeSurfer's set-up creates ~/matlab/startup.m)
    assert fs.path == [str(fakes.freesurfer / "bin")]
    assert [(c["name"], c["args"]) for c in fakes.calls()[1:]] == [
        ("bbregister", ["--version"]), ("mri_segreg", ["--version"])]      # both must run
    fakes.configure(version="ANTs Version: 2.5.1\nCompiled: some day")
    ants = E.find_tool("ants")
    assert ants.folder == str(fakes.ants) and ants.version == "ANTs Version: 2.5.1"
    assert ants.programs == {"antsRegistration": str(fakes.ants / "antsRegistration")}
    assert ants.env == {} and ants.path == [str(fakes.ants)]
    assert fakes.calls()[-1]["args"] == ["--version"]
    # an antsRegistration too old for --version answers -h; one that answers neither is named
    # with what its first call said
    fakes.configure(old=True)
    E.clear_tool_cache()
    assert E.find_tool("ants").version == "antsRegistration version 1.0 (fake)"
    assert [c["args"] for c in fakes.calls()[-2:]] == [["--version"], ["-h"]]
    (fakes.ants / "BROKEN").write_text("")
    E.clear_tool_cache()
    assert E.find_tool("ants") is None
    assert (f"{fakes.ants / 'antsRegistration'} is there but does not run: dyld[1]: Library not "
            "loaded: libfake.dylib (exit status 134).") in E.tool_not_found_text("ants")
    os.remove(fakes.ants / "BROKEN")
    fakes.configure()
    # AFNI without its script is found all the same; FreeSurfer without mri_segreg is not
    os.remove(fakes.afni / "align_epi_anat.py")
    os.remove(fakes.freesurfer / "bin" / "mri_segreg")
    E.clear_tool_cache()
    assert set(E.find_tool("afni").programs) == {"3dAllineate"}
    assert E.find_tool("bbregister") is None
    assert (f"{fakes.freesurfer / 'bin' / 'bbregister'} is there, but mri_segreg is not beside "
            "it.") in E.tool_not_found_text("bbregister")
    assert "MRPY_FREESURFER_HOME" in E.tool_not_found_text("bbregister")
    # a folder given one level off is taken as meant
    monkeypatch.setenv("MRPY_FSLDIR", str(fakes.fsl / "bin"))
    assert E.find_tool("flirt").folder == str(fakes.fsl)
    install_fake(tmp_path / "ants_root" / "bin" / "antsRegistration")
    monkeypatch.setenv("MRPY_ANTS_BIN", str(tmp_path / "ants_root"))
    assert E.find_tool("ants").folder == str(tmp_path / "ants_root" / "bin")


def test_ants_is_also_looked_for_beside_this_python_and_in_conda(tmp_path, monkeypatch):
    isolate(monkeypatch, tmp_path)
    conda = tmp_path / "miniforge3"
    install_fake(conda / "envs" / "ants" / "bin" / "antsRegistration")
    (conda / "envs" / "other" / "bin").mkdir(parents=True)
    monkeypatch.setitem(E.TOOLS["ants"], "python", True)
    monkeypatch.setattr(E, "_CONDA_ROOTS", (str(conda),))
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "venv"))
    monkeypatch.setattr(sys, "base_prefix", str(tmp_path / "python"))
    monkeypatch.setenv("ANTSPATH", str(tmp_path / "antspath"))
    assert E.tool_candidates("ants") == [
        ("$ANTSPATH", str(tmp_path / "antspath")),
        ("this Python's folder", str(tmp_path / "venv" / "bin")),
        ("this Python's folder", str(tmp_path / "python" / "bin")),
        (str(conda), str(conda / "bin")), (str(conda), str(conda / "envs" / "ants" / "bin")),
        (str(conda), str(conda / "envs" / "other" / "bin"))]
    tool = E.find_tool("ants")
    assert tool.folder == str(conda / "envs" / "ants" / "bin") and tool.origin == str(conda)
    os.remove(conda / "envs" / "ants" / "bin" / "antsRegistration")
    assert E.find_tool("ants") is None
    text = E.tool_not_found_text("ants")
    assert text.startswith("(externalAlignment) ANTs: antsRegistration (ANTs) was not found -- "
                           "set MRPY_ANTS_BIN to the folder that holds antsRegistration and "
                           "choose the menu item again.")
    assert ("Looked for antsRegistration in: $MRPY_ANTS_BIN (not set); "
            f"$ANTSPATH ({tmp_path / 'antspath'}); the PATH; this Python's bin "
            "folder and the usual conda folders.") in text


def test_freesurfer_license(tmp_path, monkeypatch):
    monkeypatch.delenv("FS_LICENSE", raising=False)
    root = tmp_path / "freesurfer"
    root.mkdir()
    assert E.freesurfer_license(str(root)) is None
    (root / ".license").write_text("x")
    assert E.freesurfer_license(str(root)) == str(root / ".license")
    (root / "license.txt").write_text("x")
    assert E.freesurfer_license(str(root)) == str(root / "license.txt")
    monkeypatch.setenv("FS_LICENSE", str(tmp_path / "elsewhere.txt"))
    assert E.freesurfer_license(str(root)) == str(root / "license.txt")    # (no such file)
    (tmp_path / "elsewhere.txt").write_text("x")
    assert E.freesurfer_license(str(root)) == str(tmp_path / "elsewhere.txt")


# ----------------------------------------------------------------------------------------------
# the whole run, with fake programs
# ----------------------------------------------------------------------------------------------
def test_a_flirt_run_puts_its_result_into_the_state_with_undo(fakes, headless_ui, scratch):
    st, G, H, T, target = small_case(dst_R=MIRROR)
    # part of the current alignment is in the manual fields; an earlier run's leftovers
    st.gui.set_values("trans", [1, -2, 3])
    st.gui_xform = manual.get_gui_xform(st)
    st.corrected_volume, st.corrected_inplanes = np.zeros(3), np.zeros(3)
    st.xform_is_rigid_body = False
    xform0, composed0 = st.xform.copy(), st.composed_xform
    np.savetxt(fakes.result, flirt_matrix_of(st, G, target), fmt="%.17g")
    fakes.configure(result=fakes.result)

    run = E.ExternalRun(st, "flirt")
    assert run.title == "Compute Alignment with FSL FLIRT" and run.name == "FSL FLIRT"
    assert run.question_titles is E.QUESTION_TITLES and set(E.QUESTION_TITLES) == {
        "not_rigid", "subject_mismatch", "implausible"}
    assert not run.finished and run.result is None and fakes.calls() == []
    events = drive(run)

    # the events: the program found; the wait bar at 0, the command and its environment; the
    # bar's clock while the program runs; the result read; the bar closed; the summary; done
    running = [e for e in events if e[:2] == ("progress", 0.1)]
    assert [e[:2] if e[0] != "done" else e[:1] for e in events] == [
        ("message", "disp"), ("progress", 0.0), ("message", "disp"), ("message", "disp"),
        *[("progress", 0.1)] * len(running), ("progress", 0.9), ("progress", None),
        ("message", "disp"), ("done",)]
    # (the fake ends within the first second, except on a very busy computer)
    assert running and running[0][2] == "FSL FLIRT is running (0:00)"
    assert all(e[2].startswith("FSL FLIRT is running (0:0") for e in running)
    assert events[1] == ("progress", 0.0, "Writing the volumes for FSL FLIRT...")
    assert events[-4:-2] == [("progress", 0.9, "Reading the result of FSL FLIRT..."),
                             ("progress", None, "")]
    assert [e[1:] for e in events if e[0] == "message"] == run.messages
    found, command, environment, summary = [text for _kind, text in run.messages]
    assert found == ("(externalAlignment) FSL FLIRT: FSL 9.8.7 (flirt version 1.0 (fake)), found "
                     f"in {fakes.fsl} ($MRPY_FSLDIR).")
    line = (f"{fakes.fsl / 'bin' / 'flirt'} -in source.nii -ref destination.nii -omat out.mat "
            "-init init.mat -dof 6 -cost corratio -searchcost corratio -nosearch")
    assert command.startswith(f"(externalAlignment) Command (run in {scratch}")
    assert command.endswith("): " + line) and run.commands == [shlex.split(line)]
    assert environment == ("(externalAlignment) Its environment, on top of this process's: "
                           f"FSLDIR={fakes.fsl} FSLOUTPUTTYPE=NIFTI")
    moved = corner_error(target, composed0, st.inplanes.shape, G)
    assert run.moved == pytest.approx(moved, abs=1e-6) and 0 <= run.seconds < 10
    took = f"0:{int(run.seconds):02d}"                  # ('0:00')
    assert summary == (f"(externalAlignment) FSL FLIRT ran for {took}. The new alignment is at "
                       f"most {moved:.2f} mm away from the previous one (the largest displacement "
                       "of the source's 8 corners, in the destination's mm). Compute Alignment > "
                       "Undo Last Alignment brings the previous alignment back.")

    # what the program got: its command line, the temporary folder as its working directory,
    # FSL's variables, no terminal input
    (call,) = fakes.runs()
    assert call["name"] == "flirt" and call["args"] == shlex.split(line)[1:]
    assert os.path.basename(call["cwd"]).startswith("mrAlign_flirt_")
    assert os.path.realpath(os.path.dirname(call["cwd"])) == os.path.realpath(scratch)
    assert call["env"]["FSLDIR"] == str(fakes.fsl) and call["env"]["FSLOUTPUTTYPE"] == "NIFTI"
    assert call["stdin"] == ""
    assert os.listdir(scratch) == [] and run.folder is None     # the temporary folder is gone

    # the result, kept as computeAlignment keeps its own
    assert events[-1][0] == "done" and run.finished
    np.testing.assert_allclose(st.xform, target, atol=1e-9)
    np.testing.assert_array_equal(events[-1][1], st.xform)
    np.testing.assert_array_equal(run.result, st.xform)
    assert run.step()[0] == "done" and run.step()[1] is run.result
    np.testing.assert_array_equal(st.old_xform, xform0)
    np.testing.assert_array_equal(st.old_gui_translation, [1, -2, 3])
    np.testing.assert_array_equal(st.old_gui_rotation, [0, 0, 0])
    assert st.gui.trans == ["0", "0", "0"] and st.gui.rot == ["0", "0", "0"]
    np.testing.assert_array_equal(st.gui_xform, np.eye(4))
    np.testing.assert_allclose(st.composed_xform, target, atol=1e-9)
    assert st.xform_is_rigid_body is True
    assert st.corrected_volume is None and st.corrected_inplanes is None
    assert st.refreshes == 1
    assert not st.currently_computing_alignment and not st.stop_computing_alignment

    # Undo Last Alignment: the alignment of before, the fields as they were
    manual.undo_last_alignment(st)
    np.testing.assert_array_equal(st.xform, xform0)
    np.testing.assert_array_equal(st.gui.get_values("trans"), [1, -2, 3])
    np.testing.assert_allclose(st.composed_xform, composed0, atol=1e-12)

    # more than 6 degrees of freedom: not marked as a rigid-body alignment
    st.xform_is_rigid_body = True
    drive(E.ExternalRun(st, "flirt", {"dof": "12 (affine)", "cost": "normmi", "search": "full"}))
    np.testing.assert_allclose(st.xform, target, atol=1e-9)
    assert st.xform_is_rigid_body is False
    assert fakes.runs()[-1]["args"][8:] == ["-dof", "12", "-cost", "normmi", "-searchcost",
                                            "normmi"]
    # (a run says nothing through mlr itself: its messages are its events)
    assert headless_ui.warnings == [] and headless_ui.messages == []


def test_the_files_a_program_gets_and_keepfiles(fakes, scratch):
    st, G, H, T, target = small_case(dst_R=OBLIQUE @ MIRROR, src_R=TILTED)
    st.gui.set_values("trans", [1, -2, 3])
    st.gui_xform = manual.get_gui_xform(st)
    composed0 = st.composed_xform
    np.savetxt(fakes.result, flirt_matrix_of(st, G, target), fmt="%.17g")
    fakes.configure(result=fakes.result)
    run = E.ExternalRun(st, "flirt", {"keepFiles": True, "extraOptions": "-interp 'sinc' -v"})
    drive(run)
    np.testing.assert_allclose(st.xform, target, atol=1e-9)
    assert run.commands[0][-3:] == ["-interp", "sinc", "-v"]
    # the folder is kept, and the summary says where
    assert os.path.dirname(run.folder) == str(scratch) and os.listdir(scratch) == [
        os.path.basename(run.folder)]
    assert run.messages[-1][1].endswith(f" The temporary files were kept in {run.folder}")
    assert sorted(os.listdir(run.folder)) == ["destination.nii", "init.mat", "log.txt",
                                              "out.mat", "source.nii"]
    log = open(os.path.join(run.folder, "log.txt")).read().splitlines()
    assert log == ["$ " + " ".join(shlex.quote(a) for a in run.commands[0]), "fake flirt starts",
                   "fake flirt ends"]
    # the source: its voxels as float32 with NaN as 0, where the alignment in force puts it
    src, hdr_s = nifti.read_nifti(os.path.join(run.folder, "source.nii"))[:2]
    expected = np.asarray(st.inplanes, np.float32).copy()
    assert np.isnan(expected[1, 2, 3])
    expected[1, 2, 3] = 0
    np.testing.assert_array_equal(np.asarray(src), expected)
    assert int(np.ravel(hdr_s.datatype)[0]) == 16
    for name in ("qform44", "sform44"):
        np.testing.assert_allclose(np.asarray(hdr_s[name], float), G @ composed0, atol=1e-4)
    # the destination as it is, with its own frame
    dst, hdr_d = nifti.read_nifti(os.path.join(run.folder, "destination.nii"))[:2]
    np.testing.assert_array_equal(np.asarray(dst), np.asarray(st.volume, np.float32))
    for name in ("qform44", "sform44"):
        np.testing.assert_allclose(np.asarray(hdr_d[name], float), G, atol=1e-4)
    # FLIRT starts from the current alignment, the fields' part included
    init = E.read_flirt_matrix(os.path.join(run.folder, "init.mat"))
    np.testing.assert_allclose(init, flirt_matrix_of(st, G, composed0, composed0), atol=1e-4)


@pytest.mark.parametrize("dst_R, src_R", [(None, None), (rot(0, 90) @ MIRROR, rot(2, 90))])
def test_a_3dallineate_run_with_cardinal_volumes_resamples_nothing(dst_R, src_R, fakes):
    st, G, H, T, target = small_case(dst_R, src_R)
    write_aff12(fakes.result, T)                # (both files in the alignment's own mm)
    fakes.configure(result=fakes.result)
    run = E.ExternalRun(st, "afni", {"keepFiles": 1})
    assert run.name == "AFNI 3dAllineate" and run.title == "Compute Alignment with AFNI"
    events = drive(run)
    np.testing.assert_allclose(st.xform, target, atol=1e-9)
    assert st.xform_is_rigid_body is True and st.refreshes == 1
    assert ("progress", 0.1, "AFNI 3dAllineate is running (0:00)") in events
    (call,) = fakes.runs()
    assert call["name"] == "3dAllineate" and call["args"] == [
        "-base", "source.nii", "-source", "destination.nii", "-1Dmatrix_save", "out.aff12.1D",
        "-warp", "shift_rotate", "-cost", "lpa+ZZ", "-source_automask+4", "-onepass"]
    assert call["env"]["PATH"].split(os.pathsep)[0] == str(fakes.afni)
    assert call["env"]["AFNI_NIFTI_TYPE_WARN"] == "NO"
    assert run.messages[0][1] == (f"(externalAlignment) AFNI 3dAllineate: AFNI 99.1.02, found in "
                                  f"{fakes.afni} ($MRPY_AFNI_BIN).")
    assert not any("resampled" in text for _kind, text in run.messages)
    hdr_s = nifti.read_header(os.path.join(run.folder, "source.nii"))
    hdr_d = nifti.read_header(os.path.join(run.folder, "destination.nii"))
    np.testing.assert_allclose(np.asarray(hdr_s.sform44, float), H, atol=1e-5)
    np.testing.assert_allclose(np.asarray(hdr_d.sform44, float), G, atol=1e-5)
    dst = nifti.read_nifti(os.path.join(run.folder, "destination.nii"))[0]
    np.testing.assert_array_equal(np.asarray(dst), np.asarray(st.volume, np.float32))


def cardinal_by_hand(H, vox, shape):
    """The cardinal frame nearest to H, by trying all 48 signed permutations."""
    R = H[:3, :3] / np.asarray(vox, float)
    candidates = [np.array([[s[c] * (perm[c] == r) for c in range(3)] for r in range(3)], float)
                  for perm in itertools.permutations(range(3))
                  for s in itertools.product((1, -1), repeat=3)]
    P = max((Q for Q in candidates if np.linalg.det(Q) * np.linalg.det(R) > 0),
            key=lambda Q: np.sum(Q * R))
    H0 = np.eye(4)
    H0[:3, :3] = P * np.asarray(vox, float)
    c = (np.asarray(shape, float) - 1) / 2
    H0[:3, 3] = H[:3, :3] @ c + H[:3, 3] - H0[:3, :3] @ c
    return H0


def test_afni_gets_an_oblique_destination_resampled_along_the_sources_axes(fakes):
    st, G, H, T, target = small_case(dst_R=OBLIQUE, src_R=TILTED @ MIRROR)
    # a destination that is linear in its mm: trilinear resampling is then exact
    a, b = np.array([0.7, -1.1, 0.4]), 50.0
    idx = np.stack(np.meshgrid(*[np.arange(n) for n in st.volume.shape], indexing="ij"), -1)
    st.volume = (idx @ G[:3, :3].T + G[:3, 3]) @ a + b
    # by hand: AFNI's files live in a world W' in which the source's header is its cardinal
    # frame H0; W = Q W'. A perfect program reports the motion T in that world.
    H0 = cardinal_by_hand(H, st.inplane_voxel_size, st.inplanes.shape)
    Q = H @ np.linalg.inv(H0)
    write_aff12(fakes.result, np.linalg.inv(Q) @ T @ Q)
    fakes.configure(result=fakes.result)
    run = E.ExternalRun(st, "afni", {"keepFiles": True})
    drive(run)
    np.testing.assert_allclose(st.xform, target, atol=1e-4)
    # the source: its own voxels with the cardinal header
    src, hdr_s = nifti.read_nifti(os.path.join(run.folder, "source.nii"))[:2]
    np.testing.assert_allclose(np.asarray(hdr_s.sform44, float), H0, atol=1e-4)
    np.testing.assert_array_equal(np.asarray(src), np.nan_to_num(st.inplanes).astype(np.float32))
    # the destination: resampled onto a cardinal grid of its own voxel sizes ...
    dst, hdr_d = nifti.read_nifti(os.path.join(run.folder, "destination.nii"))[:2]
    dst = np.asarray(dst)
    grid = np.asarray(hdr_d.sform44, float)
    assert E.is_cardinal(grid, 1e-6)
    np.testing.assert_allclose(sorted(np.sqrt((grid[:3, :3] ** 2).sum(0))),
                               sorted(st.volume_voxel_size), rtol=1e-6)
    (note,) = [text for _kind, text in run.messages if "resampled" in text]
    assert f"({dst.shape[0]} x {dst.shape[1]} x {dst.shape[2]} voxels)" in note
    # ... each sample the destination's value at that place: W' -> W -> the linear function
    gidx = np.stack(np.meshgrid(*[np.arange(n) for n in dst.shape], indexing="ij"), -1)
    world = (gidx @ grid[:3, :3].T + grid[:3, 3]) @ Q[:3, :3].T + Q[:3, 3]
    voxel = (world - G[:3, 3]) @ np.linalg.inv(G[:3, :3]).T
    inside = np.all((voxel >= 0) & (voxel <= np.array(st.volume.shape) - 1), axis=-1)
    assert 0.2 < inside.mean() < 0.9
    np.testing.assert_allclose(dst[inside], (world @ a + b)[inside], atol=5e-3)
    outside = np.any((voxel < -1) | (voxel > np.array(st.volume.shape)), axis=-1)
    assert outside.any() and np.all(dst[outside] == 0)
    # ... and the whole of this small destination is on the grid
    n = np.array(st.volume.shape) - 1
    corners = np.array([[i, j, k, 1.0] for i in (0, n[0]) for j in (0, n[1])
                        for k in (0, n[2])]).T
    on_grid = np.linalg.solve(grid, np.linalg.solve(Q, G @ corners))[:3]
    assert np.all(on_grid >= -1e-3) and np.all(on_grid.max(1) <= np.array(dst.shape) - 1 + 1e-3)


def test_the_resampled_destination_is_limited_around_the_source_for_3dallineate_only(fakes):
    rng = np.random.default_rng(1)
    vol, src = rng.random((60, 60, 60)), rng.random((10, 12, 8))
    vox_d, vox_s = (4.0, 4.0, 4.0), (2.5, 2.5, 3.0)
    G = frame(OBLIQUE, vox_d, vol.shape, (0, 0, 0))             # 240 mm wide
    H = frame(TILTED, vox_s, src.shape, (10, -5, 0))            # 25 x 30 x 24 mm, in its middle
    st = make_state(vol, src, G, vox_d, vox_s, np.linalg.solve(G, H))
    H0 = cardinal_by_hand(H, vox_s, src.shape)
    Q = H @ np.linalg.inv(H0)
    write_aff12(fakes.result, np.eye(4))
    fakes.configure(result=fakes.result)
    shapes = {}
    for program in ("3dAllineate", "align_epi_anat.py"):
        run = E.ExternalRun(st, "afni", {"program": program, "keepFiles": True})
        drive(run)
        np.testing.assert_allclose(st.xform, np.linalg.solve(G, H), atol=1e-4)   # (it found I)
        hdr = nifti.read_header(os.path.join(run.folder, "destination.nii"))
        grid = np.asarray(hdr.sform44, float)
        shapes[program] = tuple(int(v) for v in np.ravel(hdr.dim)[1:4])
        ends = Q @ grid @ np.array([[0, 0, 0, 1], [*(np.array(shapes[program]) - 1), 1.0]]).T
        lo, hi = ends[:3].min(1), ends[:3].max(1)       # (corners of the grid, in the mm of G)
        centre = (H @ np.append((np.array(src.shape) - 1) / 2, 1))[:3]
        if program == "3dAllineate":
            # the source's box and AFNI_MARGIN_MM around it, to the grid's voxel
            assert E.AFNI_MARGIN_MM == 50
            assert np.all(np.array(shapes[program]) <= (30 + 100) / 4 + 2)
            assert np.all(np.array(shapes[program]) >= (24 + 100) / 4 - 1)
            assert np.all(np.abs((lo + hi) / 2 - centre) < 12)
    # the script gets the whole destination (it strips the skull of the whole head)
    assert all(n >= 60 for n in shapes["align_epi_anat.py"])
    assert np.prod(shapes["3dAllineate"]) < 0.2 * np.prod(shapes["align_epi_anat.py"])


def test_an_align_epi_anat_run(fakes):
    st, G, H, T, target = small_case()
    st.reverse_contrast_alignment = True
    write_aff12(fakes.result, T)
    fakes.configure(result=fakes.result)
    run = E.ExternalRun(st, "afni", {"program": "align_epi_anat.py", "dof": 12,
                                     "search": "medium (two passes)", "anatHasSkull": 0,
                                     "epiStrip": "None"})
    assert run.name == "AFNI align_epi_anat.py"
    events = drive(run)
    np.testing.assert_allclose(st.xform, target, atol=1e-9)
    assert st.xform_is_rigid_body is False
    assert ("progress", 0.0, "Writing the volumes for AFNI align_epi_anat.py...") in events
    # run with this Python, AFNI's folder first on the PATH; the matrix is the script's own
    # <anatomy>_al_mat.aff12.1D
    script = str(fakes.afni / "align_epi_anat.py")
    assert run.commands == [[
        sys.executable, script, "-anat", "destination.nii", "-epi", "source.nii", "-epi_base",
        "0", "-volreg", "off", "-tshift", "off", "-deoblique", "off", "-suffix", "_al",
        "-anat_has_skull", "no", "-epi_strip", "None", "-cost", "lpc+ZZ", "-big_move"]]
    (call,) = fakes.runs()
    assert call["name"] == "align_epi_anat.py" and call["args"] == run.commands[0][2:]
    assert call["env"]["PATH"].split(os.pathsep)[0] == str(fakes.afni)
    # AFNI without the script: said, nothing run; 3dAllineate still runs
    os.remove(script)
    E.clear_tool_cache()
    before = snapshot(st)
    run = E.ExternalRun(st, "afni", {"program": "align_epi_anat.py"})
    assert drive(run) == [("message", "warn", run.messages[0][1]), ("done", None)]
    assert run.messages[0][1] == (f"(externalAlignment) AFNI's folder {fakes.afni} has no "
                                  "align_epi_anat.py: choose the program 3dAllineate, or install "
                                  "a complete AFNI.")
    assert_untouched(st, before)
    assert len(fakes.runs()) == 1
    assert drive(E.ExternalRun(st, "afni"))[-1][1] is not None and len(fakes.runs()) == 2


@pytest.mark.parametrize("dst_R, src_R", [(None, None), (MIRROR, None),
                                          (OBLIQUE, TILTED @ MIRROR)])
def test_an_ants_run(dst_R, src_R, fakes):
    st, G, H, T, target = small_case(dst_R, src_R)
    write_itk(fakes.result, T)
    fakes.configure(result=fakes.result, version="ANTs Version: 2.5.1")
    run = E.ExternalRun(st, "ants", {"keepFiles": True})
    events = drive(run)
    np.testing.assert_allclose(st.xform, target, atol=1e-4)
    assert st.xform_is_rigid_body is True
    assert ("progress", 0.1, "ANTs is running (0:00)") in events
    assert run.messages[0][1] == ("(externalAlignment) ANTs: ANTs Version: 2.5.1, found in "
                                  f"{fakes.ants} ($MRPY_ANTS_BIN).")
    (call,) = fakes.runs()
    levels = ["-c", "[1000x500x250x100,1e-6,10]", "-f", "8x4x2x1", "-s", "3x2x1x0vox"]
    assert call["name"] == "antsRegistration" and call["args"] == [
        "-d", "3", "--float", "0", "-o", "out_", "-n", "Linear", "-w", "[0.005,0.995]", "-u",
        "0", "-z", "1", "-t", "Rigid[0.1]", "-m",
        "MI[destination.nii,source.nii,1,32,Regular,0.25]", *levels, "-v", "1"]
    assert call["env"]["PATH"].split(os.pathsep)[0] == str(fakes.ants)
    # the fixed image is the destination with its frame, the moving one the source with its own
    hdr_s = nifti.read_header(os.path.join(run.folder, "source.nii"))
    hdr_d = nifti.read_header(os.path.join(run.folder, "destination.nii"))
    np.testing.assert_allclose(np.asarray(hdr_s.sform44, float), H, atol=1e-4)
    np.testing.assert_allclose(np.asarray(hdr_d.sform44, float), G, atol=1e-4)
    assert "out_0GenericAffine.mat" in os.listdir(run.folder)
    # a file that is not an affine transform: the error names what it holds
    write_mat_v4(fakes.result, [("Euler3DTransform_double_3_3", np.zeros((6, 1))),
                                ("fixed", np.zeros((3, 1)))])
    before = snapshot(st)
    with pytest.raises(E.ExternalToolError, match=r"Euler3DTransform_double_3_3 \(6 numbers\)"):
        drive(E.ExternalRun(st, "ants"))
    assert_untouched(st, before)


def write_mgz(path, vol, V):
    """A FreeSurfer .mgz file (MGH version 1, unsigned bytes) of ``vol`` with the vox2ras ``V``,
    written from the format's definition."""
    size = np.sqrt((V[:3, :3] ** 2).sum(0))
    mdc = V[:3, :3] / size
    c_ras = V[:3, :3] @ (np.array(vol.shape, float) / 2) + V[:3, 3]
    head = struct.pack(">7i", 1, *vol.shape, 1, 0, 0) + struct.pack(">h", 1)
    head += struct.pack(">3f", *size) + struct.pack(">9f", *mdc.T.ravel())
    head += struct.pack(">3f", *c_ras)
    with gzip.open(path, "wb") as f:
        f.write(head + b"\0" * (284 - len(head)))
        f.write(np.asarray(vol, np.uint8).tobytes(order="F"))


LIA = np.array([[-1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1.0]])   # orig.mgz's axes


def subject_case(tmp_path, moved=None):
    """A fake FreeSurfer subject (``mri/orig.mgz`` and the two white surfaces) and a state whose
    destination is the subject's volume on another grid, through the headers (``moved``: the
    destination's header off by that motion): ``(state, G_d, H, T, target, subject folder, the
    subject's vox2ras)``."""
    orig = np.clip(phantom((32, 36, 28), 2), 0, 255).astype(np.uint8)
    V = frame(LIA, (2.0, 2.0, 2.0), orig.shape, (3, -4, 5))
    subject = tmp_path / "subjects" / "bert"
    (subject / "mri").mkdir(parents=True)
    (subject / "surf").mkdir()
    write_mgz(subject / "mri" / "orig.mgz", orig, V)
    for name in ("lh.white", "rh.white"):
        (subject / "surf" / name).write_bytes(b"")
    vox_d, vox_s = (1.5, 2.0, 2.5), (2.5, 2.5, 3.0)
    G = frame(rot(2, 8), vox_d, (44, 30, 28), (3, -4, 5))
    vol = nm.interp_volume(orig, np.linalg.solve(V, G), (44, 30, 28), 0.0)
    src = np.random.default_rng(0).random((10, 12, 8))
    H = frame(TILTED @ MIRROR, vox_s, src.shape, (2, 1, 0))
    if moved is not None:
        G = moved @ G
    st = make_state(vol, src, G, vox_d, vox_s, np.linalg.solve(G, H))
    T = rigid(3, -2, 4, 1.5, -2.5, 2, centre=(2, 1, 0))
    return st, G, H, T, np.linalg.solve(G, T @ H), subject, V


def test_the_mgz_file_written_here_is_what_load_mgh_reads(tmp_path):
    vol = np.arange(4 * 5 * 6).reshape(4, 5, 6) % 251
    V = frame(LIA @ rot(1, 20), (1.0, 2.0, 3.0), vol.shape, (3, -4, 5))
    write_mgz(tmp_path / "v.mgz", vol, V)
    mgh = load_mgh(str(tmp_path / "v.mgz"))
    np.testing.assert_array_equal(np.asarray(mgh.vol), vol)
    np.testing.assert_allclose(np.asarray(mgh.M, float), V, atol=1e-5)


def test_subject_overlap_tells_a_matching_destination_from_another(tmp_path):
    st, G, H, T, target, subject, V = subject_case(tmp_path)
    orig = str(subject / "mri" / "orig.mgz")
    assert E.subject_overlap(st.volume, G, orig) > 0.98
    # the same image with its header 20 mm off, or another image: no match
    assert E.subject_overlap(st.volume, rigid(0, 0, 0, 20, 0, 0) @ G, orig) < 0.5
    noise = np.random.default_rng(1).random(st.volume.shape)
    assert abs(E.subject_overlap(noise, G, orig)) < 0.2
    # a destination that the subject's volume does not reach, or a constant one: NaN
    assert np.isnan(E.subject_overlap(st.volume, rigid(0, 0, 0, 500, 0, 0) @ G, orig))
    assert np.isnan(E.subject_overlap(np.ones(st.volume.shape), G, orig))
    # a large destination is sampled every few voxels
    big = np.kron(st.volume, np.ones((3, 3, 3)))
    G3 = G @ np.diag([1 / 3, 1 / 3, 1 / 3, 1.0]) @ rigid(0, 0, 0, -1, -1, -1)
    assert E.subject_overlap(big, G3, orig) > 0.95


@pytest.mark.parametrize("kind, geometries", [(0, True), (0, False), (1, True), (1, False)])
def test_a_bbregister_run(kind, geometries, tmp_path, fakes):
    st, G, H, T, target, subject, V = subject_case(tmp_path)
    shape_s = st.inplanes.shape
    # bbregister's LTA: the source file's voxels -> orig.mgz's voxels (type 0), or the motion
    # between the two scanner mm (type 1); with or without the two volumes' geometries
    matrix = affine_from_points(POINTS, np.linalg.solve(V, G @ target @ POINTS)) if kind == 0 \
        else T
    fakes.result.write_text(lta_text(matrix, kind, geometry(H, shape_s) if geometries else None,
                                     geometry(V, (32, 36, 28)) if geometries else None))
    fakes.configure(result=fakes.result)
    run = E.ExternalRun(st, "bbregister", {"subject": str(subject) + os.sep, "contrast": "t2"})
    events = drive(run)
    np.testing.assert_allclose(st.xform, target, atol=1e-9 if geometries else 1e-4)
    assert st.xform_is_rigid_body is True and st.refreshes == 1
    assert ("progress", 0.1, "FreeSurfer bbregister is running (0:00)") in events
    # the destination checked against the subject's volume, then the command
    texts = [text for _kind, text in run.messages]
    assert texts[0] == ("(externalAlignment) FreeSurfer bbregister: FreeSurfer "
                        f"freesurfer-fake-9.9.9, found in {fakes.freesurfer} "
                        "($MRPY_FREESURFER_HOME).")
    matched = "(externalAlignment) The destination matches the subject's mri/orig.mgz where " \
              "their headers put them (correlation "
    assert texts[1].startswith(matched) and float(texts[1][len(matched):-2]) > 0.98
    parent = str(subject.parent)
    (call,) = fakes.runs()
    assert call["name"] == "bbregister" and call["args"] == [
        "--s", "bert", "--sd", parent, "--mov", "source.nii", "--init-header", "--t2", "--6",
        "--lta", "out.lta", "--tmp", "tmp"]
    assert call["env"]["SUBJECTS_DIR"] == parent
    assert call["env"]["FREESURFER_HOME"] == str(fakes.freesurfer)
    assert call["env"]["FSF_OUTPUT_FORMAT"] == "nii" and call["env"]["NO_FSFAST"] == "1"
    assert call["env"]["PATH"].split(os.pathsep)[0] == str(fakes.freesurfer / "bin")
    assert f"SUBJECTS_DIR={parent}" in texts[3] and "PATH=" in texts[3]


def test_bbregister_asks_when_the_destination_does_not_match_the_subject(tmp_path, fakes):
    st, G, H, T, target, subject, V = subject_case(tmp_path, moved=rigid(0, 0, 0, 30, 0, 0))
    matrix = affine_from_points(POINTS, np.linalg.solve(V, G @ target @ POINTS))
    fakes.result.write_text(lta_text(matrix, 0, None, geometry(V, (32, 36, 28))))
    fakes.configure(result=fakes.result)
    before = snapshot(st)
    run = E.ExternalRun(st, "bbregister", {"subject": str(subject)})
    events = drive(run)                                 # the default answer: No
    (question,) = [e for e in events if e[0] == "question"]
    assert question[1] == "subject_mismatch" and question[3:] == (("Yes", "No"), "No")
    orig = os.path.join(str(subject), "mri", "orig.mgz")
    assert question[2].startswith(f"The destination does not match {orig} where the two headers "
                                  "put them (correlation ")
    assert question[2].endswith("Run bbregister all the same?")
    assert run.last_question == ("subject_mismatch", "Destination and FreeSurfer subject",
                                 question[2], ("Yes", "No"), "No")
    assert events[-1] == ("done", None) and fakes.runs() == []
    assert not any(e[0] == "progress" for e in events)
    assert_untouched(st, before)
    # 'Yes': bbregister runs
    drive(E.ExternalRun(st, "bbregister", {"subject": str(subject)}), {"subject_mismatch": "Yes"})
    np.testing.assert_allclose(st.xform, target, atol=1e-9)
    assert len(fakes.runs()) == 1


def test_subject_match_notices_a_header_a_few_mm_off(tmp_path):
    """A destination whose header is 3 mm or more off the subject's coordinates still correlates
    with orig.mgz far above the least correlation (0.56 to 0.97 here) -- but it correlates
    better 4 mm further back, which a destination in the subject's coordinates never does."""
    st, G, H, T, target, subject, V = subject_case(tmp_path)
    orig = str(subject / "mri" / "orig.mgz")
    r, r_moved, shift = E.subject_match(st.volume, G, orig)
    assert r > 0.98 and r_moved < r - 0.02 and shift is not None
    for axis in range(3):
        for mm in (3, 6, 12):
            move = np.eye(4)
            move[axis, 3] = mm
            r, r_moved, shift = E.subject_match(st.volume, move @ G, orig)
            assert E.SUBJECT_MIN_CORRELATION < r < 0.98, (axis, mm)
            assert r_moved > r + 0.01 > r + E.SUBJECT_SHIFT_MARGIN, (axis, mm)
            want = np.zeros(3)
            want[axis] = -E.SUBJECT_SHIFT_MM
            np.testing.assert_array_equal(shift, want)
    # nothing to correlate (a constant destination): no number, no shift
    r, r_moved, shift = E.subject_match(np.ones(st.volume.shape), G, orig)
    assert np.isnan(r) and np.isnan(r_moved) and shift is None


def test_bbregister_asks_when_the_destinations_header_is_a_few_mm_off(tmp_path, fakes):
    """6 mm off: the correlation alone (0.86) would pass as a match."""
    st, G, H, T, target, subject, V = subject_case(tmp_path, moved=rigid(0, 0, 0, 0, 6, 0))
    before = snapshot(st)
    run = E.ExternalRun(st, "bbregister", {"subject": str(subject)})
    events = drive(run)                                 # the default answer: No
    (question,) = [e for e in events if e[0] == "question"]
    orig = os.path.join(str(subject), "mri", "orig.mgz")
    assert question[1] == "subject_mismatch"
    assert question[2].startswith(
        f"The destination does not match {orig} where the two headers put them (correlation "
        "0.86, but 0.98 with the destination 4 mm further along -y: its header seems to be off; "
        "the same image in the same coordinates gives close to 1).")
    assert events[-1] == ("done", None) and fakes.runs() == []
    assert_untouched(st, before)


def test_a_mirrored_or_turned_result_is_implausible():
    """What no program does on purpose from a start that is roughly right: the source mirrored,
    or turned by more than 90 degrees."""
    st, G, H, T, target = small_case()
    fr = E.alignment_frames(st)
    assert E._implausible(st.composed_xform, fr) is None and E._implausible(target, fr) is None
    centre = (fr.A @ np.append((np.array(fr.shape_s) - 1) / 2, 1.0))[:3]
    turned = rigid(0, 0, 180, 0, 0, 0, centre=centre) @ fr.A
    assert E._implausible(np.linalg.solve(G, turned), fr) == "turns the source by 180 degrees"
    quarter = rigid(0, 0, 85, 0, 0, 0, centre=centre) @ fr.A
    assert E._implausible(np.linalg.solve(G, quarter), fr) is None
    mirror = np.eye(4)
    mirror[0, 0], mirror[0, 3] = -1.0, 2 * centre[0]
    assert E._implausible(np.linalg.solve(G, mirror @ fr.A), fr) == (
        "mirrors the source (its handedness is not the start's)")


def test_bbregister_refuses_without_a_subject_or_a_license(tmp_path, fakes):
    st, G, H, T, target, subject, V = subject_case(tmp_path)
    before = snapshot(st)

    def refusal(params):
        run = E.ExternalRun(st, "bbregister", params)
        events = drive(run)
        assert events == [("message", "warn", run.messages[0][1]), ("done", None)]
        assert_untouched(st, before)
        assert fakes.runs() == []
        return run.messages[0][1]

    assert refusal(None) == (
        "(externalAlignment) FreeSurfer bbregister aligns the source to a FreeSurfer subject's "
        "surfaces: give the subject's folder (the one that holds mri, surf and label) as the "
        "parameter 'subject'.")
    missing = str(tmp_path / "subjects" / "nobody")
    assert refusal({"subject": missing}) == (
        f"(externalAlignment) FreeSurfer bbregister: the subject's folder {missing} does not "
        "exist.")
    os.remove(subject / "surf" / "rh.white")
    os.remove(subject / "mri" / "orig.mgz")
    assert refusal({"subject": str(subject)}) == (
        f"(externalAlignment) FreeSurfer bbregister: {subject} is not a complete FreeSurfer "
        "subject -- it has no mri/orig.mgz, surf/rh.white (recon-all makes them).")
    spaced = tmp_path / "my subjects" / "bert"
    for sub in ("mri", "surf"):
        (spaced / sub).mkdir(parents=True)
    for rel in ("mri/orig.mgz", "surf/lh.white", "surf/rh.white"):
        (spaced / rel).write_bytes(b"")
    assert "cannot work with a folder whose path has a space in it" in refusal(
        {"subject": str(spaced)})
    # no license: FreeSurfer's programs would refuse to run
    st2, *_rest, subject2, _V = subject_case(tmp_path / "again")
    os.remove(fakes.freesurfer / "license.txt")
    run = E.ExternalRun(st2, "bbregister", {"subject": str(subject2)})
    assert drive(run)[-1] == ("done", None) and fakes.runs() == []
    assert run.messages[0][1].startswith(
        "(externalAlignment) FreeSurfer bbregister: FreeSurfer's license file was not found (the "
        f"file $FS_LICENSE names, {fakes.freesurfer / 'license.txt'} or "
        f"{fakes.freesurfer / '.license'})")


def test_the_refusals_of_compute_alignment_and_a_program_not_found(tmp_path, monkeypatch):
    from mrpytools.align.compute import AlignmentRun
    isolate(monkeypatch, tmp_path)
    st, G, H, T, target = small_case()
    # computeAlignment's three, with its own texts
    for change in ("computing", "volume", "source", "xform"):
        st2, *_ = small_case()
        if change == "computing":
            st2.currently_computing_alignment = True
        elif change == "volume":
            st2.volume = None
        elif change == "source":
            st2.inplanes = np.zeros((0, 0))
        else:
            st2.xform = None
        run = E.ExternalRun(st2, "flirt")
        events = drive(run)
        mine = AlignmentRun(st2, "fine").step()
        assert events == [mine, ("done", None)] and mine[:2] == ("message", "warn")
        assert mine[2].startswith("(computeAlignment) ") and run.result is None
        assert st2.currently_computing_alignment == (change == "computing")
    # the program is not there: where it was looked for and how to point to it
    before = snapshot(st)
    for method, variable in (("flirt", "MRPY_FSLDIR"), ("afni", "MRPY_AFNI_BIN"),
                             ("ants", "MRPY_ANTS_BIN"), ("bbregister", "MRPY_FREESURFER_HOME")):
        run = E.ExternalRun(st, method)
        events = drive(run)
        assert events == [("message", "warn", E.tool_not_found_text(method)), ("done", None)]
        label = E.METHODS[method]["label"]
        assert events[0][2].startswith(f"(externalAlignment) {label}: ")
        assert "was not found" in events[0][2] and variable in events[0][2]
        assert_untouched(st, before)


def test_stop_computing_ends_the_program_and_everything_it_started(fakes, headless_ui, scratch):
    st, G, H, T, target = small_case()
    before = snapshot(st)
    fakes.configure(mode="sleep", pids=fakes.pids)
    run = E.ExternalRun(st, "flirt")
    events, pids = step_until_the_program_runs(run, fakes)
    # the wait bar's first event came with the computing flag set, the stop flag clear
    assert st.currently_computing_alignment and not st.stop_computing_alignment
    assert all(alive(p) for p in pids) and len(os.listdir(scratch)) == 1
    manual.stop_computing(st)                           # Stop Computing
    assert st.stop_computing_alignment
    started = time.monotonic()
    rest = drive(run)
    assert time.monotonic() - started < 5
    assert rest == [("message", "disp", "(externalAlignment) FSL FLIRT was stopped: the "
                                        "alignment is unchanged."),
                    ("progress", None, ""), ("done", None)]
    assert run.finished and run.result is None
    assert_untouched(st, before)
    assert os.listdir(scratch) == []                    # the temporary folder is gone
    assert all_dead(pids)                               # the program and what it started
    assert headless_ui.warnings == ["(mrAlignGUI) Cancelling alignment computation. This might "
                                    "take some time. Please wait..."]


@pytest.mark.parametrize("who", ["stubborn", "stubborn_child"])
def test_a_program_that_ignores_the_stop_is_killed(who, fakes, scratch, monkeypatch):
    """SIGTERM first; after KILL_GRACE_SECONDS, SIGKILL to the whole process group -- for a
    program that ignores SIGTERM, and for what a program started when the program itself has
    ended at SIGTERM."""
    monkeypatch.setattr(E, "KILL_GRACE_SECONDS", 0.3)
    st, G, H, T, target = small_case()
    before = snapshot(st)
    fakes.configure(mode="sleep", pids=fakes.pids, **{who: True})
    run = E.ExternalRun(st, "afni", {"keepFiles": True})
    events, pids = step_until_the_program_runs(run, fakes)
    assert all(alive(p) for p in pids)
    st.stop_computing_alignment = True
    started = time.monotonic()
    rest = drive(run)
    took = time.monotonic() - started
    assert (0.25 < took < 5) if who == "stubborn" else took < 5
    # (keepFiles: the folder stays also after a stop, and the message says where)
    assert rest[0] == ("message", "disp", "(externalAlignment) AFNI 3dAllineate was stopped: the "
                                          "alignment is unchanged. The temporary files were kept "
                                          f"in {run.folder}")
    assert rest[1:] == [("progress", None, ""), ("done", None)]
    assert_untouched(st, before)
    assert all_dead(pids)
    assert os.listdir(scratch) == [os.path.basename(run.folder)]


def test_close_in_the_middle_of_a_run_ends_the_program(fakes, scratch):
    st, G, H, T, target = small_case()
    before = snapshot(st)
    fakes.configure(mode="sleep", pids=fakes.pids)
    run = E.ExternalRun(st, "flirt")
    events, pids = step_until_the_program_runs(run, fakes)
    assert st.currently_computing_alignment and all(alive(p) for p in pids)
    run.close()
    assert run.finished and run.result is None and run.step() == ("done", None)
    assert_untouched(st, before)
    assert os.listdir(scratch) == [] and all_dead(pids)
    run.close()                                         # (closing twice is nothing)
    # closed before anything ran, and while a question waits
    run = E.ExternalRun(st, "flirt")
    run.close()
    assert run.finished and run.step() == ("done", None) and len(fakes.runs()) == 1
    st.xform = st.xform @ np.diag([1.05, 1, 1, 1])
    st.xform_is_rigid_body = False                      # (an alignment with scaling: it asks)
    before = snapshot(st)
    run = E.ExternalRun(st, "flirt")
    while True:
        ev = run.step()
        assert ev[0] != "done" and ev[0] != "progress", ev      # (the question comes first)
        if ev[0] == "question":
            break
    run.close()
    assert run.finished and run.result is None
    assert_untouched(st, before)
    assert len(fakes.runs()) == 1


def test_a_failing_program_raises_with_its_last_lines_and_keeps_its_folder(fakes, scratch):
    st, G, H, T, target = small_case()
    before = snapshot(st)
    fakes.configure(mode="fail")
    run = E.ExternalRun(st, "flirt")
    with pytest.raises(E.ExternalToolError) as caught:
        drive(run)
    error = caught.value
    assert error.returncode == 3 and error.command == run.commands[0]
    assert error.summary == ("(externalAlignment) FSL FLIRT ended with an error (exit status 3). "
                             "The alignment is unchanged.")
    # the log's last 30 lines: the program's output and its error message, in their order
    tail = error.log_tail.splitlines()
    assert len(tail) == E.LOG_TAIL_LINES == 30
    assert tail == [f"line {i}" for i in range(11, 40)] + ["ERROR: something went wrong"]
    # the temporary folder is kept, and the error says where and what was run
    assert error.folder == run.folder and os.listdir(scratch) == [os.path.basename(error.folder)]
    assert sorted(os.listdir(error.folder)) == ["destination.nii", "init.mat", "log.txt",
                                                "source.nii"]
    # the report, what matters most first (an error box shows its beginning): what happened,
    # where the files are, the lines of the output that look like the cause, the last lines,
    # the command
    assert error.log_errors == "ERROR: something went wrong"
    assert str(error) == "\n".join([
        error.summary, f"The temporary files were kept in {error.folder}",
        "Lines of the program's output that look like the cause:", error.log_errors,
        "The program's last lines:", error.log_tail,
        "Command: " + " ".join(shlex.quote(a) for a in run.commands[0])])
    assert run.finished and run.result is None and run.step() == ("done", None)
    assert_untouched(st, before)


@pytest.mark.parametrize("mode, message", [
    ("noresult", "ended without a result that can be read"),
    ("garbage", r"ended without a result that can be read \(.*not a FLIRT matrix"),
    ("nan", "cannot be used: it holds NaN or Inf"),
    ("singular", "cannot be used: it cannot be inverted"),
    ("lastrow", "cannot be used: its last row is not 0 0 0 1"),
    ("stretched", "cannot be used: it is not a rigid-body transformation although 6 degrees of "
                  "freedom were asked for"),
])
def test_a_result_that_cannot_be_read_or_used_is_an_error(mode, message, fakes, scratch):
    st, G, H, T, target = small_case()
    before = snapshot(st)
    M = flirt_matrix_of(st, G, target)
    if mode == "nan":
        M[0, 3] = np.nan
    elif mode == "singular":
        M[:3, 2] = 0
    elif mode == "lastrow":
        M[3] = [0, 0, 0.1, 1]
    elif mode == "stretched":
        M = flirt_matrix_of(st, G, target @ np.diag([1.05, 1, 1, 1]))
    np.savetxt(fakes.result, M, fmt="%.17g")
    fakes.configure(mode=mode if mode in ("noresult", "garbage") else "ok", result=fakes.result)
    run = E.ExternalRun(st, "flirt")
    with pytest.raises(E.ExternalToolError, match=message) as caught:
        drive(run)
    assert caught.value.returncode == 0 and "fake flirt ends" in caught.value.log_tail
    assert "The alignment is unchanged." in caught.value.summary
    assert caught.value.folder == run.folder and os.path.isdir(run.folder)
    assert_untouched(st, before)
    if mode == "stretched":
        # the same result is what a run with 12 degrees of freedom may return
        drive(E.ExternalRun(st, "flirt", {"dof": 12}))
        np.testing.assert_allclose(st.xform, target @ np.diag([1.05, 1, 1, 1]), atol=1e-9)
        assert st.xform_is_rigid_body is False


def test_a_program_that_cannot_be_started_is_an_error(fakes, scratch):
    st, G, H, T, target = small_case()
    before = snapshot(st)
    assert E.find_tool("flirt") is not None             # found, then damaged
    (fakes.fsl / "bin" / "flirt").write_text("#!/no/such/interpreter\n")
    run = E.ExternalRun(st, "flirt")
    with pytest.raises(E.ExternalToolError, match="FSL FLIRT could not be started") as caught:
        drive(run)
    assert caught.value.returncode is None and caught.value.folder == run.folder
    assert os.path.isdir(run.folder)
    assert_untouched(st, before)


def test_a_stop_while_the_result_is_read_counts(fakes):
    """Stop Computing pressed after the program has ended, while its result is read (the user is
    told 'Cancelling alignment computation'): the run ends as stopped, the alignment unchanged
    -- not replaced a moment later."""
    st, G, H, T, target = small_case()
    np.savetxt(fakes.result, flirt_matrix_of(st, G, target), fmt="%.17g")
    fakes.configure(result=fakes.result)
    before = snapshot(st)
    run = E.ExternalRun(st, "flirt")

    def stop_at_reading(ev):
        if ev[:2] == ("progress", 0.9):
            assert st.currently_computing_alignment
            manual.stop_computing(st)           # (the menu item: the stop flag, MATLAB's warning)
    events = drive(run, on_event=stop_at_reading)
    assert ("progress", 0.9, "Reading the result of FSL FLIRT...") in events
    assert events[-1] == ("done", None) and len(fakes.runs()) == 1
    assert run.messages[-1] == ("disp", "(externalAlignment) FSL FLIRT was stopped: the alignment "
                                        "is unchanged.")
    assert_untouched(st, before)


def test_a_stop_at_the_moment_the_run_starts_to_count_as_computing_is_kept(fakes):
    """Stop Computing sets the stop flag only while a run counts as computing. One that arrives
    right when the run starts to count (the window's thread, between two statements of the
    run's) must not be cleared again: the stop flag is cleared before the computing flag is
    set, and the program is never started."""
    st, G, H, T, target = small_case()
    np.savetxt(fakes.result, flirt_matrix_of(st, G, target), fmt="%.17g")
    fakes.configure(result=fakes.result)

    class StoppedRightThen(type(st)):
        @property
        def currently_computing_alignment(self):
            return self.__dict__.get("_computing", False)

        @currently_computing_alignment.setter
        def currently_computing_alignment(self, value):
            self.__dict__["_computing"] = value
            if value:
                self.stop_computing_alignment = True    # (Stop pressed at this very moment)

    racy = StoppedRightThen()
    for name, value in st.__dict__.items():
        setattr(racy, name, value)
    before = snapshot(racy)
    run = E.ExternalRun(racy, "flirt")
    events = drive(run)
    assert events[-1] == ("done", None) and fakes.runs() == []
    assert run.messages[-1] == ("disp", "(externalAlignment) FSL FLIRT was stopped: the alignment "
                                        "is unchanged.")
    assert_untouched(racy, before)


def test_a_rigid_run_from_an_alignment_that_is_not_rigid_asks_first(fakes):
    """After an alignment computed with scaling (computeAlignment's own flag, xform_is_rigid_body
    False) a 6-parameter run asks before it drops the scaling; without one -- the misfit that
    the rotation fields or a rigid-body estimation in voxels (MATLAB's mrAlign) leave -- it only
    says so."""
    st, G, H, T, target = small_case()
    stretched = np.linalg.solve(G, H @ np.diag([1.05, 1.0, 0.97, 1.0]))    # 9 parameters
    st.xform = stretched
    st.xform_is_rigid_body = False                      # (as a 9-parameter run leaves it)
    before = snapshot(st)
    np.savetxt(fakes.result, flirt_matrix_of(st, G, target), fmt="%.17g")
    fakes.configure(result=fakes.result)
    run = E.ExternalRun(st, "flirt")
    events = drive(run)                                 # the default answer: No
    (question,) = [e for e in events if e[0] == "question"]
    assert question[1] == "not_rigid" and question[3:] == (("Yes", "No"), "No")
    off = E.alignment_frames(st).misfit
    what = ("The current alignment is not a rigid-body transformation in mm: it scales or shears "
            f"the source, by up to {off:.2f} mm at its corners (as an alignment with more than 6 "
            "parameters does -- and, when voxels are not cubes, mrAlign's rotation fields and an "
            "alignment computed by MATLAB's mrAlign).")
    assert 0.3 < off < 1.0 and question[2] == (
        f"{what} FSL FLIRT starts from the nearest rigid-body alignment, and with 6 degrees of "
        "freedom its result is a rigid-body alignment too: that scaling or shear will be dropped. "
        "Continue?")
    assert run.last_question == ("not_rigid", "Not a rigid-body alignment", question[2],
                                 ("Yes", "No"), "No")
    assert events[-1] == ("done", None) and fakes.runs() == []
    assert not any(e[0] == "progress" for e in events)
    assert_untouched(st, before)
    # a question closed without an answer is a No too
    run = E.ExternalRun(st, "flirt")
    step_to_the_question(run)
    run.answer(None)
    assert run.step() == ("done", None) and fakes.runs() == []
    # 'Yes': FLIRT starts from the nearest rigid alignment (the polar factor, the centre kept)
    run = E.ExternalRun(st, "flirt", {"keepFiles": True})
    drive(run, {"not_rigid": "Yes"})
    np.testing.assert_allclose(st.xform, target, atol=1e-9)
    assert st.xform_is_rigid_body is True
    A = G @ stretched
    vox_s = np.array(st.inplane_voxel_size)
    nearest = np.eye(4)
    nearest[:3, :3] = polar_by_eigen(A[:3, :3] / vox_s) * vox_s
    c = (np.array(st.inplanes.shape) - 1) / 2
    nearest[:3, 3] = A[:3, :3] @ c + A[:3, 3] - nearest[:3, :3] @ c
    init = E.read_flirt_matrix(os.path.join(run.folder, "init.mat"))
    np.testing.assert_allclose(init, flirt_matrix_of(st, G, np.linalg.solve(G, nearest)),
                               atol=1e-4)
    np.testing.assert_allclose(init[:3, :3].T @ init[:3, :3], np.eye(3), atol=1e-5)
    # no alignment with scaling was computed (the flag is True again after that rigid run): the
    # same misfit is only said -- no question --, and the run goes on from the nearest rigid body
    st.xform = stretched
    assert st.xform_is_rigid_body is True
    run = E.ExternalRun(st, "flirt")
    events = drive(run)
    assert not any(e[0] == "question" for e in events)
    assert run.messages[1] == ("disp", f"(externalAlignment) {what} FSL FLIRT starts from the "
                                       "nearest rigid-body alignment, and its result is a "
                                       "rigid-body alignment.")
    np.testing.assert_allclose(st.xform, target, atol=1e-9)
    # more than 6 degrees of freedom: no question, a message
    st.xform = stretched
    run = E.ExternalRun(st, "flirt", {"dof": 9})
    events = drive(run)
    assert not any(e[0] == "question" for e in events)
    assert run.messages[1] == ("disp", f"(externalAlignment) {what} FSL FLIRT starts from the "
                                       "nearest rigid-body alignment and estimates the scaling "
                                       "itself.")
    np.testing.assert_allclose(st.xform, target, atol=1e-9)


@pytest.mark.parametrize("what", ["far", "scaled"])
def test_an_implausible_result_is_asked_about_and_its_files_kept(what, fakes, scratch):
    st, G, H, T, target = small_case()
    if what == "far":
        wild = np.linalg.solve(G, rigid(0, 0, 0, 300, -400, 0) @ H)
        said = "moves the source's centre by 500 mm"
    else:
        wild = np.linalg.solve(G, H @ np.diag([3.0, 1.0, 1.0, 1.0]))
        said = "scales the source by a factor of 3.00"
    np.savetxt(fakes.result, flirt_matrix_of(st, G, wild), fmt="%.17g")
    fakes.configure(result=fakes.result)
    before = snapshot(st)
    run = E.ExternalRun(st, "flirt", {"dof": 12})
    events = drive(run)                                 # the default answer: No
    (question,) = [e for e in events if e[0] == "question"]
    assert question[1] == "implausible" and question[3:] == (("Yes", "No"), "No")
    assert question[2] == (f"The alignment FSL FLIRT computed {said}. That is rarely right: the "
                           f"program has probably failed (its files were kept in {run.folder}). "
                           "Keep the computed alignment?")
    # the wait bar is closed before the question; declined: nothing changes, the files stay
    assert events.index(("progress", None, "")) < events.index(question)
    assert events[-2:] == [("message", "disp", "(externalAlignment) The alignment FSL FLIRT "
                                               "computed was not kept: the alignment is "
                                               f"unchanged. The temporary files were kept in "
                                               f"{run.folder}"), ("done", None)]
    assert_untouched(st, before)
    assert os.path.isfile(os.path.join(run.folder, "out.mat"))
    assert E.QUESTION_TITLES["implausible"] == "Keep the computed alignment?"
    # 'Yes': kept
    drive(E.ExternalRun(st, "flirt", {"dof": 12}), {"implausible": "Yes"})
    np.testing.assert_allclose(st.xform, wild, atol=1e-8)
    assert st.refreshes == 1


def test_a_crop_region_is_not_used_and_said(fakes):
    st, G, H, T, target = small_case()
    st.crop = np.array([[2, 2, 2], [8, 9, 6]])
    np.savetxt(fakes.result, flirt_matrix_of(st, G, target), fmt="%.17g")
    fakes.configure(result=fakes.result)
    run = E.ExternalRun(st, "flirt")
    drive(run)
    assert run.messages[1] == ("disp", "(externalAlignment) The crop region is not used by FSL "
                                       "FLIRT: the program gets the whole source and destination "
                                       "volumes.")
    np.testing.assert_allclose(st.xform, target, atol=1e-9)
    np.testing.assert_array_equal(st.crop, [[2, 2, 2], [8, 9, 6]])


def step_to_the_question(run):
    """Step a run to its question, which must come before the program is started."""
    while True:
        ev = run.step()
        assert ev[0] not in ("done", "progress"), ev
        if ev[0] == "question":
            return ev


def test_the_runs_protocol_errors(fakes):
    st, G, H, T, target = small_case()
    st.xform = st.xform @ np.diag([1.05, 1, 1, 1])
    st.xform_is_rigid_body = False                      # (an alignment with scaling: it asks)
    run = E.ExternalRun(st, "flirt")
    with pytest.raises(RuntimeError, match="no question is waiting"):
        run.answer("Yes")
    step_to_the_question(run)
    with pytest.raises(RuntimeError, match="answer.. the question before the next step"):
        run.step()
    run.answer("No")
    assert run.step() == ("done", None) and run.step() == ("done", None)


def test_a_slow_programs_clock_moves(fakes):
    st, G, H, T, target = small_case()
    np.savetxt(fakes.result, flirt_matrix_of(st, G, target), fmt="%.17g")
    fakes.configure(result=fakes.result, seconds=1.3)
    run = E.ExternalRun(st, "flirt")
    stamps = []
    events = drive(run, on_event=lambda ev: stamps.append(time.monotonic()))
    running = [e[2] for e in events if e[:2] == ("progress", 0.1)]
    assert running[0] == "FSL FLIRT is running (0:00)" and "FSL FLIRT is running (0:01)" in running
    assert running == sorted(running) and len(set(running)) < len(running)
    # a step never keeps the caller waiting for the program: it comes back every POLL_SECONDS
    # (0.2 s; far less than the 1.3 s the program takes, also on a busy computer)
    first = events.index(("progress", 0.1, running[0]))
    last = len(events) - 1 - events[::-1].index(("progress", 0.1, running[-1]))
    assert E.POLL_SECONDS == 0.2 and max(np.diff(stamps[first:last + 1])) < 1.0
    assert 1.2 < run.seconds < 10 and "ran for 0:0" in run.messages[-1][1]
    np.testing.assert_allclose(st.xform, target, atol=1e-9)


# ----------------------------------------------------------------------------------------------
# scripts and the menu
# ----------------------------------------------------------------------------------------------
def test_external_alignment_runs_to_the_end_with_its_callbacks(fakes, headless_ui, scratch):
    st, G, H, T, target = small_case()
    st.xform = np.linalg.solve(G, H @ np.diag([1.05, 1.0, 1.0, 1.0]))
    st.xform_is_rigid_body = False                      # (an alignment with scaling: it asks)
    start = st.xform.copy()
    np.savetxt(fakes.result, flirt_matrix_of(st, G, target), fmt="%.17g")
    fakes.configure(result=fakes.result)
    # by default: the default answer (No to the question: nothing runs) -- the question said
    # as a warning, so that a script sees why --, the messages to mlr
    assert E.external_alignment(st, "flirt") is None
    np.testing.assert_array_equal(st.xform, start)
    assert fakes.runs() == []
    (warning,) = headless_ui.warnings
    assert warning.startswith("(externalAlignment) The current alignment is not a rigid-body "
                              "transformation in mm: ")
    assert warning.endswith("Continue? -- answered 'No' (ask=... of external_alignment answers "
                            "the questions)")
    assert headless_ui.messages == ["(externalAlignment) FSL FLIRT: FSL 9.8.7 (flirt version 1.0 "
                                    f"(fake)), found in {fakes.fsl} ($MRPY_FSLDIR)."]
    # with the callbacks
    asked, bars, said = [], [], []

    def ask(key, text, choices, default):
        asked.append((key, choices, default))
        return "Yes"
    out = E.external_alignment(st, "flirt", {"dof": 6}, ask=ask,
                               progress=lambda fraction, text: bars.append((fraction, text)),
                               on_message=lambda kind, text: said.append((kind, text)))
    np.testing.assert_allclose(out, target, atol=1e-9)
    np.testing.assert_array_equal(out, st.xform)
    assert asked == [("not_rigid", ("Yes", "No"), "No")]
    assert bars[0] == (0.0, "Writing the volumes for FSL FLIRT...") and bars[-1] == (None, "")
    assert bars[-2] == (0.9, "Reading the result of FSL FLIRT...")
    assert [kind for kind, _t in said] == ["disp"] * 4 and "Command (run in" in said[1][1]
    assert len(headless_ui.messages) == 1               # (nothing more through mlr)
    # a refusal is a warning through mlr
    st.currently_computing_alignment = True
    assert E.external_alignment(st, "flirt") is None
    assert headless_ui.warnings == [warning, "(computeAlignment) An alignment is already being "
                                             "computed"]
    st.currently_computing_alignment = False
    # a failing program raises
    fakes.configure(mode="fail")
    with pytest.raises(E.ExternalToolError, match="exit status 3"):
        E.external_alignment(st, "flirt", ask=ask, on_message=lambda *a: None)
    assert not st.currently_computing_alignment


def test_external_alignment_interrupted_leaves_no_program_running(fakes, scratch):
    st, G, H, T, target = small_case()
    before = snapshot(st)
    fakes.configure(mode="sleep", pids=fakes.pids)

    def progress(fraction, text):
        if fraction == 0.1 and fakes.pids.exists():
            raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        E.external_alignment(st, "flirt", progress=progress, on_message=lambda *a: None)
    pids = json.loads(fakes.pids.read_text())
    assert all_dead(pids) and os.listdir(scratch) == []
    assert_untouched(st, before)


def test_the_menu_command_asks_the_parameters_then_runs(fakes, headless_ui, monkeypatch):
    st, G, H, T, target = small_case()
    np.savetxt(fakes.result, flirt_matrix_of(st, G, target), fmt="%.17g")
    fakes.configure(result=fakes.result)
    # the window's hook: the dialog, then compute(method, params) with the dialog's answer
    hooked = []

    def compute(method, params):
        hooked.append((method, params))
        return "started"
    assert E.external_alignment_menu(st, "flirt", compute=compute) == "started"
    (dialog,) = headless_ui.calls_to("params_dialog")
    assert dialog.args == ("Compute Alignment with FSL FLIRT",) and dialog.kwargs["modal"] is True
    ((method, params),) = hooked
    assert method == "flirt" and E.check_params(st, "flirt", params) == E.default_params(
        st, "flirt")
    assert fakes.runs() == []                           # (the hook runs it, not the command)
    # no hook: the run at once; its xform
    out = E.external_alignment_menu(st, "flirt")
    np.testing.assert_allclose(out, target, atol=1e-9)
    np.testing.assert_array_equal(out, st.xform)
    assert len(headless_ui.calls_to("params_dialog")) == 2 and len(fakes.runs()) == 1
    # params given (a script): no dialog
    manual.undo_last_alignment(st)
    out = E.external_alignment_menu(st, "flirt", params={"dof": 12})
    np.testing.assert_allclose(out, target, atol=1e-9)
    assert len(headless_ui.calls_to("params_dialog")) == 2
    assert fakes.runs()[-1]["args"][8:10] == ["-dof", "12"]
    assert E.external_alignment_menu(st, "flirt", compute=compute, params={"dof": 7}) == "started"
    assert hooked[-1] == ("flirt", {"dof": 7})
    # the dialog cancelled: nothing
    monkeypatch.setattr(headless_ui, "params_dialog", lambda *a, **k: None)
    assert E.external_alignment_menu(st, "flirt") is None
    assert E.external_alignment_menu(st, "flirt", compute=compute) is None
    assert len(hooked) == 2 and len(fakes.runs()) == 2
    with pytest.raises(ValueError, match="no method 'spm'"):
        E.external_alignment_menu(st, "spm")


def test_the_menu_command_refuses_before_its_dialog(tmp_path, headless_ui, monkeypatch):
    isolate(monkeypatch, tmp_path)
    hooked = []
    for change, text in (("computing", "(computeAlignment) An alignment is already being "
                                       "computed"),
                         ("volume", "(computeAlignment) Load source and destination volumes "
                                    "before computing alignment"),
                         ("xform", "(computeAlignment) Initialize aligment or load a previously "
                                   "saved alignment before computing."),
                         ("program", None)):
        st, *_ = small_case()
        if change == "computing":
            st.currently_computing_alignment = True
        elif change == "volume":
            st.volume = None
        elif change == "xform":
            st.xform = None
        for command in (E.external_alignment_menu, E.MENU_COMMANDS["flirtAlignmentMenuItem"]):
            kwargs = {"method": "flirt"} if command is E.external_alignment_menu else {}
            assert command(st, compute=lambda *a: hooked.append(a), **kwargs) is None
            assert headless_ui.warnings[-1] == (text or E.tool_not_found_text("flirt"))
    assert len(headless_ui.warnings) == 8 and hooked == []
    assert headless_ui.calls_to("params_dialog") == []
    assert "MRPY_FSLDIR" in headless_ui.warnings[-1]


def test_menu_commands_run_each_method(fakes, headless_ui):
    st, G, H, T, target = small_case()
    hooked = []
    for tag, method in (("antsAlignmentMenuItem", "ants"), ("afniAlignmentMenuItem", "afni"),
                        ("flirtAlignmentMenuItem", "flirt"),
                        ("bbregisterAlignmentMenuItem", "bbregister")):
        assert E.MENU_COMMANDS[tag](st, compute=lambda m, p: hooked.append((m, p)) or True) is True
        assert hooked[-1][0] == method
        assert E.check_params(st, method, hooked[-1][1]) == E.default_params(st, method)
        assert headless_ui.calls_to("params_dialog")[-1].args == (E.METHODS[method]["title"],)
    assert len(hooked) == 4 and fakes.runs() == []


# ----------------------------------------------------------------------------------------------
# the real programs (each test is skipped where find_tool does not find its program)
# ----------------------------------------------------------------------------------------------
SMALL = dict(dshape=(48, 55, 45), dvox=(3.0, 3.0, 3.0), sshape=(32, 32, 12), svox=(5.0, 5.0, 6.0))


def real_tool(method):
    """The real program of ``method`` on this computer; without it the test is skipped."""
    tool = E.find_tool(method)
    if tool is None:
        cfg = E.TOOLS[method]
        pytest.skip(f"{cfg['package']}'s {cfg['programs'][0]} was not found on this computer "
                    f"(align/external.py find_tool; set {cfg['variable']} to run this test)")
    return tool


def real_run(st, method, params=None):
    """A whole run by the real program, its questions answered Yes: ``(xform, messages)``."""
    said = []
    out = E.external_alignment(st, method, params, ask=lambda *a: "Yes",
                               on_message=lambda kind, text: said.append((kind, text)))
    assert not st.currently_computing_alignment and not st.stop_computing_alignment
    return out, said


def error_mm(xform, true, st, G):
    return corner_error(xform, true, st.inplanes.shape, G)


@pytest.mark.parametrize("dst_R, src_R", [
    (None, None), (MIRROR, None), (None, MIRROR), (OBLIQUE @ MIRROR, TILTED),
    (OBLIQUE, TILTED @ MIRROR)],
    ids=["both-positive", "destination-mirrored", "source-mirrored", "oblique-1", "oblique-2"])
def test_real_flirt_reads_an_init_matrix_as_the_conversion_writes_it(dst_R, src_R, tmp_path):
    """FLIRT's convention, exactly and without its optimiser: ``flirt -applyxfm -init`` resamples
    a source that is linear in the destination's voxel coordinates (under a known xform) onto the
    destination's grid -- trilinear interpolation gives that linear function back exactly, at
    every destination voxel the source covers, only if FLIRT reads the matrix as
    flirt_init_matrix writes it (the count from the other end for a positive determinant)."""
    tool = real_tool("flirt")
    vox_d, shape_d, vox_s, shape_s = (1.5, 1.5, 2.0), (40, 44, 36), (2.5, 2.5, 3.0), (14, 12, 8)
    G = frame(np.eye(4) if dst_R is None else dst_R, vox_d, shape_d, (1, 2, 3))
    H = frame(np.eye(4) if src_R is None else src_R, vox_s, shape_s, (3, 0, 5))
    X = np.linalg.solve(G, H)
    a, b = np.array([1.0, -2.0, 0.5]), 100.0
    idx = np.stack(np.meshgrid(*[np.arange(n) for n in shape_s], indexing="ij"), -1)
    source = (idx @ X[:3, :3].T + X[:3, 3]) @ a + b
    src_frame, src_vox = E.write_volume(tmp_path / "source.nii", source, H)
    dst_frame, dst_vox = E.write_volume(tmp_path / "destination.nii", np.zeros(shape_d), G)
    F_s = E.fsl_frame(src_frame, src_vox, shape_s)
    F_d = E.fsl_frame(dst_frame, dst_vox, shape_d)
    qidx = np.stack(np.meshgrid(*[np.arange(n) for n in shape_d], indexing="ij"), -1)
    p = (qidx - X[:3, 3]) @ np.linalg.inv(X[:3, :3]).T      # the source voxel at each of them
    covered = np.all((p >= 1) & (p <= np.array(shape_s) - 2), axis=-1)
    assert covered.sum() > 1000

    def resampled(matrix, name):
        np.savetxt(tmp_path / (name + ".mat"), matrix, fmt="%.12g")
        done = subprocess.run([tool.programs["flirt"], "-in", "source.nii", "-ref",
                               "destination.nii", "-applyxfm", "-init", name + ".mat", "-out",
                               name + ".nii"], cwd=tmp_path, env=tool.environment(),
                              stdin=subprocess.DEVNULL, capture_output=True, text=True,
                              timeout=300)
        assert done.returncode == 0, done.stdout + done.stderr
        return np.asarray(nifti.read_nifti(str(tmp_path / (name + ".nii")))[0])

    got = resampled(E.flirt_init_matrix(X, F_s, F_d), "right")
    np.testing.assert_allclose(got[covered], (qidx @ a + b)[covered], atol=0.02)
    # the same xform in plain scaled voxels (no count from the other end) is another matrix,
    # and FLIRT then puts the source elsewhere (mirrored; shifted when both headers are
    # positive)
    plain = np.diag([*dst_vox, 1.0]) @ X @ np.linalg.inv(np.diag([*src_vox, 1.0]))
    wrong = resampled(plain, "plain")
    assert np.abs(wrong[covered] - (qidx @ a + b)[covered]).max() > 1


@pytest.mark.parametrize("dst_R, src_R", [(None, None), (OBLIQUE @ MIRROR, TILTED)],
                         ids=["cardinal", "oblique-mirrored"])
def test_real_flirt_run_recovers_a_known_motion_within_its_precision(dst_R, src_R):
    """A whole run by FLIRT. Its optimiser stops 2 to 3 mm from the truth on these phantoms
    (0.1 to 0.6 mm away when started at the truth): the conversion is checked exactly above,
    the recovery loosely here."""
    real_tool("flirt")
    st, true, G = phantom_case(dst_R, src_R)
    assert 12 < error_mm(st.xform, true, st, G) < 16
    out, said = real_run(st, "flirt")
    assert error_mm(out, true, st, G) < 4.5
    np.testing.assert_array_equal(out, st.xform)
    assert st.xform_is_rigid_body is True and st.refreshes == 1
    assert any("-dof 6 -cost corratio -searchcost corratio -nosearch" in text
               for _kind, text in said)
    # started at the truth, it stays there
    st.xform = true.copy()
    out, _said = real_run(st, "flirt")
    assert error_mm(out, true, st, G) < 1.5
    # the other degrees of freedom and the searches are options FLIRT takes (a search can end
    # anywhere -- measured: 3 to 20 mm from the truth for starts 36 and 62 mm away --: started at
    # the truth it is only asked to come back with an alignment in the neighbourhood)
    for params, limit in (({"dof": 7}, 6.0), ({"dof": 9, "cost": "normmi"}, 6.0),
                          ({"dof": 12, "search": "moderate"}, 10.0),
                          ({"search": "full", "cost": "mutualinfo"}, 30.0)):
        st.xform = true.copy()
        out, _said = real_run(st, "flirt", params)
        assert error_mm(out, true, st, G) < limit, params
        assert st.xform_is_rigid_body == (params.get("dof", 6) == 6)


@pytest.mark.parametrize("dst_R, src_R, resampled", [
    (None, None, False), (MIRROR, None, False), (rot(0, 90), rot(2, 90) @ MIRROR, False),
    (OBLIQUE, None, True), (None, TILTED, True), (OBLIQUE @ MIRROR, TILTED, True)],
    ids=["cardinal", "cardinal-mirrored", "cardinal-turned", "oblique-destination",
         "oblique-source", "oblique-both-mirrored"])
def test_real_3dallineate_recovers_a_known_motion(dst_R, src_R, resampled):
    """A whole run by 3dAllineate from 13 to 14 mm away: within 0.3 mm of the truth (measured:
    0.03 to 0.08 mm), also when the destination has to be resampled for it."""
    real_tool("afni")
    st, true, G = phantom_case(dst_R, src_R)
    assert 12 < error_mm(st.xform, true, st, G) < 16
    out, said = real_run(st, "afni")
    assert error_mm(out, true, st, G) < 0.3
    np.testing.assert_array_equal(out, st.xform)
    assert st.xform_is_rigid_body is True and st.refreshes == 1
    assert any("resampled" in text for _kind, text in said) == resampled
    assert any("-warp shift_rotate -cost lpa+ZZ -source_automask+4 -onepass" in text
               for _kind, text in said)


def test_real_3dallineate_with_more_degrees_of_freedom_and_a_reversed_contrast():
    real_tool("afni")
    for params, invert, limit in (({"dof": 9}, False, 0.5), ({"dof": 12}, False, 0.6),
                                  ({"cost": "lpc+ZZ"}, True, 0.4), ({"cost": "nmi"}, True, 0.4)):
        st, true, G = phantom_case(OBLIQUE @ MIRROR, TILTED, invert=invert)
        out, _said = real_run(st, "afni", params)
        assert error_mm(out, true, st, G) < limit, params
        assert st.xform_is_rigid_body == (params.get("dof", 6) == 6)


def test_real_3dallineate_two_pass_search_from_far_away():
    """The 'large' search (3dAllineate -twopass -maxrot 45 -maxshf 40) from 36 mm away, on a
    small phantom (the two passes take about 10 s there, 40 to 70 s on a real head)."""
    real_tool("afni")
    st, true, G = phantom_case(OBLIQUE, TILTED, truth=(8, -6, 7, 9, -10, 8), **SMALL)
    assert error_mm(st.xform, true, st, G) > 30
    out, said = real_run(st, "afni", {"search": "large"})
    assert error_mm(out, true, st, G) < 1.0             # (measured: 0.3 mm; voxels of 5 mm)
    assert any("-twopass -maxrot 45 -maxshf 40" in text for _kind, text in said)


@pytest.mark.parametrize("params, invert", [
    ({}, False), ({"dof": 9, "search": "medium", "cost": "lpc+ZZ"}, True),
    ({"dof": 12, "search": "large", "epiStrip": "None"}, False)],
    ids=["rigid", "nine-big_move-reversed", "affine-large_move"])
def test_real_align_epi_anat_on_a_phantom(params, invert):
    """align_epi_anat.py (run with this Python) on a small phantom without a skull to strip:
    its matrix file and the matrix's direction, with an oblique destination (resampled for
    it). Measured: 0.2 mm from the truth (voxels of 5 mm), 2 to 6 s."""
    tool = real_tool("afni")
    if "align_epi_anat.py" not in tool.programs:
        pytest.skip(f"AFNI's folder {tool.folder} has no align_epi_anat.py")
    st, true, G = phantom_case(OBLIQUE, TILTED, invert=invert, **SMALL)
    out, said = real_run(st, "afni", {"program": "align_epi_anat.py", "anatHasSkull": False,
                                      **params})
    assert error_mm(out, true, st, G) < 1.0
    assert st.xform_is_rigid_body == (params.get("dof", 6) == 6)
    assert any("resampled" in text for _kind, text in said)
    assert any(f"{sys.executable} {tool.programs['align_epi_anat.py']} -anat destination.nii "
               "-epi source.nii" in text for _kind, text in said)


def freesurfer_file(*parts):
    """A file of the FreeSurfer installation on this computer (its sample data); the test is
    skipped without FreeSurfer or without the file."""
    path = os.path.join(real_tool("bbregister").folder, *parts)
    if not os.path.isfile(path):
        pytest.skip(f"FreeSurfer's {'/'.join(parts)} is not there")
    return path


def test_real_align_epi_anat_on_a_head_with_its_skull():
    """align_epi_anat.py as it is meant to be used: a T1-weighted head with its skull
    (FreeSurfer's sample-001.mgz, every second voxel) and an EPI-like source cut out of it (3 mm
    voxels, 30 slices, the contrast reversed) at a tilt of 18 degrees, 14 mm away. The script
    strips the skull (3dSkullStrip), masks the source (3dAutomask) and aligns with lpc+ZZ.
    Measured: 0.02 mm from the truth, 32 s."""
    tool = real_tool("afni")
    if "align_epi_anat.py" not in tool.programs:
        pytest.skip(f"AFNI's folder {tool.folder} has no align_epi_anat.py")
    mgh = load_mgh(freesurfer_file("subjects", "sample-001.mgz"))
    V = np.asarray(mgh.vol, dtype=float)[::2, ::2, ::2]
    G = np.array(mgh.M, float) @ np.diag([2.0, 2.0, 2.0, 1.0])
    vox_d, vox_s, shape_s = np.asarray(mgh.delta, float).ravel() * 2, (3.0, 3.0, 3.0), (64, 64, 30)
    bright = np.argwhere(V > np.percentile(V, 80))
    centre = (G @ np.append(bright.mean(0), 1))[:3]
    H = frame(TILTED @ np.diag([-1.0, -1.0, 1.0, 1.0]), vox_s, shape_s, centre + [0, 0, 10])
    true = np.linalg.solve(G, np.linalg.inv(rigid(3, 2, -2.5, 2, -3, 1.5, centre=centre)) @ H)
    S = nm.interp_volume(V, true, shape_s)
    S[np.isnan(S)] = 0
    inside = blur((S > 0.25 * np.percentile(S, 99)).astype(float), 2) > 0.5
    top = np.percentile(S[inside], 99.5)
    epi = np.where(inside, np.clip(top - S, 0, None) + 0.15 * top, 0.0)
    epi = np.clip(epi + 0.01 * top * np.random.default_rng(3).normal(size=epi.shape), 0, None)
    st = make_state(V, epi, G, vox_d, vox_s, np.linalg.solve(G, H), H)
    st.reverse_contrast_alignment = True
    assert 12 < error_mm(st.xform, true, st, G) < 16
    out, said = real_run(st, "afni", {"program": "align_epi_anat.py"})
    assert error_mm(out, true, st, G) < 1.0
    assert any("-anat_has_skull yes -epi_strip 3dAutomask -cost lpc+ZZ -rigid_body" in text
               for _kind, text in said)


def fsaverage_case():
    """FreeSurfer's fsaverage as the subject: the destination its T1.mgz (with its header), the
    source a slab cut out of its brain.mgz (72 x 72 x 36 voxels of 2.5 x 2.5 x 3 mm, tilted
    and mirrored) where a known motion puts it: ``(state, true xform, G_d, subject folder)``."""
    subject = os.path.dirname(os.path.dirname(freesurfer_file("subjects", "fsaverage", "mri",
                                                              "orig.mgz")))
    dest = load_mgh(freesurfer_file("subjects", "fsaverage", "mri", "T1.mgz"))
    brain = load_mgh(freesurfer_file("subjects", "fsaverage", "mri", "brain.mgz"))
    G, Gb = np.array(dest.M, float), np.array(brain.M, float)
    vox_s, shape_s = (2.5, 2.5, 3.0), (72, 72, 36)
    centre = (Gb @ np.array([127.5, 127.5, 127.5, 1]))[:3] + [0, -15, 5]
    H = frame(rigid(-10, 3, 5, 0, 0, 0) @ MIRROR, vox_s, shape_s, centre)
    placed = np.linalg.inv(rigid(2.5, -2, 3, 3, -3.5, 2.5, centre=centre)) @ H
    S = nm.interp_volume(np.asarray(brain.vol, dtype=float), np.linalg.solve(Gb, placed), shape_s)
    S[np.isnan(S)] = 0
    S = np.clip(S + np.random.default_rng(5).normal(size=S.shape), 0, None)
    st = make_state(np.asarray(dest.vol, dtype=float), S, G, np.asarray(dest.delta, float).ravel(),
                    vox_s, np.linalg.solve(G, H), H)
    return st, np.linalg.solve(G, placed), G, subject


def test_real_freesurfer_lta_is_read_as_freesurfer_writes_it(tmp_path):
    """The LTA convention, exactly and without bbregister's optimiser: the LTA that
    ``tkregister2_cmdl --regheader`` writes for the temporary source and the subject (the
    registration the two headers stand for; the program bbregister writes its own LTA with)
    converts to the alignment the source was written with."""
    tool = real_tool("bbregister")
    program = os.path.join(tool.folder, "bin", "tkregister2_cmdl")
    if not os.path.isfile(program):
        pytest.skip("FreeSurfer's tkregister2_cmdl is not there")
    st, true, G, subject = fsaverage_case()
    fr = E.alignment_frames(st)
    src_frame, _vox = E.write_volume(tmp_path / "source.nii", st.inplanes, fr.H)
    done = subprocess.run([program, "--mov", "source.nii", "--s", os.path.basename(subject),
                           "--regheader", "--reg", "header.dat", "--ltaout", "header.lta",
                           "--noedit"], cwd=tmp_path, stdin=subprocess.DEVNULL,
                          env=tool.environment({"SUBJECTS_DIR": os.path.dirname(subject)}),
                          capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout + done.stderr
    lta = E.read_lta(tmp_path / "header.lta")
    assert lta["type"] == 0 and lta["src"] is not None and lta["dst"] is not None
    np.testing.assert_array_equal(lta["src"]["volume"], st.inplanes.shape)
    np.testing.assert_allclose(E.lta_geometry_frame(lta["src"]), src_frame, atol=1e-4)
    orig = load_mgh(os.path.join(subject, "mri", "orig.mgz"), header_only=True)
    np.testing.assert_allclose(E.lta_geometry_frame(lta["dst"]), np.asarray(orig.M, float),
                               atol=1e-4)
    got = E.lta_to_xform(lta, fr.G_d, src_frame)
    assert error_mm(got, st.xform, st, G) < 1e-3        # (measured: 0.00004 mm)
    # without the file's own geometries: the same, from the two files' headers
    bare = {"type": 0, "matrix": lta["matrix"], "src": None, "dst": None}
    assert error_mm(E.lta_to_xform(bare, fr.G_d, orig_frame=np.asarray(orig.M, float)),
                    st.xform, st, G) < 1e-3


def test_real_bbregister_run_on_fsaverage():
    """A whole run by bbregister (about a minute): the destination checked against the subject
    (it is the subject's T1.mgz: correlation close to 1), then --init-header --t1 --6 from 14.5
    mm away. bbregister's optimum on fsaverage -- an average brain -- is 1.3 mm from where the
    source was cut out, whatever its start: the conversion is checked exactly above, the recovery
    loosely here."""
    real_tool("bbregister")
    st, true, G, subject = fsaverage_case()
    assert 13 < error_mm(st.xform, true, st, G) < 16
    out, said = real_run(st, "bbregister", {"subject": subject})
    assert error_mm(out, true, st, G) < 3.0
    np.testing.assert_array_equal(out, st.xform)
    assert st.xform_is_rigid_body is True and st.refreshes == 1
    texts = [text for _kind, text in said]
    matched = "(externalAlignment) The destination matches the subject's mri/orig.mgz where " \
              "their headers put them (correlation "
    (checked,) = [t for t in texts if t.startswith(matched)]
    assert float(checked[len(matched):-2]) > 0.9
    assert any(f"--s fsaverage --sd {os.path.dirname(subject)} --mov source.nii --init-header "
               "--t1 --6 --lta out.lta --tmp tmp" in t for t in texts)
    assert st.old_xform is not None and manual.undo_last_alignment(st) is not None


@pytest.mark.parametrize("dst_R, src_R", [(None, None), (MIRROR, None),
                                          (OBLIQUE, TILTED @ MIRROR)],
                         ids=["both-positive", "destination-mirrored", "oblique-mirrored"])
def test_real_ants_recovers_a_known_motion(dst_R, src_R):
    """A whole run by antsRegistration (ANTs was not installed where this was written: this
    test has only ever been skipped there). ITK's transform runs from the fixed image (the
    destination) to the moving one (the source), in LPS mm: a conversion read the wrong way
    round, or without the LPS flips, misses by far more than the 1 mm allowed."""
    real_tool("ants")
    st, true, G = phantom_case(dst_R, src_R)
    assert 12 < error_mm(st.xform, true, st, G) < 16
    out, said = real_run(st, "ants")
    assert error_mm(out, true, st, G) < 1.0, [text for _kind, text in said]
    assert st.xform_is_rigid_body is True
    for dof in (7, 12):
        st.xform = true.copy()
        out, said = real_run(st, "ants", {"dof": dof})
        assert error_mm(out, true, st, G) < 1.5, [text for _kind, text in said]
        assert st.xform_is_rigid_body is False


# ----------------------------------------------------------------------------------------------
# the ANTs path against ITK itself: ANTs is built on ITK, reads images and writes its transforms
# with it. FSL's own Python has SimpleITK (ITK's Python interface), so this runs where FSL is
# installed -- also where antsRegistration is not.
# ----------------------------------------------------------------------------------------------
ITK_HELPER = '''"""Run by FSL's Python (SimpleITK = ITK): what ITK itself does with the files and transforms of
tests/test_align_external.py. No import of mrpytools here.
  frame <image>                               -> JSON: ITK's index -> physical (LPS) frame
  write <out.mat> <9 matrix> <3 translation> <3 centre>
                                              -> an AffineTransform written by ITK
  resample <moving> <fixed> <transform> <out> -> ITK's own resampling of moving onto fixed's grid
"""
import json
import sys

import SimpleITK as sitk

command = sys.argv[1]
if command == "frame":
    image = sitk.ReadImage(sys.argv[2])
    print(json.dumps({"origin": image.GetOrigin(), "spacing": image.GetSpacing(),
                      "direction": image.GetDirection()}))
elif command == "write":
    numbers = [float(x) for x in sys.argv[3:18]]
    transform = sitk.AffineTransform(3)
    transform.SetMatrix(numbers[:9])
    transform.SetTranslation(numbers[9:12])
    transform.SetCenter(numbers[12:15])
    sitk.WriteTransform(transform, sys.argv[2])
    print(json.dumps({"point": transform.TransformPoint((10.0, -20.0, 30.0))}))
elif command == "resample":
    moving = sitk.ReadImage(sys.argv[2], sitk.sitkFloat64)
    fixed = sitk.ReadImage(sys.argv[3])
    transform = sitk.ReadTransform(sys.argv[4])
    out = sitk.Resample(moving, fixed, transform, sitk.sitkLinear, 0.0, sitk.sitkFloat64)
    sitk.WriteImage(sitk.Cast(out, sitk.sitkFloat32), sys.argv[5])
    print(json.dumps({"class": transform.GetName()}))
'''


def fsl_itk(tmp_path):
    """ITK through SimpleITK in FSL's own Python: ``itk(command, *args)`` runs :data:`ITK_HELPER`
    there and returns its JSON. The test is skipped where FSL is not found or its Python has no
    SimpleITK."""
    tool = real_tool("flirt")
    env = tool.environment()
    env.pop("PYTHONPATH", None)             # (FSL's Python must not load this Python's packages)
    python = next((p for p in (os.path.join(tool.folder, "bin", name)
                               for name in ("python3", "fslpython", "python"))
                   if os.path.isfile(p)), None)
    if python is None:
        pytest.skip(f"FSL in {tool.folder} has no Python of its own (bin/python3): no ITK to check "
                    "the ANTs path against")
    probe = subprocess.run([python, "-I", "-c", "import SimpleITK"], env=env,
                           stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=300)
    if probe.returncode != 0:
        pytest.skip(f"FSL's Python ({python}) has no SimpleITK: no ITK to check the ANTs path "
                    "against")
    helper = tmp_path / "itk_helper.py"
    helper.write_text(ITK_HELPER)

    def itk(*args):
        done = subprocess.run([python, "-I", str(helper), *[str(a) for a in args]], env=env,
                              stdin=subprocess.DEVNULL, capture_output=True, text=True,
                              timeout=300)
        assert done.returncode == 0, done.stdout + done.stderr
        return json.loads(done.stdout.strip().splitlines()[-1])
    return itk


@pytest.mark.parametrize("dst_R, src_R, affine", [
    (None, None, False), (OBLIQUE, MIRROR, False),
    (rot(0, 90) @ MIRROR @ OBLIQUE, TILTED, True)],
    ids=["both-positive", "oblique-and-mirrored", "turned-mirrored-oblique-affine"])
def test_real_itk_reads_the_ants_files_and_transform_as_the_conversion_does(dst_R, src_R, affine,
                                                                            tmp_path):
    """Everything of the ANTs path but antsRegistration's own command line, against ITK: (1)
    ITK's index -> physical frame of the two files an ANTs run writes is LPS @ the file's frame
    (mirrored, turned and oblique headers); (2) an affine transform made from a known xform by
    the conversion's convention -- ITK's fixed image the destination, its moving image the
    source, p_moving = A (p_fixed - c) + c + t in LPS mm --, written by ITK itself as a .mat
    (the format of antsRegistration's 0GenericAffine.mat), is read by read_itk_affine and
    converted back to that xform; (3) ITK's own resampling of the source onto the destination's
    grid with that transform gives back the linear ramp both volumes were made from -- which
    it does only if the transform runs the way the conversion says."""
    itk = fsl_itk(tmp_path)
    vox_d, shape_d, vox_s, shape_s = (1.6, 1.3, 2.0), (48, 56, 40), (2.5, 2.0, 3.0), (20, 24, 12)
    centre = np.array([5.0, -8.0, 12.0])
    G = frame(np.eye(4) if dst_R is None else dst_R, vox_d, shape_d, centre)
    S = frame(np.eye(4) if src_R is None else src_R, vox_s, shape_s, centre + [3.0, -4.0, 5.0])
    S_true = S
    if affine:
        stretch, about = np.eye(4), np.eye(4)
        stretch[:3, :3] = [[1.05, 0.03, 0.0], [0.0, 0.96, -0.02], [0.01, 0.0, 1.02]]
        about[:3, 3] = centre + [3.0, -4.0, 5.0]
        S_true = about @ stretch @ np.linalg.inv(about) @ S
    X_true = np.linalg.solve(G, S_true)
    a, b = np.array([0.7, -1.3, 0.45]), 500.0

    def ramp(F, shape):                 # a linear function of the mm, on a grid with the frame F
        idx = np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"), -1)
        return (idx @ F[:3, :3].T + F[:3, 3]) @ a + b

    # the two files as an ANTs run writes them, from a rigid alignment near the truth
    X0 = np.linalg.solve(G, rigid(3, -2, 2.5, 3, -4, 3.5, centre=centre) @ S)
    st = make_state(ramp(G, shape_d), ramp(S_true, shape_s), G, vox_d, vox_s, X0)
    run = E.ExternalRun(st, "ants", {"dof": 12 if affine else 6})
    job = run._prepare_ants(SimpleNamespace(programs={"antsRegistration": "antsRegistration"}),
                            str(tmp_path), E.alignment_frames(st))
    src_file = np.asarray(nifti.read_header(str(tmp_path / "source.nii")).sform44, float)
    dst_file = np.asarray(nifti.read_header(str(tmp_path / "destination.nii")).sform44, float)
    # (1) ITK's frames
    for name, F, shape in (("source.nii", src_file, shape_s),
                           ("destination.nii", dst_file, shape_d)):
        info = itk("frame", tmp_path / name)
        M = np.eye(4)
        M[:3, :3] = np.array(info["direction"]).reshape(3, 3) * np.array(info["spacing"])
        M[:3, 3] = info["origin"]
        assert corner_error(M, LPS @ F, shape, np.eye(4)) < 1e-4, name
    # (2) the truth as ITK's transform, written by ITK, read and converted by the module
    T = dst_file @ X_true @ np.linalg.inv(src_file)         # source mm -> destination mm (RAS)
    F = LPS @ np.linalg.inv(T) @ LPS                        # fixed LPS -> moving LPS
    c = np.array([10.0, -20.0, 30.0])
    A = F[:3, :3]
    t = F[:3, 3] - c + A @ c
    mat = tmp_path / "out_0GenericAffine.mat"
    info = itk("write", mat, *A.ravel(), *t, *c)
    np.testing.assert_allclose(info["point"], A @ (np.array([10.0, -20.0, 30.0]) - c) + c + t,
                               atol=1e-9)
    assert list(E.read_mat_v4(str(mat))) == ["AffineTransform_double_3_3", "fixed"]
    A2, t2, c2 = E.read_itk_affine(str(mat))
    np.testing.assert_allclose(A2, A, atol=1e-12)
    np.testing.assert_allclose(t2, t, atol=1e-12)
    np.testing.assert_allclose(c2, c, atol=1e-12)
    assert corner_error(job.read(), X_true, shape_s, G) < 1e-6
    # (3) ITK's own resampling with it
    out = tmp_path / "resampled.nii"
    itk("resample", tmp_path / "source.nii", tmp_path / "destination.nii", mat, out)
    got = np.asarray(nifti.read_nifti(str(out))[0], float).reshape(shape_d)
    idx = np.stack(np.meshgrid(*[np.arange(n) for n in shape_d], indexing="ij"), -1)
    back = (idx - X_true[:3, 3]) @ np.linalg.inv(X_true[:3, :3]).T     # the source voxel there
    inside = np.all((back >= 1) & (back <= np.array(shape_s) - 2), axis=-1)
    assert inside.sum() > 1000
    np.testing.assert_allclose(got[inside], ramp(G, shape_d)[inside], atol=0.01)
