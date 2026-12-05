"""Synthetic data for the tutorials' end-to-end tests (tests/test_tutorials.py).

One subject's head, as a smooth synthetic brain:

* the canonical volume -- the head sampled on a 2 mm grid in scanner frame A (``qA``), its
  header's qform and sform both ``qA`` with code 1, as Import FreeSurfer subject writes
  ``<subject>_mprage_pp``;
* a session in scanner frame B, the head moved by the rigid transform ``T`` (frame B mm -> frame A
  mm): the session anatomy on a 2.5 mm grid (``qB_anat``) and four EPI runs on a 3 mm grid
  (``qE``), every frame of a run moved again by a known head motion of up to 1.5 mm and 1.5 degrees
  (``motions``; the first two frames still), with noise (SD 1, against a head of 100-140) -- headers as dcm2niix writes them (qform = sform, both code 1).

The sizes keep mrAlign's coarse step working (it needs enough voxels left at 3 mm) and every step
fast. ``T`` and ``motions`` are the truth the tests compare the tutorials' results with.
"""

import os

import numpy as np

from mrpytools.align import numerics as nm
from mrpytools.io import nifti
from mrpytools.io.matfile import MatStruct

VOLUME_SHAPE, VOLUME_VOXEL = (96, 104, 88), 2.0
ANATOMY_SHAPE, ANATOMY_VOXEL = (72, 80, 56), 2.5
EPI_SHAPE, EPI_VOXEL = (44, 48, 38), 3.0
N_FRAMES = 16          # tutorial 1's script junks 8 of them
TR = 1.5


def _blur(v, n):
    k = np.array([1, 4, 6, 4, 1]) / 16.0
    for _ in range(n):
        v = nm.conv_xyz_sep(v, k, k, k, "repeat", "same")
    return v


def brain(shape, seed=0, noise=3.0, size=0.3):
    """Two tissue classes in a head-shaped region (``size``: its squared radius as a fraction of
    the volume), a dark background, noise everywhere."""
    rng = np.random.default_rng(seed)
    pattern = _blur(rng.random(shape), 3)
    X, Y, Z = np.meshgrid(*[np.linspace(-1, 1, n) for n in shape], indexing="ij")
    head = (X ** 2 + Y ** 2 / 1.1 + Z ** 2 / 0.9) < size
    v = np.where(head, np.where(pattern > np.median(pattern[head]), 140.0, 100.0), 15.0)
    return np.abs(_blur(v, 1) + noise * rng.normal(size=shape))


def rigid(angle_deg, trans, axis=2):
    """A rotation by ``angle_deg`` about ``axis`` followed by a translation (mm)."""
    th = np.deg2rad(angle_deg)
    M = np.eye(4)
    i, j = [a for a in range(3) if a != axis]
    M[i, i], M[i, j], M[j, i], M[j, j] = np.cos(th), -np.sin(th), np.sin(th), np.cos(th)
    Tr = np.eye(4)
    Tr[:3, 3] = trans
    return Tr @ M


def grid(voxel, shape):
    """A voxel (0-based) -> mm matrix with the grid centred on the origin."""
    q = np.diag([voxel] * 3 + [1.0])
    q[:3, 3] = -voxel * (np.array(shape) - 1) / 2
    return q


def write(path, data, q, tr=None):
    """A NIfTI file (or .hdr/.img pair, by the extension) with qform = sform = ``q``, codes 1."""
    pd = np.ones((8, 1))
    pd[1:4, 0] = np.sqrt((q[:3, :3] ** 2).sum(axis=0))
    if tr:
        pd[4, 0] = tr
    h = MatStruct(pixdim=pd, xyzt_units=10.0, qform44=q, qform_code=1.0, sform44=q.copy(),
                  sform_code=1.0)
    nifti.write_nifti(path, np.asarray(data, dtype=np.float32), h, "float32")


class Subject:
    """The truth and the images (see the module docstring)."""

    def __init__(self, seed=0):
        self.volume = brain(VOLUME_SHAPE, seed)
        self.qA = grid(VOLUME_VOXEL, VOLUME_SHAPE)
        self.T = rigid(5.0, (3.0, -2.0, 1.5)) @ rigid(3.0, (0.0, 0.0, 0.0), axis=0)
        self.qB_anat = grid(ANATOMY_VOXEL, ANATOMY_SHAPE)
        self.qE = grid(EPI_VOXEL, EPI_SHAPE)
        self.anatomy = self.sample(self.T @ self.qB_anat, ANATOMY_SHAPE)
        rng = np.random.default_rng(seed + 1)
        self.runs, self.motions = [], []
        for _ in range(4):
            frames, motions = [], []
            for f in range(N_FRAMES):
                M = np.eye(4) if f < 2 else rigid(rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5, 3))
                motions.append(M)
                frames.append(self.sample(self.T @ M @ self.qE, EPI_SHAPE)
                              + rng.normal(scale=1.0, size=EPI_SHAPE))
            self.runs.append(np.stack(frames, axis=3))
            self.motions.append(motions)

    def sample(self, vox2mm_A, shape):
        """The head on a grid whose voxels map to frame A mm by ``vox2mm_A``."""
        return nm.interp_volume(self.volume, np.linalg.solve(self.qA, vox2mm_A), shape,
                                badval=0.0)

    def write_scans(self, folder, run_names, anatomy_name):
        """The session's files as the converter wrote them: the runs and the session anatomy."""
        for name, run in zip(run_names, self.runs):
            write(os.path.join(folder, name), run, self.qE, tr=TR)
        write(os.path.join(folder, anatomy_name), self.anatomy, self.qB_anat)

    def write_volume(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        write(path, self.volume, self.qA)


def corner_error(X, Y, shape):
    """The largest coordinate difference between ``X`` and ``Y`` (4 x 4, voxel -> mm) over the
    corners of a grid of ``shape`` (0-based voxels)."""
    c = np.array([[i, j, k, 1.0] for i in (0, shape[0] - 1) for j in (0, shape[1] - 1)
                  for k in (0, shape[2] - 1)]).T
    return float(np.abs(((np.asarray(X, float) - np.asarray(Y, float)) @ c)[:3]).max())
