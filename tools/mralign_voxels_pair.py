#!/usr/bin/env python3
"""A synthetic pair for mrAlign whose source voxels are not cubes, with a known answer -- for
MATLAB's side of the check of Compute Alignment's rigid-body estimate (suite 'mralignvoxels',
tests/test_align_voxels_reference.py; docs/differences/mralign.md, "the rigid-body motion is
estimated in millimetres").

The destination: a head-like phantom of 96 x 110 x 90 voxels of 1.5 mm. The source: 96 x 96 x 20
voxels of 1.5 x 1.5 x 4.5 mm (a thick-slice inplane anatomy; 20 slices, so that computeAlignment
does not pad it: it replicates the end slices of fewer than 16) cut out of it where a rigid-body
motion of the head puts it -- 3, -2 and 2.5 degrees about x, y and z, then 3, -4 and 3.5 mm --,
with noise. The two NIfTI headers do not know the motion (the scanner's frames, as when a subject
moved between two scans): an alignment started from them is 14 mm off at the source's corners.
Everything is seeded: the same files on every computer.

MATLAB's mrAlign estimates a rigid-body motion in voxels (estMotion3 gets no voxel size); with
voxels that are not cubes that is no rigid-body motion in millimetres, and Compute Alignment ends
millimetres from the true alignment. mrPyTools estimates it in millimetres by default and keeps
MATLAB's estimate behind ``matlab=True`` (align/compute.py MATLAB_VOXEL_RIGID).

usage (in the venv, from the repository's folder; the folder must not exist):
    python tools/mralign_voxels_pair.py /tmp/mrpy_align_voxels

It writes destination.nii and source.nii there (32-bit floats, qform = sform, both codes 1) and
prints how far mrPyTools' Compute Coarse Alignment then Compute Alignment end from the true
alignment, by default and with matlab=True, then the MATLAB command that makes
validation/reference_mralignvoxels.mat with mrTools' own computeAlignment. When that file is
there, MATLAB's result is printed too. Without a folder: the numbers only, nothing written.
(A folder under /tmp: the reference's manifest, which is public, records the command's
arguments and accepts no other path.)
"""

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
try:
    import mrpytools                                         # noqa: F401
except ImportError:                                          # (run from a checkout)
    sys.path.insert(0, os.path.join(REPO, "src"))

from mrpytools.align import compute, external                # noqa: E402
from mrpytools.align import numerics as nm                   # noqa: E402
from mrpytools.align.state import new_state                  # noqa: E402
from mrpytools.io import nifti                               # noqa: E402
from mrpytools.io.matfile import MatStruct, loadmat          # noqa: E402

SEED = 1
DEST_SHAPE, DEST_VOXELS, DEST_CENTRE = (96, 110, 90), (1.5, 1.5, 1.5), (5.0, -8.0, 12.0)
SOURCE_SHAPE, SOURCE_VOXELS, SOURCE_CENTRE = (96, 96, 20), (1.5, 1.5, 4.5), (5.0, -8.0, 14.0)
#: the head's motion between the two scans: degrees about x, y, z, then mm along x, y, z
MOTION = (3.0, -2.0, 2.5, 3.0, -4.0, 3.5)
DESTINATION, SOURCE = "destination.nii", "source.nii"
REFERENCE = os.path.join(REPO, "validation", "reference_mralignvoxels.mat")


def _blur(v, n):
    k = np.array([1, 4, 6, 4, 1]) / 16.0
    for _ in range(n):
        v = nm.conv_xyz_sep(v, k, k, k, "repeat", "same")
    return v


def phantom(shape, seed):
    """A head-like volume: 'white' and 'gray' blobs inside an ellipsoid, a scalp, noise."""
    rng = np.random.default_rng(seed)
    coarse, fine = _blur(rng.random(shape), 6), _blur(rng.random(shape), 2)
    X, Y, Z = np.meshgrid(*[np.linspace(-1, 1, n) for n in shape], indexing="ij")
    r2 = X ** 2 / 0.75 + Y ** 2 / 0.9 + Z ** 2 / 0.8
    head, brain = r2 < 0.85, r2 < 0.62
    tissue = np.where((coarse - np.median(coarse[brain]))
                      + 0.6 * (fine - np.median(fine[brain])) > 0, 150.0, 95.0)
    v = np.where(brain, tissue, np.where(head, 40.0, 5.0))
    v = np.where(head & ~brain & (r2 > 0.78), 120.0, v)
    return np.abs(_blur(v, 1) + 2.0 * rng.normal(size=shape))


def _rotation(axis, degrees):
    t = np.deg2rad(degrees)
    c, s = np.cos(t), np.sin(t)
    R = np.eye(4)
    i, j = [(1, 2), (0, 2), (0, 1)][axis]
    R[i, i], R[j, j], R[i, j], R[j, i] = c, c, -s, s
    return R


def rigid(rx, ry, rz, tx, ty, tz, centre):
    """A rotation about ``centre`` (degrees about x, y, z), then a translation (mm)."""
    to, back, shift = np.eye(4), np.eye(4), np.eye(4)
    to[:3, 3] = -np.asarray(centre, float)
    back[:3, 3] = centre
    shift[:3, 3] = [tx, ty, tz]
    return shift @ back @ _rotation(0, rx) @ _rotation(1, ry) @ _rotation(2, rz) @ to


def frame(voxels, shape, centre):
    """A NIfTI frame along the scanner's axes: the voxel sizes, the centre voxel ``(n - 1) / 2``
    at ``centre`` (mm). (These frames are exact in a header's single precision.)"""
    M = np.diag([*np.asarray(voxels, float), 1.0])
    M[:3, 3] = np.asarray(centre, float) - M[:3, :3] @ ((np.asarray(shape, float) - 1) / 2)
    return M


def _single(a):
    """Rounded to single precision, as a NIfTI file of 32-bit floats holds it."""
    return np.asarray(a, dtype=np.float32).astype(float)


def make_pair():
    """The pair as the files hold it: ``volume`` and ``source`` (rounded to single precision),
    their frames ``G_d`` and ``H_s`` (0-based voxels -> mm), the alignment of the two headers
    ``start`` (source voxels -> destination voxels) and the ``true`` one."""
    volume = phantom(DEST_SHAPE, SEED)
    G_d = frame(DEST_VOXELS, DEST_SHAPE, DEST_CENTRE)
    H_s = frame(SOURCE_VOXELS, SOURCE_SHAPE, SOURCE_CENTRE)
    true = np.linalg.solve(G_d, np.linalg.inv(rigid(*MOTION, centre=DEST_CENTRE)) @ H_s)
    source = nm.interp_volume(volume, true, SOURCE_SHAPE)
    source[np.isnan(source)] = 0
    source = source + 2.0 * np.random.default_rng(SEED + 10).normal(size=source.shape)
    return dict(volume=_single(volume), source=_single(source), G_d=G_d, H_s=H_s,
                start=np.linalg.solve(G_d, H_s), true=true)


def _write(path, data, M):
    hdr = MatStruct()
    hdr.qform44 = np.array(M, dtype=float)
    hdr.sform44 = np.array(M, dtype=float)
    hdr.qform_code = 1.0
    hdr.sform_code = 1.0
    nifti.write_nifti(path, np.asarray(data, dtype=np.float32), hdr, "float32")


def write_pair(folder, pair=None):
    """Write destination.nii and source.nii into ``folder`` (made here: it must not exist) and
    return the pair (:func:`make_pair`)."""
    pair = make_pair() if pair is None else pair
    os.makedirs(folder)                                    # (never into an existing folder)
    _write(os.path.join(folder, DESTINATION), pair["volume"], pair["G_d"])
    _write(os.path.join(folder, SOURCE), pair["source"], pair["H_s"])
    return pair


def load_state(folder):
    """The two files as mrAlign holds them once loaded (Load Destination, Load Source) and
    initialised from the headers (Initialize Alignment from Header (qform)); nothing is
    written."""
    st = new_state(read_only=True)
    v, hv = nifti.read_nifti(os.path.join(folder, DESTINATION))
    i, hi = nifti.read_nifti(os.path.join(folder, SOURCE))
    st.volume, st.volume_hdr = np.asarray(v, dtype=float), hv
    st.inplanes, st.inplane_hdr = np.asarray(i, dtype=float), hi
    st.vol_size, st.inplane_size = st.volume.shape, st.inplanes.shape
    st.volume_voxel_size = np.ravel(hv.pixdim)[1:4].astype(float)
    st.inplane_voxel_size = np.ravel(hi.pixdim)[1:4].astype(float)
    st.xform = np.linalg.solve(np.asarray(hv.qform44, float), np.asarray(hi.qform44, float))
    st.display_alignment_steps = False
    return st


def state_of(pair):
    """The same state from the pair in memory (the frames are exact in a header)."""
    st = new_state(read_only=True)
    st.volume, st.inplanes = pair["volume"], pair["source"]
    st.vol_size, st.inplane_size = st.volume.shape, st.inplanes.shape
    st.volume_voxel_size = np.array(DEST_VOXELS, dtype=float)
    st.inplane_voxel_size = np.array(SOURCE_VOXELS, dtype=float)
    pd_d, pd_s = np.ones((8, 1)), np.ones((8, 1))
    pd_d[1:4, 0], pd_s[1:4, 0] = DEST_VOXELS, SOURCE_VOXELS
    st.volume_hdr = MatStruct(qform44=pair["G_d"].copy(), sform44=pair["G_d"].copy(),
                              qform_code=1.0, sform_code=1.0, pixdim=pd_d)
    st.inplane_hdr = MatStruct(qform44=pair["H_s"].copy(), sform44=pair["H_s"].copy(),
                               qform_code=1.0, sform_code=1.0, pixdim=pd_s)
    st.xform = pair["start"].copy()
    st.display_alignment_steps = False
    return st


def distances(st, xform, pair):
    """``(mm from the true alignment, mm off a rigid body)`` of the alignment ``xform``, both
    the largest over the source's 8 corners: where the two alignments put them in the
    destination's mm, and how far the nearest rigid-body transformation is
    (align/external.py ``alignment_frames``)."""
    n = np.asarray(SOURCE_SHAPE, float) - 1
    c = np.array([[i, j, k, 1.0] for i in (0, n[0]) for j in (0, n[1]) for k in (0, n[2])]).T
    d = (pair["G_d"] @ np.asarray(xform, float) @ c - pair["G_d"] @ pair["true"] @ c)[:3]
    kept = st.xform, st.gui_xform
    st.xform, st.gui_xform = np.asarray(xform, float), np.eye(4)
    try:
        misfit = external.alignment_frames(st).misfit
    finally:
        st.xform, st.gui_xform = kept
    return float(np.sqrt((d ** 2).sum(0)).max()), float(misfit)


def align(st, matlab=False):
    """Compute Coarse Alignment, then Compute Alignment, every question answered with its
    default; returns the alignment after each."""
    out = []
    for resolution in ("coarse", "fine"):
        compute.compute_alignment(st, resolution, ask=lambda key, text, choices, default: default,
                                  on_message=lambda kind, text: None, matlab=matlab)
        out.append(np.array(st.xform, dtype=float))
    return out


def matlab_result(path=REFERENCE):
    """MATLAB's alignment after its coarse and its fine run (mralign_check's part B in
    validation/reference_mralignvoxels.mat), or None when the file is not there, cannot be read
    or its part B did not run."""
    if not os.path.isfile(path):
        return None
    try:
        b = loadmat(path)["ref"].get("b")
        return [np.asarray(b.coarse.xform, float).reshape(4, 4),
                np.asarray(b.fine.xform, float).reshape(4, 4)]
    except Exception:                                      # noqa: BLE001  (a part that failed)
        return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("folder", nargs="?", help="a NEW folder for destination.nii and "
                                                  "source.nii (default: write nothing)")
    args = parser.parse_args(argv)
    folder = os.path.abspath(args.folder) if args.folder else None      # (not realpath: /tmp)
    if folder and os.path.exists(folder):
        parser.error(f"{folder} exists: give a new folder (nothing was written)")
    pair = make_pair()
    if folder:
        write_pair(folder, pair)
        st = load_state(folder)
        print("wrote " + os.path.join(folder, DESTINATION)
              + " (%d x %d x %d voxels of 1.5 mm) and " % DEST_SHAPE
              + os.path.join(folder, SOURCE)
              + " (%d x %d x %d voxels of 1.5 x 1.5 x 4.5 mm)" % SOURCE_SHAPE)
    else:
        st = state_of(pair)
    print("from the headers: %.2f mm from the true alignment at the source's corners"
          % distances(st, st.xform, pair)[0])
    start = np.array(st.xform, dtype=float)
    print("mrPyTools, Compute Coarse Alignment then Compute Alignment (mm from the true "
          "alignment, mm off a rigid body):")
    for label, matlab in (("default (the rigid-body motion estimated in millimetres)", False),
                          ("matlab=True (in voxels, as MATLAB's mrAlign)", True)):
        st.xform, st.gui_xform = start.copy(), np.eye(4)
        coarse, fine = align(st, matlab)
        print("  %s: %.2f, %.2f" % ((label,) + distances(st, fine, pair)))
    found = matlab_result()
    if found is not None:
        print("MATLAB's computeAlignment (validation/reference_mralignvoxels.mat): %.2f, %.2f"
              % distances(st, found[1], pair))
    if not folder:
        print("\n(nothing written: give a new folder, python tools/mralign_voxels_pair.py "
              "/tmp/mrpy_align_voxels, for the two files and MATLAB's command)")
        return 0
    print("\nMATLAB's side (mrLoadRet and mrAlign not running), after\n"
          "  addpath(genpath('~/proj/mrTools')); addpath ~/proj/mrPyTools/validation\n"
          f"  mralign_check('{os.path.join(folder, DESTINATION)}', "
          f"'{os.path.join(folder, SOURCE)}', 200, 'reference_mralignvoxels.mat')\n"
          "then  python tools/reference_manifest.py --update mralignvoxels\n"
          "and   python -m pytest tests/test_align_voxels_reference.py --require-reference -rs")
    if not folder.startswith("/tmp/"):
        print("(This folder is not under /tmp: validation/reference_manifest.json, which is "
              "public, records the command's arguments and refuses such a path -- make the "
              "pair again in /tmp/mrpy_align_voxels before the manifest is updated.)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
