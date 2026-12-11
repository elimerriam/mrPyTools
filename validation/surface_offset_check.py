"""Where do FreeSurfer surfaces land in the anatomy after MATLAB's import? (2026-11-24)

MATLAB's chain -- mlrImportFreeSurfer (freeSurfer2off) then importSurfaceOFF -- maps a FreeSurfer
vertex at tkregister RAS v (mm) to the 1-based base-array coordinate

    a = (v - 1 + d*N/2 + 2) / d = v/d + 1/d + N/2

(freeSurfer2off subtracts 1 *mm*; importSurfaceOFF's array2world has origin -pixdim(6:8) - 1 with
pixdim(6:8) = 1 from mlrImageReadNiftiHeader, i.e. another 2 *mm*), whereas the voxel that really
holds the vertex is v/d + N/2 + 1. The difference is 1/d - 1 voxels along +x, +y and +z of the
RAS volume: nothing at 1 mm, 0.43 voxel (0.3 mm per axis, 0.52 mm in all) at 0.7 mm.

This script checks that against the image itself rather than the arithmetic: the white surface
sits on the white/grey boundary, where T1 intensity falls fastest along the surface normal. It
measures the mean -dI/dn along lh/rh.white for shifts of the vertex positions along (1,1,1) and
reports where the boundary is sharpest -- at FreeSurfer's own position (shift 0) or at MATLAB's.

Usage:  PYTHONPATH=src python3 validation/surface_offset_check.py <freesurfer subject dir>
The subject needs surf/{lh,rh}.white, mri/T1.mgz and surfRelax/<subject>_mprage_pp.nii (the
volume mlrImportFreeSurfer wrote). Result on the 7T subject (0.7 mm), 2026-11-24: sharpest at
shift 0 for both hemispheres; MATLAB's positions (+0.4286 voxel, measured through MATLAB's chain)
are 10-12% less sharp.
"""

import glob
import os
import sys

import numpy as np

from mrpytools.io import freesurfer as fs
from mrpytools.io import nifti
from mrpytools.io.mlrimage import read_nifti_header
from mrpytools.io.surface import world2array


def trilinear(vol, p):
    """Trilinear interpolation of ``vol`` at 0-based voxel coordinates ``p`` (n x 3)."""
    p0 = np.floor(p).astype(int)
    f = p - p0
    out = np.zeros(len(p))
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = ((f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1])
                     * (f[:, 2] if dz else 1 - f[:, 2]))
                out += w * vol[p0[:, 0] + dx, p0[:, 1] + dy, p0[:, 2] + dz]
    return out


def main(subject):
    vols = glob.glob(os.path.join(subject, "surfRelax", "*_mprage_pp.nii")) + \
        glob.glob(os.path.join(subject, "surfRelax", "*_mprage_pp.img"))
    if not vols:
        sys.exit("no surfRelax/*_mprage_pp volume in " + subject)
    hdr = read_nifti_header(vols[0])
    data = np.asarray(nifti.read_nifti(vols[0])[0], dtype=float)
    d = float(np.ravel(hdr.pixdim)[1])
    sform = np.asarray(hdr.sform44, dtype=float)
    c_ras = np.ravel(fs.load_mgh(os.path.join(subject, "mri", "T1.mgz"), header_only=True).Pxyz_c)
    print(f"{os.path.basename(vols[0])}: {data.shape}, {d:g} mm voxels; predicted offset "
          f"{1 / d - 1:.4f} voxel per axis")
    for name in ("lh.white", "rh.white"):
        path = os.path.join(subject, "surf", name)
        vt, faces = fs.freesurfer_read_surf(path)
        vt, faces = np.asarray(vt, float), np.asarray(faces, int) - 1
        tri = vt[faces]
        fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        vn = np.zeros_like(vt)
        for k in range(3):
            np.add.at(vn, faces[:, k], fn)
        vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12      # outward: white -> grey
        idx = np.arange(0, len(vt), 7)
        # where the vertex really is: tkregister RAS + c_ras = scanner RAS -> the volume's sform
        true_vox = np.linalg.solve(sform, np.c_[vt[idx] + c_ras, np.ones(len(idx))].T)[:3].T
        # where MATLAB's chain puts it: freeSurfer2off, then importSurfaceOFF's world2array
        off = fs.load_surf_freesurfer(path, volume_size=data.shape, pixel_size=[d, d, d])
        off_vt = np.asarray(off.vtcs if hasattr(off, "vtcs") else off[0], float)[idx]
        shown = (world2array(hdr) @ np.c_[off_vt, np.ones(len(idx))].T)[:3].T - 1
        offset = (shown - true_vox).mean(axis=0)
        nvox = np.linalg.solve(sform[:3, :3] / d, vn[idx].T).T           # normals, voxel axes

        def sharpness(p, h=0.5):
            return np.mean((trilinear(data, p - h * nvox) - trilinear(data, p + h * nvox))
                           / (2 * h * d))

        shifts = np.round(np.arange(-1.0, 1.01, 0.1), 2)
        s = np.array([sharpness(true_vox + t) for t in shifts])
        print(f"{name}: MATLAB's chain offset {np.round(offset, 4)} voxel; boundary sharpness "
              f"(mean -dI/dn per mm) peaks at shift {shifts[np.argmax(s)]:+.1f}; "
              f"{s[10]:.1f} at FreeSurfer's position, {sharpness(shown):.1f} at MATLAB's")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
