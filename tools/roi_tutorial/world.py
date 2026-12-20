"""The tutorial's synthetic world: the schematic head of phantom.py as an mrTools session whose
images are aligned to the subject's canonical volume (the alignment of tutorial 3, here known:
tests/_tutorial_data.py's session position) -- three volume bases of different voxel sizes and
orientations, a flat map and a surface of the "visual cortex" patch, one scan, and a made-up
retinotopic map as its overlay -- so that the real display and ROI code runs on it. Nothing
here is a real subject's."""
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# the preferences: a file of this tool's own (never the user's ~/.mrDefaults.mat)
os.environ.setdefault("MRPY_MRDEFAULTS", os.path.join(os.environ.get("TMPDIR", "/tmp"), "roi_tutorial_mrDefaults.mat"))
for _p in (os.path.join(REPO, "src"), os.path.join(REPO, "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _tutorial_data as TD  # noqa: E402
import phantom as P  # noqa: E402
from mrpytools.core.mlr import mlr, open_session  # noqa: E402
from mrpytools.core.mrinit import mr_init  # noqa: E402
from mrpytools.core.validate import isanalysis, isbase, isoverlay  # noqa: E402
from mrpytools.core.view import new_view, view_get, view_set  # noqa: E402
from mrpytools.io import nifti  # noqa: E402
from mrpytools.io.anat import load_anat  # noqa: E402
from mrpytools.io.matfile import MatStruct, MatStructArray  # noqa: E402

#: the canonical volume: 1 mm voxels, as such anatomies are (the session's own images, coarser,
#: are tests/_tutorial_data.py's: the 2.5 mm anatomy and the 3 mm scan)
VOLUME_SHAPE, VOLUME_VOXEL = (192, 208, 176), 1.0
FLAT_SHAPE = (184, 216)               # the flat map: rows (top: up), columns (left: the occipital pole)
MESH_STEP = 2                         # the surface: a vertex every MESH_STEP flat pixels
N_FRAMES = 4


def _cell(*items):
    c = np.empty((1, len(items)), dtype=object)
    for i, x in enumerate(items):
        c[0, i] = x
    return c


def write_image(path, data, qform, sform, tr=None):
    """A NIfTI file whose qform is the scanner's and whose sform is the alignment's (code 1)."""
    pd = np.ones((8, 1))
    pd[1:4, 0] = np.sqrt((np.asarray(qform)[:3, :3] ** 2).sum(axis=0))
    if tr:
        pd[4, 0] = tr
    h = MatStruct(pixdim=pd, xyzt_units=10.0, qform44=np.asarray(qform, float), qform_code=1.0,
                  sform44=np.asarray(sform, float), sform_code=1.0)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    nifti.write_nifti(path, np.asarray(data, dtype=np.float32), h, "float32")


def slab_centres(shape, vox2mm, k, sub=1):
    """The points (mm, frame A) of slab ``k`` (third index) of a grid of ``shape`` whose 0-based
    voxels map to mm by ``vox2mm``: (shape[0], shape[1], sub**3, 3) -- ``sub`` points a side
    inside each voxel."""
    i, j = np.meshgrid(np.arange(shape[0], dtype=float), np.arange(shape[1], dtype=float), indexing="ij")
    idx = np.stack([i, j, np.full(i.shape, float(k))], axis=-1)
    off = (np.arange(sub) + 0.5) / sub - 0.5
    offs = np.stack(np.meshgrid(off, off, off, indexing="ij"), axis=-1).reshape(-1, 3)
    pts = idx[..., None, :] + offs
    return pts @ np.asarray(vox2mm)[:3, :3].T + np.asarray(vox2mm)[:3, 3]


def sample(shape, vox2mm, contrast, sub=2, noise=2.5, seed=0):
    """The head on a grid: each voxel the mean brightness of ``sub``**3 points in it, plus noise."""
    out = np.empty(shape, dtype=np.float32)
    for k in range(shape[2]):                          # (a slab at a time: memory)
        out[:, :, k] = P.image(slab_centres(shape, vox2mm, k, sub), contrast).mean(axis=-1)
    return np.abs(out + np.random.default_rng(seed).normal(scale=noise, size=shape).astype(np.float32))


def retinotopy(shape, vox2mm, sub=3):
    """The made-up map on a grid: (polar angle, eccentricity) of the voxels of which at least a
    third lies in the patch's ribbon -- the mean over that part --, NaN elsewhere."""
    angle = np.full(shape, np.nan)
    ecc = np.full(shape, np.nan)
    for k in range(shape[2]):
        pts = slab_centres(shape, vox2mm, k, sub)
        rho, theta, phi = P.ellipsoidal(pts)
        u, s = P.patch_fraction(theta, phi)
        n = P.direction(theta, phi)
        outer = P._pial(n)
        m = P.warp(u, s)                                  # the map's own height: its areas fan out
        blob = ((u - 0.47) / 0.47) ** 2 + ((s - 0.5) / 0.53) ** 2 + 0.11 * np.sin(9.0 * u + 2.0) * np.cos(7.0 * s) < 1.0
        inside = ((rho < outer) & (rho >= outer - P._ribbon(n)) & (u >= 0) & (u <= 1) & (s >= 0) & (s <= 1)
                  & (m >= -0.02) & (m <= 1.02) & blob)
        frac = inside.mean(axis=-1)
        ok = frac >= 1.0 / 3.0
        with np.errstate(invalid="ignore", divide="ignore"):
            a = np.where(inside, P.polar_angle(m), 0.0).sum(-1) / inside.sum(-1)
            e = np.where(inside, P.eccentricity(u), 0.0).sum(-1) / inside.sum(-1)
        angle[:, :, k][ok] = a[ok]
        ecc[:, :, k][ok] = e[ok]
    return angle, ecc


def hsv_map(n=256, lo=0.0, hi=0.78):
    """A colormap around the colour circle from red (``lo``) to violet (``hi``): n x 3."""
    import colorsys
    return np.array([colorsys.hsv_to_rgb(lo + (hi - lo) * k / (n - 1), 0.95, 1.0) for k in range(n)])


class World:
    """The session folder ``root``: one scan (group Raw), three anatomy files; :meth:`open`
    gives the view with the bases 'volume' (1 mm), 'anatomy' (2.5 mm), 'epi' (3 mm), 'flat' and
    'surface', and the analysis 'retinotopy' (overlays polarAngle, eccentricity)."""

    def __init__(self, root, seed=0, cache=None):
        """``cache``: a folder that keeps the sampled images between runs (some 20 s of work)."""
        self.root = root
        s = TD.Subject.__new__(TD.Subject)
        s.qA = TD.grid(VOLUME_VOXEL, VOLUME_SHAPE)
        s.T = TD.rigid(5.0, (3.0, -2.0, 1.5)) @ TD.rigid(3.0, (0.0, 0.0, 0.0), axis=0)
        s.qB_anat = TD.grid(TD.ANATOMY_VOXEL, TD.ANATOMY_SHAPE)
        s.qE = TD.grid(TD.EPI_VOXEL, TD.EPI_SHAPE)
        self.subject = s
        self.sform = {"volume": s.qA, "anatomy": s.T @ s.qB_anat, "epi": s.T @ s.qE}
        self.shape = {"volume": VOLUME_SHAPE, "anatomy": TD.ANATOMY_SHAPE, "epi": TD.EPI_SHAPE}
        self.qform = {"volume": s.qA, "anatomy": s.qB_anat, "epi": s.qE}
        self.anat_dir = os.path.join(root, "Anatomy")
        def cached(name, make):
            path = None if cache is None else os.path.join(cache, f"{name}_{seed}.npy")
            if path and os.path.exists(path):
                return np.load(path)
            data = make()
            if path:
                os.makedirs(cache, exist_ok=True)
                np.save(path, data)
            return data
        epi = None
        for name in ("volume", "anatomy", "epi"):
            data = cached(name, lambda: sample(self.shape[name], self.sform[name], P.EPI if name == "epi" else P.T1,
                                               noise=2.5 if name != "epi" else 3.0, seed=seed + len(name)))
            write_image(os.path.join(self.anat_dir, name + ".nii"), data, self.qform[name], self.sform[name])
            epi = data
        rng = np.random.default_rng(seed + 11)
        run = np.stack([epi + rng.normal(scale=1.5, size=epi.shape) for _ in range(N_FRAMES)], axis=3)
        write_image(os.path.join(root, "Raw", "TSeries", "run01.nii"), run, s.qE, self.sform["epi"], tr=TD.TR)
        both = cached("retinotopy", lambda: np.stack(retinotopy(TD.EPI_SHAPE, self.sform["epi"])))
        self.angle, self.ecc = both[0], both[1]

    # -- the patch as a flat map and a surface ------------------------------------------------------
    def _to_voxels(self, mm):
        """Frame A mm -> the canonical volume's 1-based voxel coordinates."""
        q = np.linalg.inv(self.sform["volume"])
        return mm @ q[:3, :3].T + q[:3, 3] + 1.0

    def patch_grid(self, rows, cols):
        """(theta, phi) (radians) of the centres of a rows x cols grid over the patch: row 0 the
        top (the highest elevation), column 0 the occipital pole's side."""
        theta = np.radians(P.THETA[0] + (np.arange(cols) + 0.5) / cols * (P.THETA[1] - P.THETA[0]))
        phi = np.radians(P.PHI[1] - (np.arange(rows) + 0.5) / rows * (P.PHI[1] - P.PHI[0]))
        return np.meshgrid(theta, phi)

    @staticmethod
    def border(x, m):
        """The flat map's row (image y; pixel centres at whole numbers) where the made-up map's
        height is ``m`` at column ``x``: m = 0.35 and 0.65 are V1's borders (phantom.AREAS)."""
        rows, cols = FLAT_SHAPE
        u = (np.asarray(x, float) - 0.5) / cols
        return (1.0 - P.unwarp(u, m)) * rows + 0.5

    def flat_base(self, hdr):
        rows, cols = FLAT_SHAPE
        theta, phi = self.patch_grid(rows, cols)
        inner = self._to_voxels(P.sheet(theta, phi, 0.0)).reshape(rows, cols, 1, 3)
        outer = self._to_voxels(P.sheet(theta, phi, 1.0)).reshape(rows, cols, 1, 3)
        data = 0.74 - 0.36 * P.sulcal(theta, phi)              # the curvature picture: sulci dark
        data = data + np.random.default_rng(5).normal(scale=0.012, size=data.shape)
        cm = MatStruct(path="", flatFileName="patch.off", innerCoordsFileName="inner.off",
                       outerCoordsFileName="outer.off", curvFileName="curv.vff", anatFileName="volume.nii",
                       innerCoords=inner, outerCoords=outer, coords=inner.copy(),
                       dims=np.array([[float(d) for d in VOLUME_SHAPE]]))
        b = MatStruct(data=data, hdr=hdr, name="flat", permutationMatrix=np.eye(3), coordMap=cm, type=1.0,
                      rotate=0.0, curCorticalDepth=np.array([[0.5, 0.5]]), range=np.array([[0.0, 1.0]]),
                      clip=np.array([[0.0, 1.0]]))
        return isbase(b)[1]

    def surface_base(self, hdr):
        rows, cols = FLAT_SHAPE[0] // MESH_STEP, FLAT_SHAPE[1] // MESH_STEP
        theta, phi = self.patch_grid(rows, cols)
        inner = self._to_voxels(P.sheet(theta, phi, 0.0)).reshape(-1, 3)
        outer = self._to_voxels(P.sheet(theta, phi, 1.0)).reshape(-1, 3)
        k = (np.arange(rows - 1)[:, None] * cols + np.arange(cols - 1)[None, :]).ravel()
        tris = np.vstack([np.column_stack([k, k + 1, k + cols + 1]), np.column_stack([k, k + cols + 1, k + cols])])
        n = len(inner)
        cm = MatStruct(path="", innerSurfaceFileName="inner.off", innerCoordsFileName="inner.off",
                       outerSurfaceFileName="outer.off", outerCoordsFileName="outer.off",
                       curvFileName="curv.vff", anatFileName="volume.nii",
                       innerCoords=inner.reshape(1, n, 1, 3), outerCoords=outer.reshape(1, n, 1, 3),
                       innerVtcs=inner[:, [1, 0, 2]].copy(), outerVtcs=outer[:, [1, 0, 2]].copy(),
                       tris=(tris + 1).astype(float), coords=inner.reshape(1, n, 1, 3).copy(),
                       dims=np.array([[float(d) for d in VOLUME_SHAPE]]))
        data = (0.74 - 0.36 * P.sulcal(theta, phi)).reshape(1, n)
        b = MatStruct(data=data, hdr=hdr, name="surface", permutationMatrix=np.eye(3), coordMap=cm, type=2.0,
                      curCorticalDepth=np.array([[0.5, 0.5]]), range=np.array([[0.0, 1.0]]),
                      clip=np.array([[0.0, 1.0]]))
        self.mesh_shape = (rows, cols)
        return isbase(b)[1]

    # -- the session ----------------------------------------------------------------------------------
    def open(self):
        """The session opened in a new view: the five bases (the current one: the flat map) and
        the retinotopy analysis."""
        mlr.warn = lambda m: None
        mlr.disp = lambda *a, **k: None
        sp, gp = mr_init(home_dir=self.root, just_get_params=True, default_params=True)
        gp.update(description=["rings and wedges"], junkFrames=[0], nFrames=[N_FRAMES])
        mr_init(sp, gp, home_dir=self.root)
        open_session(self.root)
        v = new_view()
        for name in ("volume.nii", "anatomy.nii", "epi.nii"):
            load_anat(v, name, self.anat_dir)
        hdr = view_get(v, "base", 1).hdr
        for base in (self.flat_base(hdr.copy()), self.surface_base(hdr.copy())):
            view_set(v, "newBase", base)
        overlays = []
        for name, data, rng in (("polarAngle", self.angle, (90.0, 270.0)), ("eccentricity", self.ecc, (0.0, 12.0))):
            overlays.append(isoverlay(MatStruct(groupName="Raw", name=name, params=MatStruct(), function="tutorial",
                                                range=np.array([rng]), clip=np.array([rng]), data=_cell(data),
                                                colormap=hsv_map(), alpha=0.72, alphaOverlay=None))[1])
        an = isanalysis(MatStruct(name="retinotopy", groupName="Raw", type="retinotopy", function="tutorial",
                                  overlays=MatStructArray(overlays), curOverlay=1.0,
                                  params=MatStruct(scanParams=_cell(MatStruct()))))[1]
        view_set(v, "newAnalysis", an)
        view_set(v, "curBase", view_get(v, "baseNum", "flat"))
        view_set(v, "showROIs", "all perimeter")       # ROI > Show > All Perimeter
        from mrpytools.core import prefs
        prefs.set_pref("roiContourWidth", 2.0)         # Edit > Preferences: the ROIs' lines two pixels wide
        prefs.set_pref("roiPolygonMethod", "getpts")
        return v


if __name__ == "__main__":
    import tempfile
    import time
    from PIL import Image
    from mrpytools.render.display import refresh_display
    t0 = time.time()
    root = tempfile.mkdtemp(prefix="roitut")
    w = World(root)
    print("world written in %.1f s; overlay voxels: %d" % (time.time() - t0, int(np.isfinite(w.angle).sum())))
    v = w.open()
    out_dir = sys.argv[1]
    names = [view_get(v, "baseName", b) for b in range(1, int(view_get(v, "numBase")) + 1)]
    print("bases:", names, "| analysis:", view_get(v, "analysisName"), "overlay:", view_get(v, "overlayName"))
    for b, name in enumerate(names, start=1):
        if name == "surface":
            continue
        view_set(v, "curBase", b)
        t0 = time.time()
        out = refresh_display(v)
        img = np.clip(np.asarray(out.img), 0, 1)
        print(name, "image", img.shape, "sliceIndex", out.sliceIndex, "curSlice", view_get(v, "curSlice"),
              "rotate", view_get(v, "rotate"), "%.2f s" % (time.time() - t0))
        z = max(1, 720 // img.shape[0])
        Image.fromarray((img * 255).astype(np.uint8)).resize((img.shape[1] * z, img.shape[0] * z), Image.NEAREST).save(
            os.path.join(out_dir, f"world_{name}.png"))
