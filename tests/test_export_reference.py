"""File > Import / Export against MATLAB, using validation/reference_export.mat.

Run ``export_check`` in MATLAB first (validation/export_check.m); every test here skips while the
reference file is absent (suite 'export' of tests/_reference.py), and a test whose part failed in
MATLAB skips with MATLAB's error message. The reference holds what mrTools' own imwrite,
mrExport2SR, mlrExportROI, mrSliceExport, mlrExportForAnalysis and importOverlay wrote or
installed on the example session (read only: the files went to a temporary folder).
mrSliceExport ran in a mrLoadRet window of its own (its images come from refreshMLRDisplay,
which needs one), importOverlay with refreshMLRDisplay replaced by a stand-in that draws
nothing; a reference_export.mat made before those changes recorded both parts as failed (their
tests skip with the error): run export_check again.
"""

import os

import numpy as np
import pytest

import _example_data       # (where the real example data are: tests/_example_data.py)
from _reference import reference
from mrpytools.core import prefs
from mrpytools.core.mlr import close_session, open_session
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.edit import exports as E
from mrpytools.edit import imports as I
from mrpytools.io import matfile, nifti
from mrpytools.io import tiff as T
from mrpytools.io.anat import load_anat
from mrpytools.io.matfile import MatStruct, as_list, is_empty

pytestmark = pytest.mark.matlab_reference("export")

#: the example session's left Rad45 flat base, found in its Anatomy folder by this pattern
FLAT_PATTERN = "*_left_WM_Flat_77_44_114_Rad45.hdr"
ANAT = "anat01_mr_0050.nii"


@pytest.fixture(scope="module")
def ref():
    return reference("export")


def _part(ref, *path):
    """A part of the reference; skip if MATLAB recorded an error for it."""
    x = ref
    for p in path:
        x = x[p]
    err = x.get("error") if isinstance(x, MatStruct) else None
    if not is_empty(err):
        pytest.skip(f"export_check's {'.'.join(path)} failed in MATLAB: {err}")
    return x


def _u8(x):
    return np.asarray(x, dtype=np.uint8)


def _bytes(x):
    return bytes(np.asarray(x, dtype=np.uint8).ravel(order="F"))


# ==============================================================================================
# imwrite (io/tiff.py)
# ==============================================================================================
def test_tiff_tags_match_imwrite(ref, tmp_path):
    """The tags MATLAB's imwrite writes for an RGB uint8 image, with their values (the strip
    offsets and byte counts aside), and the pixels of both of its files (uncompressed and its
    default, PackBits) as io/tiff.py reads them."""
    t = _part(ref, "tiff")
    img = _u8(t.img)
    ours = open(T.write_tiff(str(tmp_path / "ours.tif"), img), "rb").read()
    theirs = _bytes(t.noneBytes)
    _, mt = T.tiff_tags(theirs)
    _, ot = T.tiff_tags(ours)
    names = lambda tags: sorted(T.TAG_NAMES.get(k, k) for k in tags)   # noqa: E731
    assert sorted(ot) == sorted(mt), f"MATLAB writes {names(mt)}, io/tiff.py {names(ot)}"
    for tag in mt:
        if tag not in (273, 279):
            assert ot[tag] == mt[tag], f"{T.TAG_NAMES.get(tag, tag)}: {ot[tag]} vs {mt[tag]}"
    for name, data in (("none", theirs), ("default", _bytes(t.defaultBytes))):
        p = tmp_path / f"{name}.tif"
        p.write_bytes(data)
        back, _ = T.read_tiff(str(p))
        assert np.array_equal(back, img), name


def test_uncompressed_tiff_is_byte_identical_to_imwrites(ref, tmp_path):
    t = _part(ref, "tiff")
    ours = open(T.write_tiff(str(tmp_path / "ours.tif"), _u8(t.img)), "rb").read()
    theirs = _bytes(t.noneBytes)
    if ours != theirs:
        n = min(len(ours), len(theirs))
        first = next((i for i in range(n) if ours[i] != theirs[i]), n)
        pytest.fail(f"io/tiff.py's file differs from imwrite's from byte {first} on (sizes "
                    f"{len(ours)} and {len(theirs)}): the layout, not the pixels (see the "
                    "previous test)")


def test_im2uint8_matches_imwrite(ref):
    t = _part(ref, "tiff")
    assert np.array_equal(T.im2uint8(np.asarray(t.doubleIn, float)), _u8(t.doubleOut))


# ==============================================================================================
# the example session's view, as export_check sets it up
# ==============================================================================================
@pytest.fixture
def mview(ref, session_dir, monkeypatch):
    from mrpytools.io.session import load_analysis_file
    for name, value in ref.prefs.items():
        if not is_empty(value):
            prefs.set_pref(name, value)
    path = os.path.join(session_dir, "Averages", "corAnal", "corAnal.mat")
    if os.path.getsize(path) != int(ref.corAnalFile.bytes):
        pytest.skip("Averages/corAnal/corAnal.mat is not the file export_check read (its size "
                    "changed): run export_check again")
    anat = os.path.join(session_dir, "Anatomy")
    flat_file = _example_data.find_name(anat, FLAT_PATTERN)
    open_session(session_dir)
    monkeypatch.chdir(session_dir)
    v = new_view()
    view_set(v, "curGroup", "Averages")
    view_set(v, "curScan", 1)
    view_set(v, "newAnalysis", load_analysis_file(path))
    view_set(v, "curOverlay", 1)
    lv = matfile.loadmat(os.path.join(session_dir, "mrLastView.mat"), variable_names=["view"])
    view_set(v, "newROI", as_list(lv["view"].ROIs)[0])
    view_set(v, "currentROI", 1)
    load_anat(v, ANAT, anat)
    vol = int(view_get(v, "currentBase"))
    load_anat(v, flat_file, anat)
    flat = int(view_get(v, "currentBase"))
    assert view_get(v, "overlayName") == ref.view.overlayName
    yield v, vol, flat
    close_session()


def _same_header(ours, theirs_bytes, what):
    """The NIfTI header our file has against the 348 bytes MATLAB's has: field by field (the
    file names aside), then the bytes."""
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "m.hdr")
        open(p, "wb").write(theirs_bytes)
        open(os.path.join(d, "m.img"), "wb").write(b"")
        m = nifti.read_header(p)
    o = nifti.read_header(ours)
    bad = []
    for f in m.fieldnames:
        if f in ("hdr_name", "img_name", "single_file", "magic", "vox_offset"):
            continue
        a, b = o.get(f), m.get(f)
        if isinstance(b, np.ndarray) or isinstance(a, np.ndarray):
            if not np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=1e-6,
                               atol=1e-6, equal_nan=True):
                bad.append(f"{f}: {np.ravel(a)} vs {np.ravel(b)}")
        elif a != b:
            bad.append(f"{f}: {a!r} vs {b!r}")
    assert not bad, f"{what} header differs from MATLAB's: " + "; ".join(bad)


def _compare_volume(ours, theirs, what, frac_ok=1e-3):
    """Equal values (NaN where MATLAB has NaN), allowing a small fraction of voxels to differ
    (a nearest-neighbour sample exactly between two voxels after MATLAB's and numpy's last-bit
    differences in the transform)."""
    a = np.asarray(ours, dtype=float)
    b = np.asarray(theirs, dtype=float)
    assert a.shape == b.shape, f"{what}: shape {a.shape} vs MATLAB's {b.shape}"
    nan_bad = int(np.sum(np.isnan(a) != np.isnan(b)))
    both = ~np.isnan(a) & ~np.isnan(b)
    bad = int(np.sum(a[both] != b[both])) + nan_bad
    print(f"{what}: {bad}/{a.size} voxels differ ({nan_bad} in NaN)")
    assert bad <= frac_ok * a.size, f"{what}: {bad} of {a.size} voxels differ from MATLAB's"


# ==============================================================================================
# mrExport2SR
# ==============================================================================================
@pytest.mark.session
@pytest.mark.parametrize("which", ["vol", "flat"])
def test_export_overlay_matches_mrexport2sr(ref, mview, tmp_path, which):
    v, vol, flat = mview
    m = _part(ref, "export", which)
    view_set(v, "curBase", vol if which == "vol" else flat)
    out = E.mr_export_2sr(v, str(tmp_path / f"overlay_{which}.img"))
    assert os.path.splitext(out)[1] == os.path.splitext(str(m.file))[1]
    data, h = nifti.read_nifti(out, prec="single")
    hdr_file = os.path.splitext(out)[0] + (".hdr" if out.endswith(".img") else ".nii")
    _same_header(hdr_file, _bytes(m.headerBytes), f"mrExport2SR ({which})")
    assert list(data.shape) == [int(x) for x in np.ravel(m.dims)]
    slices = [int(s) - 1 for s in np.ravel(m.slices)] if not is_empty(m.slices) else None
    mine = data if slices is None else data[:, :, slices]
    _compare_volume(mine, m.data, f"mrExport2SR {which}")
    assert int(np.sum(np.isnan(data))) == pytest.approx(int(m.nnan), rel=1e-3, abs=10)
    assert float(np.nansum(data.astype(float))) == pytest.approx(float(m.nansum), rel=1e-4)


# ==============================================================================================
# mlrExportROI
# ==============================================================================================
@pytest.mark.session
def test_export_roi_volume_matches_mlrexportroi(ref, mview, tmp_path):
    v, vol, flat = mview
    m = _part(ref, "export", "roiVol")
    view_set(v, "curBase", vol)
    out = E.mlr_export_roi(v, [str(tmp_path / "roi_vol.nii")])
    data, h = nifti.read_nifti(out[0])
    _same_header(out[0], _bytes(m.headerBytes), "mlrExportROI (volume)")
    assert list(data.shape) == [int(x) for x in np.ravel(m.dims)]
    mine = np.flatnonzero(data.ravel(order="F") > 0.5) + 1
    theirs = np.asarray(m.set, dtype=np.int64).ravel()
    assert np.array_equal(mine, theirs), (f"{len(mine)} voxels set here, {len(theirs)} by "
                                          f"MATLAB, {len(np.intersect1d(mine, theirs))} in both")
    raw, _ = nifti.read_nifti(out[0], prec="native")
    assert sorted(np.unique(raw).tolist()) == sorted(np.ravel(m.raw).tolist())


@pytest.mark.session
def test_export_roi_flat_matches_mlrexportroi_with_fix_flat_off(ref, mview, tmp_path):
    """MATLAB's flat-map export (fix_flat=False reproduces it); the fixed one is reported."""
    v, vol, flat = mview
    m = _part(ref, "export", "roiFlat")
    view_set(v, "curBase", flat)
    out = E.mlr_export_roi(v, [str(tmp_path / "roi_flat.nii")], fix_flat=False)
    data, h = nifti.read_nifti(out[0])
    _same_header(out[0], _bytes(m.headerBytes), "mlrExportROI (flat)")
    assert list(data.shape) == [int(x) for x in np.ravel(m.dims)]
    mine = np.flatnonzero(data.ravel(order="F") > 0.5) + 1
    assert np.array_equal(mine, np.asarray(m.set, dtype=np.int64).ravel())
    fixed = E.mlr_export_roi(v, [str(tmp_path / "roi_flat_fixed.nii")])
    n = int((nifti.read_nifti(fixed[0])[0] > 0.5).sum())
    print(f"flat ROI export: MATLAB sets {len(mine)} voxels, the fixed export {n}")


# ==============================================================================================
# mrSliceExport (Export Images)
# ==============================================================================================
@pytest.mark.session
def test_export_images_match_mrsliceexport(ref, mview, tmp_path):
    """mrSliceExport's per-slice images and montage. MATLAB's crop (from basedims, which fits
    the image here: an axial slice rotated by 90 degrees) is reproduced (crop_from_image=False);
    the fixed crop must give the same here."""
    v, vol, flat = mview
    m = _part(ref, "images")
    view_set(v, "curBase", vol)
    view_set(v, "sliceOrientation", float(np.ravel(m.sliceOrientation)[0]))
    view_set(v, "rotate", float(np.ravel(m.rotate)[0]))
    view_set(v, "curOverlay", 1)
    assert int(view_get(v, "baseSliceIndex")) == int(np.ravel(m.sliceIndex)[0])
    view_set(v, "curSlice", float(np.ravel(m.curSlice)[0]))
    if "overlayClip" in m:
        # (in MATLAB's window these come from its sliders, which viewSet curOverlay sets)
        print(f"overlay clip: MATLAB's window {np.ravel(m.overlayClip).tolist()}, here "
              f"{[view_get(v, 'overlayMin'), view_get(v, 'overlayMax')]}; alpha "
              f"{float(np.ravel(m.alpha)[0])} and {view_get(v, 'alpha')}")
    slices = [float(s) for s in np.ravel(m.sliceList)]
    scans = [int(s) for s in np.ravel(m.scanList)]
    args = (np.ravel(m.imrange), slices)
    rest = (float(np.ravel(m.nRows)[0]), scans)
    out = E.mr_slice_export(v, *args, str(tmp_path / "Images" / "image.tif"), *rest, show=False,
                            crop_from_image=False)
    for k, s in enumerate(slices):
        mine = T.read_tiff(str(tmp_path / "Images" / f"im_01_{int(s):02d}.tif"))[0]
        theirs = _u8(as_list(m.images)[k])
        _compare_image(mine, theirs, f"slice {int(s)}")
    # The montage. MATLAB's montage() (Image Processing Toolbox, R2018b on) resizes it to the
    # screen, bicubic, when no ThumbnailSize is given (two 320 x 179 slices became 1788 x 2000 on
    # the owner's Mac); mrPyTools keeps the slices' own pixels, as mrSliceExport's montage was
    # before R2018b (docs/differences.md). So: ours is MATLAB's per-slice images tiled, exactly,
    # and MATLAB's resized montage has the same layout and content.
    mine = T.read_tiff(out)[0]
    tiled = _tile([_u8(x) for x in as_list(m.images)], int(np.ravel(m.nRows)[0]))
    _compare_image(mine, tiled, "montage (MATLAB's slices, tiled)")
    _same_layout(mine, _u8(m.montage))
    fixed = E.mr_slice_export(v, *args, str(tmp_path / "F" / "image.tif"), *rest, show=False)
    assert np.array_equal(T.read_tiff(fixed)[0], T.read_tiff(out)[0])


def _tile(images, nrows):
    """montage's layout: nrows rows, ceil(n/nrows) columns, filled row by row, black where no
    image is left (all images the size of the first, as mrSliceExport's are)."""
    h, w = images[0].shape[:2]
    ncols = -(-len(images) // nrows)
    out = np.zeros((nrows * h, ncols * w) + images[0].shape[2:], dtype=np.uint8)
    for k, im in enumerate(images):
        r, c = divmod(k, ncols)
        out[r * h:(r + 1) * h, c * w:(c + 1) * w] = im
    return out


def _same_layout(ours, matlab):
    """MATLAB's screen-resized montage against ours: the same aspect ratio (to a pixel), and
    sampled at the centres of our pixels the same image but for the bicubic resize's ringing."""
    h, w = ours.shape[:2]
    H, W = matlab.shape[:2]
    assert abs(H / W - h / w) < 1.0 / min(h, w), f"montage aspect {H}x{W} vs {h}x{w}"
    r = np.clip(np.round((np.arange(h) + 0.5) * H / h - 0.5).astype(int), 0, H - 1)
    c = np.clip(np.round((np.arange(w) + 0.5) * W / w - 0.5).astype(int), 0, W - 1)
    d = np.abs(matlab[np.ix_(r, c)].astype(float) - ours.astype(float))
    print(f"MATLAB's resized montage ({H}x{W}) at our pixels: mean |d| {d.mean():.2f}, "
          f"95th percentile {np.percentile(d, 95):.0f}")
    assert d.mean() < 2 and np.percentile(d, 95) <= 8


def _compare_image(a, b, what):
    assert a.shape == b.shape, f"{what}: {a.shape} vs MATLAB's {b.shape}"
    d = np.abs(a.astype(int) - b.astype(int))
    n = int((d > 0).sum())
    print(f"{what}: {n}/{d.size} values differ, at most by {int(d.max())}")
    assert d.max() <= 1 and n <= 1e-3 * d.size, f"{what}: {n} values differ (max {d.max()})"


# ==============================================================================================
# mlrExportForAnalysis
# ==============================================================================================
@pytest.mark.session
def test_export_for_analysis_matches_mlrexportforanalysis(ref, mview):
    v, vol, flat = mview
    fa = _part(ref, "forAnalysis")
    assert str(fa.matHeader).startswith("MATLAB 7.3 MAT-file")    # (the format the port changes)
    m = fa.output
    params = {k: float(np.ravel(fa.params[k])[0]) for k in fa.params.fieldnames}
    ours = E.export_for_analysis_output(v, params)
    assert ours.fieldnames == m.fieldnames
    for f in ("experimentName", "groupName", "description"):
        assert ours[f] == m[f], f
    assert ours.scanNum == float(np.ravel(m.scanNum)[0])
    assert is_empty(ours.tSeries) and is_empty(m.tSeries)
    np.testing.assert_array_equal(ours.dims, np.asarray(m.dims, float).reshape(ours.dims.shape))
    assert float(np.ravel(ours.framePeriod)[0]) == float(np.ravel(m.framePeriod)[0])
    assert is_empty(ours.concatInfo) and is_empty(m.concatInfo)
    assert ours.nroi == float(np.ravel(m.nroi)[0]) == 1.0
    mr, orr = as_list(m.roi)[0], as_list(ours.roi)[0]
    # the ROI's own fields (isroi's), then the nine loadROITSeries adds, in its order
    assert orr.fieldnames[-9:] == mr.fieldnames[-9:] and set(orr.fieldnames) == set(mr.fieldnames)
    assert orr.groupNum == mr.groupNum == "Averages" and orr.name == mr.name
    np.testing.assert_array_equal(np.asarray(orr.scanCoords, float),
                                  np.asarray(mr.scanCoords, float))
    assert orr.n == float(np.ravel(mr.n)[0])
    np.testing.assert_array_equal(np.asarray(orr.tSeries, float), np.asarray(mr.tSeries, float))
    # double whatever defaultPrecision (loadROITSeries' nan(n, frames))
    assert np.asarray(orr.tSeries).dtype == np.asarray(mr.tSeries).dtype == np.float64
    np.testing.assert_allclose(orr.scan2roi, mr.scan2roi, atol=1e-10)
    for f in ("framePeriod", "nFrames", "scanNum"):
        assert float(np.ravel(orr[f])[0]) == float(np.ravel(mr[f])[0]), f
    mo, oo = as_list(m.overlay), as_list(ours.overlay)
    assert [o.name for o in oo] == [o.name for o in mo]
    for a, b in zip(oo, mo):
        np.testing.assert_array_equal(np.asarray(a.data, float), np.asarray(b.data, float))


# ==============================================================================================
# importOverlay
# ==============================================================================================
def _formula(dims, frame):
    x, y, z = np.meshgrid(*[np.arange(1, int(n) + 1) for n in dims], indexing="ij")
    return np.mod(x + 2 * y + 3 * z + 5 * frame, 17).astype(np.float32) - 4


def _params(p) -> dict:
    out = {}
    for k in p.fieldnames:
        x = p[k]
        out[k] = x if isinstance(x, str) else (np.asarray(x, float) if np.size(x) != 1 else
                                               float(np.ravel(x)[0]))
    return out


@pytest.mark.session
@pytest.mark.parametrize("case", ["scan", "oblique"])
def test_import_overlay_matches_importoverlay(ref, mview, tmp_path, case):
    v, vol, flat = mview
    imp = ref.importOverlay
    m = _part(ref, "importOverlay", case)
    p = m.paramsIn
    path = tmp_path / str(p.filename)
    dims = np.ravel(imp.scanDims) if case == "scan" else np.ravel(imp.obliqueDims)
    frames = [1, 2] if case == "scan" else [1]
    data = np.stack([_formula(dims, f) for f in frames], axis=3)
    path.write_bytes(_bytes(m.niiPrefix) + data.astype("<f4").tobytes(order="F"))
    params = _params(p)
    params["pathname"] = str(path)
    names = I.import_overlay(v, params=MatStruct(params))
    mo = as_list(m.overlays)
    assert names == [q.name for q in mo]
    slices = [int(s) - 1 for s in np.ravel(imp.slices)]
    for name, q in zip(names, mo):
        ov = view_get(v, "overlay", view_get(v, "overlayNum", name))
        for f in ("range", "clip"):
            np.testing.assert_array_equal(np.ravel(ov[f]), np.ravel(q[f]))
        np.testing.assert_allclose(ov.colormap, q.colormap, atol=1e-15)
        assert ov["function"] == q["function"] and ov.colormapType == q.colormapType
        assert float(ov.alpha) == float(np.ravel(q.alpha)[0]) and ov.interrogator == q.interrogator
        for k in q.params.fieldnames:
            if k != "pathname":
                a, b = ov.params[k], q.params[k]
                assert (a == b) if isinstance(b, str) else np.array_equal(
                    np.ravel(np.asarray(a, float)), np.ravel(np.asarray(b, float))), k
        mine = np.asarray(as_list(ov.data)[0], float)
        assert list(mine.shape) == [int(x) for x in np.ravel(q.dataSize)]
        _compare_volume(mine[:, :, slices], q.slices, f"importOverlay {case} {name}")
        assert float(np.nansum(mine)) == pytest.approx(float(q.nansum), rel=1e-6, abs=1e-6)
