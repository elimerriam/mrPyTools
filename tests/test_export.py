"""File > Export (edit/exports.py), the base-space resampling it uses (render/basespace.py) and
the TIFF writer (io/tiff.py): on small synthetic sessions, each result recomputed independently
from what MATLAB's code does (mrExport2SR, mlrExportROI, mlrExportForAnalysis, mrSliceExport,
getBaseSpaceOverlay, getNewSpaceOverlay, imwrite), plus read-only checks on the example session.
The comparison with MATLAB's own output is tests/test_export_reference.py."""

import os
import struct

import numpy as np
import pytest

import _example_data       # (where the real example data are: tests/_example_data.py)
from _session_factory import make_session
from mrpytools.core.mlr import mlr
from mrpytools.core.validate import isanalysis, isoverlay, isroi
from mrpytools.core.view import to_cell, view_get, view_set
from mrpytools.edit import exports as E
from mrpytools.io import matfile, nifti
from mrpytools.io import tiff as T
from mrpytools.io.anat import load_anat
from mrpytools.io.matfile import MatStruct, MatStructArray, as_list
from mrpytools.mlab import mround
from mrpytools.plugins import registry as R
from mrpytools.render import basespace as B

DIMS = (4, 5, 3)                 # scan voxels, 2 x 2 x 3 mm (make_session)
ANAT = (7, 9, 6)                 # anatomy voxels, 1.5 mm
ANAT_SFORM = np.array([[1.5, 0, 0, -0.5], [0, 1.5, 0, 0.25], [0, 0, 1.5, -1.0], [0, 0, 0, 1.0]])
ROI_VOXELS = [(2, 3, 2), (3, 3, 2), (4, 5, 3), (7, 9, 6)]      # in anatomy voxels (1-based)


def _write_anat(path, data, sform=ANAT_SFORM, prec="float32"):
    pd = np.ones((8, 1))
    pd[1:4, 0] = np.sqrt((np.asarray(sform)[:3, :3] ** 2).sum(axis=0))
    h = MatStruct(pixdim=pd, xyzt_units=10.0, qform44=np.asarray(sform, float), qform_code=1.0,
                  sform44=np.asarray(sform, float), sform_code=1.0)
    nifti.write_nifti(path, np.asarray(data), h, prec)


def _roi(voxels=ROI_VOXELS, xform=ANAT_SFORM, voxel_size=(1.5, 1.5, 1.5), name="r1"):
    c = np.array([[float(x) for x, _, _ in voxels], [float(y) for _, y, _ in voxels],
                  [float(z) for _, _, z in voxels], [1.0] * len(voxels)])
    return isroi(MatStruct(name=name, voxelSize=np.array([list(voxel_size)]),
                           xform=np.asarray(xform, float), coords=c, color="red",
                           sformCode=1.0))[1]


@pytest.fixture
def ses(tmp_path, monkeypatch):
    """Two scans (6 frames, 1 junk), an anatomy base at 1.5 mm offset from the scans, an analysis
    'test' with overlays co and amp, one ROI in anatomy voxels."""
    rng = np.random.default_rng(3)
    root = tmp_path / "s"
    datas = [rng.normal(100, 5, DIMS + (6,)).astype(np.float32) for _ in range(2)]
    v = make_session(str(root), datas, monkeypatch=monkeypatch)
    del mlr.warn                     # (make_session silenced mr_init's warnings; record ours)
    adir = root / "Anatomy"
    adir.mkdir(exist_ok=True)
    anat = rng.uniform(0, 1000, ANAT).astype(np.float32)
    _write_anat(str(adir / "anat.nii"), anat)
    load_anat(v, "anat.nii", str(adir))
    co = [rng.uniform(0, 1, DIMS) for _ in range(2)]
    co[1][0, 0, 0] = np.nan
    amp = [rng.uniform(0, 10, DIMS) for _ in range(2)]
    ovs = MatStructArray([isoverlay(MatStruct(
        groupName="Raw", name=n, params=MatStruct(), range=np.array([[0.0, hi]]),
        clip=np.array([[0.0, hi]]), data=to_cell(d)))[1] for n, d, hi in
        (("co", co, 1.0), ("amp", amp, 10.0))])
    an = isanalysis(MatStruct(name="test", groupName="Raw", type="dummy", overlays=ovs,
                              curOverlay=1.0, params=MatStruct(), d=to_cell([None, None])))[1]
    view_set(v, "newAnalysis", an)
    view_set(v, "newROI", _roi())
    view_set(v, "currentROI", 1)
    yield v, root, {"datas": datas, "anat": anat, "co": co, "amp": amp}
    mlr.reset()


# ==============================================================================================
# io/tiff.py
# ==============================================================================================
def test_im2uint8_is_matlabs():
    x = np.array([[0.0, 1.0, 0.5, 0.501 / 255, 1.5 / 255, -0.2, 1.7, np.nan, 254.5 / 255]])
    assert T.im2uint8(x).tolist() == [[0, 255, 128, 1, 2, 0, 255, 0, 255]]
    assert T.im2uint8(np.array([[True, False]])).tolist() == [[255, 0]]
    u = np.array([[3, 4]], dtype=np.uint8)
    assert T.im2uint8(u) is u
    with pytest.raises(TypeError):
        T.im2uint8(np.array([[3]], dtype=np.int16))


def test_tiff_round_trip_and_layout(tmp_path):
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (37, 361, 3), dtype=np.uint8)
    p = T.write_tiff(str(tmp_path / "a.tif"), img)
    back, tags = T.read_tiff(p)
    assert back.dtype == np.uint8 and np.array_equal(back, img)
    data = open(p, "rb").read()
    assert data[:4] == b"II*\x00"
    diroff = struct.unpack("<I", data[4:8])[0]
    # the strips first, right after the header, then the IFD (on a word boundary), sorted tags
    rps = 8192 // (361 * 3)                                    # libtiff's default: 7 rows
    assert tags[278] == (rps,) and len(tags[273]) == -(-37 // rps)
    assert tags[273][0] == 8 and diroff == 8 + 37 * 361 * 3 + ((8 + 37 * 361 * 3) & 1)
    n = struct.unpack("<H", data[diroff:diroff + 2])[0]
    order = [struct.unpack("<H", data[diroff + 2 + 12 * k:diroff + 4 + 12 * k])[0]
             for k in range(n)]
    assert order == sorted(order) == [256, 257, 258, 259, 262, 273, 274, 277, 278, 279, 282,
                                      283, 284, 296]
    assert tags[274] == (1,)                       # Orientation top-left, as imwrite writes it
    assert tags[256] == (361,) and tags[257] == (37,) and tags[258] == (8, 8, 8)
    assert tags[259] == (1,) and tags[262] == (2,) and tags[277] == (3,) and tags[284] == (1,)
    assert tags[282] == ((72, 1),) and tags[283] == ((72, 1),) and tags[296] == (2,)
    assert sum(tags[279]) == 37 * 361 * 3
    # values that do not fit in an entry follow the IFD, in libtiff's order: the resolutions,
    # BitsPerSample, StripByteCounts (SHORT: every count fits in 16 bits), StripOffsets (LONG)
    after = diroff + 2 + 12 * n + 4
    assert struct.unpack("<II", data[after:after + 8]) == (72, 1)
    assert struct.unpack("<3H", data[after + 16:after + 22]) == (8, 8, 8)
    assert len(data) == after + 16 + 6 + (2 + 4) * len(tags[273])   # (all even: no padding)


def test_tiff_grayscale_double_and_options(tmp_path):
    g = np.linspace(0, 1, 20).reshape(4, 5)
    p = T.write_tiff(str(tmp_path / "g.tif"), g, software="MATLAB", description="x",
                     resolution=96)
    back, tags = T.read_tiff(p)
    assert np.array_equal(back, T.im2uint8(g)) and tags[262] == (1,) and tags[258] == (8,)
    assert tags[305] == "MATLAB" and tags[270] == "x" and tags[282] == ((96, 1),)
    one = T.write_tiff(str(tmp_path / "one.tif"), np.zeros((2, 2, 3), np.uint8))
    assert T.read_tiff(one)[1][273] == (8,)                    # one strip: inline
    with pytest.raises(ValueError):
        T.write_tiff(str(tmp_path / "bad.tif"), np.zeros((2, 2, 4), np.uint8))


def test_read_tiff_packbits_and_big_endian(tmp_path):
    """MATLAB's own TIFFs are PackBits-compressed: the reader decodes them."""
    img = np.array([[[1, 2, 3], [1, 2, 3], [9, 9, 9]]], dtype=np.uint8)     # 1 x 3 RGB
    row = img.tobytes()                                         # 9 bytes
    packed = bytes([1]) + row[:2] + bytes([256 - 2]) + bytes([3]) + bytes([5]) + row[3:]
    # literal 2 (1,2), repeat 3 x 3... check by construction: decode must give row
    assert T._unpackbits(packed, 100)[:2] == row[:2]
    packed = bytes([8]) + row                                   # one literal run of 9
    entries = [(256, 3, 1, 3), (257, 3, 1, 1), (258, 3, 3, None), (259, 3, 1, 32773),
               (262, 3, 1, 2), (273, 4, 1, None), (277, 3, 1, 3), (278, 3, 1, 1),
               (279, 4, 1, len(packed)), (284, 3, 1, 1)]
    for endian, magic in (("<", b"II"), (">", b"MM")):
        ifd_off = 8
        n = len(entries)
        extra_off = ifd_off + 2 + 12 * n + 4
        bps_off, strip_off = extra_off, extra_off + 6
        out = bytearray(magic + struct.pack(endian + "HI", 42, ifd_off))
        out += struct.pack(endian + "H", n)
        for tag, typ, count, val in entries:
            if tag == 258:
                out += struct.pack(endian + "HHII", tag, typ, count, bps_off)
            elif tag == 273:
                out += struct.pack(endian + "HHII", tag, typ, count, strip_off)
            elif typ == 3:
                out += struct.pack(endian + "HHIHH", tag, typ, count, val, 0)
            else:
                out += struct.pack(endian + "HHII", tag, typ, count, val)
        out += struct.pack(endian + "I", 0)
        out += struct.pack(endian + "3H", 8, 8, 8) + packed
        p = tmp_path / f"pb{endian == '>'}.tif"
        p.write_bytes(bytes(out))
        back, tags = T.read_tiff(str(p))
        assert np.array_equal(back, img) and tags[259] == (32773,)


# ==============================================================================================
# render/basespace.py
# ==============================================================================================
def _matlab_resample(data, xform, X, Y, Z):
    """getNewSpaceOverlay with interp3 'nearest', written out: xform rounded to 1e-7, a slice
    skipped when no point is inside [0, dims] on all three axes, floor(c + 0.5) inside [1, n]."""
    xform = mround(np.asarray(xform, float) / 1e-7) * 1e-7
    out = np.full(X.shape, np.nan)
    dims = np.array(data.shape[:3], float)
    for k in range(X.shape[2]):
        h = np.vstack([X[:, :, k].ravel("F"), Y[:, :, k].ravel("F"), Z[:, :, k].ravel("F"),
                       np.ones(X[:, :, k].size)])
        oc = xform @ h
        if not np.any(np.all((oc[:3] >= 0) & (oc[:3] <= dims[:, None]), axis=0)):
            continue
        vals = np.full(oc.shape[1], np.nan)
        inside = np.all((oc[:3] >= 1) & (oc[:3] <= dims[:, None]), axis=0)
        idx = np.floor(oc[:3, inside] + 0.5).astype(int) - 1
        vals[inside] = data[idx[0], idx[1], idx[2]]
        out[:, :, k] = vals.reshape(X.shape[:2], order="F")
    return out


def test_new_space_overlay_identity_translation_and_rounding():
    rng = np.random.default_rng(1)
    data = rng.normal(size=(5, 6, 4))
    X, Y, Z = np.meshgrid(np.arange(1.0, 6), np.arange(1.0, 7), np.arange(1.0, 5), indexing="ij")
    same = B.get_new_space_overlay(data, np.eye(4), X, Y, Z, "nearest", progress=lambda f: None)
    assert np.array_equal(same, data)
    # 1e-9 off the identity: rounded away, still exact (MATLAB's reason for the rounding)
    near = np.eye(4)
    near[0, 3] = 4e-8
    near[1, 1] = 1 + 3e-9
    assert np.array_equal(B.get_new_space_overlay(data, near, X, Y, Z, "nearest",
                                                  progress=lambda f: None), data)
    shift = np.eye(4)
    shift[:3, 3] = [1, -1, 2]
    got = B.get_new_space_overlay(data, shift, X, Y, Z, "nearest", progress=lambda f: None)
    np.testing.assert_array_equal(got, _matlab_resample(data, shift, X, Y, Z))
    assert np.isnan(got[-1]).all() and got[0, 1, 0] == data[1, 0, 2]
    lin = B.get_new_space_overlay(data, np.diag([0.5, 0.5, 0.5, 1.0]), X, Y, Z, "linear",
                                  progress=lambda f: None)
    assert lin.shape == data.shape and lin[1, 1, 1] == pytest.approx(data[0, 0, 0])
    with pytest.raises(NotImplementedError, match="pchip"):
        B.get_new_space_overlay(data, np.eye(4), X, Y, Z, "pchip", progress=lambda f: None)
    for method in ("cubic", "spline"):                      # ported (tests/test_interp_cubic.py)
        same = B.get_new_space_overlay(data, np.eye(4), X, Y, Z, method, progress=lambda f: None)
        np.testing.assert_allclose(same, data, atol=1e-9)


def test_new_space_overlay_skips_slices_outside_and_keeps_several_overlays():
    data = np.arange(2 * 2 * 2 * 2, dtype=float).reshape(2, 2, 2, 2)
    X, Y, Z = np.meshgrid([1.0, 2.0], [1.0, 2.0], [1.0, 2.0, 9.0], indexing="ij")
    got = B.get_new_space_overlay(data, np.eye(4), X, Y, Z, "nearest", progress=lambda f: None)
    assert got.shape == (2, 2, 3, 2)
    assert np.array_equal(got[:, :, :2], data) and np.isnan(got[:, :, 2]).all()


def test_base_space_overlay_volume(ses):
    v, root, d = ses
    new, vox = B.get_base_space_overlay(v, d["co"][0], 1, None, "nearest")
    b2s = np.asarray(view_get(v, "base2scan", 1, None, 1), float)
    X, Y, Z = np.meshgrid(*[np.arange(1.0, n + 1) for n in ANAT], indexing="ij")
    np.testing.assert_array_equal(new, _matlab_resample(d["co"][0], b2s, X, Y, Z))
    assert np.isfinite(new).any() and np.isnan(new).any()
    np.testing.assert_allclose(vox, [1.5, 1.5, 1.5])
    new2, vox2, coords = B.get_base_space_overlay(v, d["co"][0], 1, None, "nearest",
                                                  return_coords=True)
    assert coords.shape == ANAT + (3,) and coords[2, 3, 4].tolist() == [3.0, 4.0, 5.0]


def test_base_space_overlay_already_in_base_space(ses, headless_ui):
    v, root, d = ses
    load_anat(v, "run01.nii", str(root / "Raw" / "TSeries"))     # the scan's own grid
    new, vox = B.get_base_space_overlay(v, d["co"][0], 1)
    assert new is d["co"][0] or np.array_equal(new, d["co"][0])
    assert any("already in the base space" in m for m in headless_ui.messages)


def test_flat_voxel_size_and_dilation():
    m = np.zeros((7, 7, 7), bool)
    m[3, 3, 3] = True
    dil = B._dilate_box(m, 2)
    assert dil.sum() == 125 and dil[1:6, 1:6, 1:6].all()
    # a regular grid 2 apart along rows, 3 along columns, 1 along depths, voxel size 1.5
    X, Y, Z = np.meshgrid(np.arange(1.0, 21) * 2, np.arange(1.0, 21) * 3, np.arange(1.0, 12),
                          indexing="ij")
    X0 = X.copy()
    X0[:3] = 0                                         # the flat's border: left out
    vox = B.flat_voxel_size([1.5, 1.5, 1.5], X, Y, Z, X0)
    np.testing.assert_allclose(vox, [3.0, 4.5, 1.5])
    assert B._nanmean_nested(np.array([[[1.0, np.nan], [3.0, np.nan]]])) == 2.0


def test_flat_depths_are_matlabs_colon(monkeypatch):
    """getBaseSpaceOverlay asks for the coordMap at 0:1/(depthBins-1):1: MATLAB's colon, bit for
    bit (its 4th value is 0.30000000000000004, not 3/10)."""
    from mrpytools.mlab import mcolon
    d = B.flat_depths(11)
    assert d.shape == (1, 11) and np.array_equal(d, mcolon(0, 0.1, 1))
    assert d[0, 3] == 0.30000000000000004 and d[0, 3] != 3 / 10
    assert B.flat_depths(1).tolist() == [[0.0]]                 # 0:Inf:1
    import mrpytools.core.view as CV
    seen = {}

    def fake_view_get(v, param, *args):
        p = param.lower()
        if p == "basecoordmap":
            seen["depths"] = args[1]
            return MatStruct(coords=np.zeros((2, 2, 1, 3, 11)))
        return {"basesliceindex": 3, "rotate": 0}[p]
    monkeypatch.setattr(CV, "view_get", fake_view_get)
    B._flat_coords(None, 1, 11, 0.0)
    assert np.array_equal(seen["depths"], mcolon(0, 0.1, 1))


# ==============================================================================================
# Export > Overlay (mrExport2SR)
# ==============================================================================================
def test_mr_export_2sr_volume(ses, tmp_path, monkeypatch):
    v, root, d = ses
    monkeypatch.setattr(E, "_nifti_ext", lambda: ".img")
    out = E.mr_export_2sr(v, str(tmp_path / "ov.nii"), interp_method="nearest")
    assert out == str(tmp_path / "ov.img")                    # stripext + the preference
    data, h = nifti.read_nifti(out)
    want, _ = B.get_base_space_overlay(v, d["co"][0], 1, 1, "nearest")
    np.testing.assert_array_equal(data, want.astype(np.float32).astype(float))
    raw = open(str(tmp_path / "ov.img"), "rb").read()
    nans = np.isnan(want.astype(np.float32)).ravel(order="F")
    assert raw[:4 * 3].__len__() and np.frombuffer(raw, "<u4")[nans].tolist() == \
        [0xFFC00000] * int(nans.sum())                         # MATLAB's NaN, little endian
    base = view_get(v, "basehdr")
    assert h.datatype == 16 and h.bitpix == 32 and h.scl_slope == 1 and h.endian == "l"
    np.testing.assert_allclose(h.sform44, base.sform44, atol=1e-6)
    np.testing.assert_allclose(h.qform44, base.qform44, atol=1e-5)
    assert np.ravel(h.dim)[:4].tolist() == [3, *ANAT]
    np.testing.assert_allclose(np.ravel(h.pixdim)[1:4], [1.5, 1.5, 1.5], atol=1e-6)


def test_mr_export_2sr_refuses_without_overlay_or_base(ses, tmp_path, headless_ui):
    v, root, d = ses
    view_set(v, "deleteAnalysis", 1)
    assert E.mr_export_2sr(v, str(tmp_path / "x.img")) is None
    assert headless_ui.warnings[-1] == "(mrExport2SR) No overlay to export"
    assert not os.path.exists(tmp_path / "x.img")


def test_export_overlay_command_asks_for_the_file(ses, tmp_path, headless_ui, monkeypatch):
    v, root, d = ses
    assert E.export_overlay_command(v) is None                 # headless: cancelled
    c = headless_ui.calls_to("put_file")[-1]
    assert c.args[0] == "Specify name of Nifti file to export overlay to"
    assert c.kwargs["start_path"] == str(root) and c.kwargs["filterspec"] == "*.img"
    monkeypatch.setattr(headless_ui, "put_file", lambda *a, **k: str(tmp_path / "o.img"))
    assert E.export_overlay_command(v) == str(tmp_path / "o.img")
    assert os.path.isfile(tmp_path / "o.hdr")


def test_mr_export_2sr_asks_before_overwriting_a_file_not_named(ses, tmp_path, headless_ui,
                                                                monkeypatch):
    """The save dialog confirms the name chosen (flat.nii); the preference makes it flat.hdr/.img
    -- here a base anatomy's files. MATLAB overwrites them without a word; here it asks (No
    without a GUI), and ask_overwrite=False reproduces MATLAB."""
    v, root, d = ses
    monkeypatch.setattr(E, "_nifti_ext", lambda: ".img")
    _write_anat(str(tmp_path / "flat.img"), np.ones((3, 4, 5), np.float32))
    before = [(tmp_path / f).read_bytes() for f in ("flat.hdr", "flat.img")]
    n_q = len(headless_ui.calls_to("ask_question"))
    assert E.mr_export_2sr(v, str(tmp_path / "flat.nii"), interp_method="nearest") is None
    q = headless_ui.calls_to("ask_question")[n_q:]
    assert len(q) == 1 and q[0].args[1:] == (["Yes", "No"], "No")
    assert "written as flat.img" in q[0].args[0] and "not as flat.nii" in q[0].args[0]
    assert "flat.hdr and flat.img already exist" in q[0].args[0]
    assert headless_ui.warnings[-1] == ("(mrExport2SR) Nothing written: flat.hdr and flat.img "
                                        "not overwritten")
    assert [(tmp_path / f).read_bytes() for f in ("flat.hdr", "flat.img")] == before
    monkeypatch.setattr(headless_ui, "ask_question", lambda q, c, dflt=None: "Yes")
    assert E.mr_export_2sr(v, str(tmp_path / "flat.nii"), interp_method="nearest") == \
        str(tmp_path / "flat.img")
    assert nifti.read_nifti(str(tmp_path / "flat.img"))[0].shape == ANAT
    # the name chosen is the file written (the dialog asked), or MATLAB's behaviour: no question
    asked = []
    monkeypatch.setattr(headless_ui, "ask_question", lambda q, c, dflt=None: asked.append(q))
    assert E.mr_export_2sr(v, str(tmp_path / "flat.img"), interp_method="nearest") is not None
    assert E.mr_export_2sr(v, str(tmp_path / "flat.hdr"), interp_method="nearest") is not None
    assert E.mr_export_2sr(v, str(tmp_path / "flat.nii"), interp_method="nearest",
                           ask_overwrite=False) == str(tmp_path / "flat.img")
    assert not asked


# ==============================================================================================
# Export > ROI (mlrExportROI)
# ==============================================================================================
def _roi_volume(dims, voxels):
    d = np.zeros(dims)
    for x, y, z in voxels:
        if 1 <= x <= dims[0] and 1 <= y <= dims[1] and 1 <= z <= dims[2]:
            d[x - 1, y - 1, z - 1] = 1
    return d


def test_mlr_export_roi_volume_float_base(ses, tmp_path):
    v, root, d = ses
    out = E.mlr_export_roi(v, str(tmp_path / "r1.nii"))       # a single name as a str
    assert out == [str(tmp_path / "r1.nii")]
    data, h = nifti.read_nifti(out[0])
    np.testing.assert_array_equal(data, _roi_volume(ANAT, ROI_VOXELS))
    assert h.datatype == 16 and np.ravel(h.dim)[1:4].tolist() == list(ANAT)


def test_mlr_export_roi_int16_base_scales_as_cbiwritenifti(ses, tmp_path):
    v, root, d = ses
    _write_anat(str(root / "Anatomy" / "anat16.nii"), (d["anat"] / 10).astype(np.int16),
                prec="int16")
    load_anat(v, "anat16.nii", str(root / "Anatomy"))
    out = E.mlr_export_roi(v, [str(tmp_path / "r16.nii")])
    raw, h = nifti.read_nifti(out[0], prec="native")
    assert h.datatype == 4 and h.scl_slope == pytest.approx(1 / 32767)
    np.testing.assert_array_equal(raw, _roi_volume(ANAT, ROI_VOXELS) * 32767)


def test_mlr_export_roi_back_to_the_original_orientation(ses, tmp_path):
    """A base loadAnat reoriented (its file is not LPI) is written in the file's orientation:
    each ROI voxel lands where the file's sform puts the same point in space."""
    v, root, d = ses
    perm = np.array([[0, 1.5, 0, -3.0], [0, 0, -1.5, 7.0], [-1.5, 0, 0, 4.0], [0, 0, 0, 1.0]])
    _write_anat(str(root / "Anatomy" / "obl.nii"), np.ones((9, 6, 7), np.float32), sform=perm)
    load_anat(v, "obl.nii", str(root / "Anatomy"))
    orient = E._base_struct_field(v, "originalOrient")
    assert orient and orient != "LPI"
    base_xform = np.asarray(view_get(v, "baseXform"), float)
    roi = _roi([(1, 1, 1), (2, 3, 4), (4, 2, 5)], xform=base_xform, name="obl")
    view_set(v, "newROI", roi)
    view_set(v, "currentROI", view_get(v, "roiNum", "obl"))
    out = E.mlr_export_roi(v, [str(tmp_path / "obl_roi.nii")])
    data, h = nifti.read_nifti(out[0])
    assert data.shape == (9, 6, 7)
    np.testing.assert_allclose(h.sform44, perm, atol=1e-6)
    roi_coords = [(1, 1, 1), (2, 3, 4), (4, 2, 5)]
    want = np.zeros((9, 6, 7))
    for c in roi_coords:
        mag = base_xform @ np.array([c[0] - 1, c[1] - 1, c[2] - 1, 1.0])
        f = np.round(np.linalg.inv(perm) @ mag).astype(int)
        want[f[0], f[1], f[2]] = 1
    np.testing.assert_array_equal(data, want)


def test_mlr_export_roi_checks(ses, tmp_path, headless_ui):
    v, root, d = ses
    assert E.mlr_export_roi(v, ["a.nii", "b.nii"]) is None
    assert headless_ui.warnings[-1] == ("(mlrExportROI) number of file names must be identical "
                                        "to number of ROIs")
    view_set(v, "newROI", _roi([(50, 50, 50)], name="far"))
    empty = _roi([(1, 1, 1)], name="empty")
    empty.coords = np.zeros((4, 0))
    view_set(v, "newROI", empty)
    view_set(v, "currentROI", [1, 2, 3])
    names = [str(tmp_path / f"{x}.nii") for x in "abc"]
    out = E.mlr_export_roi(v, names)
    # an ROI outside the base gives a file of zeros (the voxels fail the bounds check); one
    # without coordinates gives MATLAB's warning, and it stops (the files before it are kept)
    assert out == names[:2] and not os.path.exists(names[2])
    assert nifti.read_nifti(names[1])[0].sum() == 0
    assert headless_ui.warnings[-1] == ("(mlrExportROI) This ROI does not have any coordinates "
                                        "in the base")
    v.s.curROI = None
    assert E.mlr_export_roi(v, "x.nii") is None
    assert headless_ui.warnings[-1] == "(mlrExportROI) No current ROI to export"


def test_mlr_export_roi_passed_in_header(ses, tmp_path):
    v, root, d = ses
    hdr = view_get(v, "basehdr").copy()
    hdr.datatype = 2.0                                        # uint8
    out = E.mlr_export_roi(v, [str(tmp_path / "u8.nii")], hdr=hdr)
    raw, h = nifti.read_nifti(out[0], prec="native")
    assert h.datatype == 2 and raw.max() == 255               # cbiWriteNifti's uint8 scaling


def test_export_roi_command_proposes_the_roi_name(ses, tmp_path, headless_ui, monkeypatch):
    v, root, d = ses
    assert E.export_roi_command(v) is None
    c = headless_ui.calls_to("put_file")[-1]
    assert c.args[0] == "Specify name of Nifti file to export ROI to"
    assert c.kwargs["start_path"] == os.path.join(str(root), "r1.img")
    monkeypatch.setattr(headless_ui, "put_file", lambda *a, **k: str(tmp_path / "r1.img"))
    assert E.export_roi_command(v) == [str(tmp_path / "r1.img")]


# ==============================================================================================
# Export for Analysis (mlrExportForAnalysis)
# ==============================================================================================
def test_export_for_analysis_params_info(ses, headless_ui):
    v, root, d = ses
    info = E.export_for_analysis_params_info(v)
    assert [e[0] for e in info] == ["fullTimeSeries", "roi", "roiFullTimeSeries",
                                    "eventRelatedAnalysis"]
    a = view_get(v, "analysis").copy(deep=False)
    a.type = "erAnal"
    a.name = "er"
    view_set(v, "newAnalysis", isanalysis(a)[1])
    info = E.export_for_analysis_params_info(v)
    assert [e[0] for e in info][-2:] == ["eventRelatedAnalysis", "getInstances"]
    assert "enable=0" in info[-1]


def test_export_for_analysis_output(ses):
    v, root, d = ses
    view_set(v, "curScan", 2)
    out = E.export_for_analysis_output(v, {"fullTimeSeries": 1, "roi": 1,
                                           "roiFullTimeSeries": 1, "eventRelatedAnalysis": 0})
    assert out.fieldnames == ["experimentName", "groupName", "scanNum", "description",
                              "tSeries", "dims", "framePeriod", "concatInfo", "nroi", "roi",
                              "overlay"]
    assert out.experimentName == "s" and out.groupName == "Raw" and out.scanNum == 2.0
    assert out.description == "scan2"
    np.testing.assert_array_equal(out.tSeries, d["datas"][1].astype(float))    # all 6 frames
    assert out.dims.tolist() == [[4.0, 5.0, 3.0, 6.0]] and out.framePeriod == 1.5
    assert out.concatInfo is None and out.nroi == 1.0
    roi = out.roi[0, 0]
    assert roi.fieldnames[-9:] == ["scanNum", "groupNum", "scanCoords", "scan2roi", "n",
                                   "tSeries", "concatInfo", "framePeriod", "nFrames"]
    assert roi.groupNum == "Raw" and roi.scanNum == 2.0       # the group's *name*, as MATLAB
    sc = np.asarray(roi.scanCoords, int)
    want = np.stack([d["datas"][1][x - 1, y - 1, z - 1, :] for x, y, z in sc.T]).astype(float)
    np.testing.assert_array_equal(roi.tSeries, want)
    ov = as_list(out.overlay)
    assert [o.name for o in ov] == ["co", "amp"]
    np.testing.assert_array_equal(ov[0].data, d["co"][1])     # the scan's data only
    assert isinstance(view_get(v, "overlay", 1).data, np.ndarray)       # (the view untouched)
    # the average ROI time series (MATLAB indexes the cell with () there and fails)
    out2 = E.export_for_analysis_output(v, {"roi": 1, "roiFullTimeSeries": 0})
    np.testing.assert_allclose(out2.roi[0, 0].tSeries, want.mean(axis=0, keepdims=True))
    assert out2.tSeries is None and "eventRelated" not in out2 and "pRF" not in out2


def test_export_for_analysis_event_related_prf_and_no_rois(ses, headless_ui):
    v, root, d = ses
    a = view_get(v, "analysis").copy(deep=False)
    a.type = "pRFAnal"
    a.name = "prf"
    a.d = to_cell([MatStruct(x=1.0), MatStruct(x=2.0)])
    view_set(v, "newAnalysis", isanalysis(a)[1])
    info = E.export_for_analysis_params_info(v)
    assert info[-1][0] == "pRFAnalysis"
    out = E.export_for_analysis_output(v, None)                # the dialog's defaults
    assert out.pRF.x == 1.0 and "eventRelated" not in out
    view_set(v, "curScan", 2)
    a.type = "erAnal"
    a.name = "er"
    a.d = to_cell([MatStruct(stimvol=1.0)])
    view_set(v, "newAnalysis", isanalysis(a)[1])
    out = E.export_for_analysis_output(v, {"eventRelatedAnalysis": 1})
    assert out.eventRelated is None
    assert "(mlrExportForAnalysis) No event related analysis for 2" in headless_ui.messages
    v.s.ROIs = MatStructArray([], list(_roi().keys()), (0, 0))
    v.s.curROI = None
    out = E.export_for_analysis_output(v, None)
    assert out.nroi == 0.0 and out.roi.shape == (0, 0)


def test_export_for_analysis_writes_a_mat_file_matlab_loads(ses, tmp_path):
    v, root, d = ses
    path = E.export_for_analysis(v, {"fullTimeSeries": 1, "roi": 1, "roiFullTimeSeries": 1},
                                 str(tmp_path / "s_Raw_1.mat"))
    back = matfile.loadmat(path)["output"]
    assert back.fieldnames[:4] == ["experimentName", "groupName", "scanNum", "description"]
    np.testing.assert_array_equal(back.tSeries, d["datas"][0])
    assert back.roi[0, 0].groupNum == "Raw"
    assert matfile.whosmat(path)[0][0] == "output"


def test_export_for_analysis_refuses_what_v7_cannot_hold(ses, tmp_path, monkeypatch):
    v, root, d = ses
    monkeypatch.setattr(E, "V7_LIMIT", 100)
    loads = []
    import mrpytools.io.tseries as TS
    monkeypatch.setattr(TS, "load_tseries", lambda *a, **k: loads.append(1))
    monkeypatch.setattr(TS, "load_roi_tseries", lambda *a, **k: loads.append(2))
    with pytest.raises(RuntimeError, match="v7.3"):
        E.export_for_analysis(v, {"fullTimeSeries": 1}, str(tmp_path / "big.mat"))
    assert not loads and not os.path.exists(tmp_path / "big.mat")
    # without the full time series: the ROIs' time series, the overlays and the analysis count
    # too (only the full time series was checked; savemat refused after everything was loaded)
    with pytest.raises(RuntimeError, match="v7.3"):
        E.export_for_analysis(v, {"fullTimeSeries": 0, "roi": 1, "roiFullTimeSeries": 1},
                              str(tmp_path / "big.mat"))
    assert not loads and not os.path.exists(tmp_path / "big.mat")


def _mat_size(output, tmp_path):
    p = tmp_path / "size.mat"
    matfile.savemat(str(p), {"output": output}, compress=False)
    n = os.path.getsize(p) - 128
    p.unlink()
    return n


def test_export_for_analysis_size_estimate_brackets_the_file(ses, tmp_path, monkeypatch):
    """The estimate made before loading is at least the size of the variable written (so what
    passes fits) and not far above it."""
    v, root, d = ses
    view_set(v, "curScan", 2)
    params = {"fullTimeSeries": 1, "roi": 1, "roiFullTimeSeries": 1}
    out = E.export_for_analysis_output(v, params)
    size = _mat_size(out, tmp_path)
    monkeypatch.setattr(E, "V7_LIMIT", size - 1)
    with pytest.raises(RuntimeError, match="v7.3"):
        E.export_for_analysis_output(v, params)
    monkeypatch.setattr(E, "V7_LIMIT", 2 * size + 100_000)
    assert E.export_for_analysis_output(v, params).fieldnames == out.fieldnames
    # the overlays alone above the limit
    monkeypatch.setattr(E, "V7_LIMIT", sum(np.asarray(c[1]).nbytes for c in (d["co"], d["amp"])))
    with pytest.raises(RuntimeError, match="overlays"):
        E.export_for_analysis_output(v, {"roi": 0})


def test_export_for_analysis_roi_time_series_are_double(ses):
    """loadROITSeries copies the voxels into nan(n, frames): double, also with defaultPrecision
    'single' (loadTSeries then reads single: the full time series stays single)."""
    v, root, d = ses
    from mrpytools.core.prefs import set_pref
    set_pref("defaultPrecision", "single")
    out = E.export_for_analysis_output(v, {"fullTimeSeries": 1, "roi": 1,
                                           "roiFullTimeSeries": 1})
    assert out.tSeries.dtype == np.float32
    roi = out.roi[0, 0]
    assert roi.tSeries.dtype == np.float64
    sc = np.asarray(roi.scanCoords, int)
    want = np.stack([d["datas"][0][x - 1, y - 1, z - 1, :] for x, y, z in sc.T]).astype(float)
    np.testing.assert_array_equal(roi.tSeries, want)


def test_export_for_analysis_command(ses, tmp_path, headless_ui, monkeypatch):
    v, root, d = ses
    assert E.export_for_analysis_command(v) is None             # the file dialog cancelled
    assert headless_ui.calls_to("params_dialog")[-1].args[0] == "Choose export options"
    c = headless_ui.calls_to("put_file")[-1]
    assert c.args[0] == "Save as" and c.kwargs["start_path"] == os.path.join(str(root),
                                                                            "s_Raw_1.mat")
    monkeypatch.setattr(headless_ui, "put_file", lambda *a, **k: str(tmp_path / "x.mat"))
    assert E.export_for_analysis_command(v) == str(tmp_path / "x.mat")


# ==============================================================================================
# Export Images (GLM_v2's exportImage_Callback, mrSliceExport)
# ==============================================================================================
def _expected_image(v, scan, slice_, imrange):
    from mrpytools.render.display import disp_base
    view_set(v, "curScan", scan)
    view_set(v, "curSlice", slice_)
    img = np.asarray(disp_base(v, view_get(v, "currentBase")).img, float)
    r, c = img.shape[:2]
    nx = [int(np.ceil(imrange[0] * (c - 1))) + 1, int(np.ceil(imrange[1] * (c - 1))) + 1]
    ny = [int(np.ceil(imrange[2] * (r - 1))) + 1, int(np.ceil(imrange[3] * (r - 1))) + 1]
    return T.im2uint8(img[ny[0] - 1:ny[1], nx[0] - 1:nx[1], :])


def test_mr_slice_export_volume(ses, tmp_path, headless_ui):
    v, root, d = ses
    view_set(v, "curScan", 2)
    view_set(v, "curSlice", 4)
    out_dir = tmp_path / "Images"
    out_dir.mkdir()
    (out_dir / "im_07_01.tif").write_bytes(b"old")                # an earlier export's: deleted
    (out_dir / "important.tif").write_bytes(b"mine")            # kept (MATLAB's rm im*.tif not)
    imrange = [0.2, 0.9, 0.0, 0.6]
    path = E.mr_slice_export(v, imrange, [5, 2], str(out_dir / "image.tif"), 2, [1, 2])
    assert path == str(out_dir / "image.tif")
    names = sorted(os.listdir(out_dir))
    assert names == ["im_01_02.tif", "im_01_05.tif", "im_02_02.tif", "im_02_05.tif",
                     "image.tif", "important.tif"]
    expected = {}
    for scan in (1, 2):
        for s in (5, 2):
            got = T.read_tiff(str(out_dir / f"im_{scan:02d}_{s:02d}.tif"))[0]
            expected[(scan, s)] = _expected_image(v, scan, s, imrange)
            np.testing.assert_array_equal(got, expected[(scan, s)])
    mont = T.read_tiff(path)[0]
    h, w = expected[(1, 2)].shape[:2]
    assert mont.shape == (2 * h, 2 * w, 3)
    order = [(1, 2), (1, 5), (2, 2), (2, 5)]                     # scan, then slice
    for k, key in enumerate(order):
        r, c = divmod(k, 2)
        np.testing.assert_array_equal(mont[r * h:(r + 1) * h, c * w:(c + 1) * w], expected[key])
    # the view's scan and slice are put back; the montage is shown
    view_set(v, "curScan", 2)        # (_expected_image moved them: check the export's restore)
    fig = headless_ui.figures[-1].spec
    assert fig.name == "Exported Montage" and fig.panels[0].axis_off
    assert headless_ui.calls_to("refresh_display")


def test_mr_slice_export_restores_scan_and_slice(ses, tmp_path):
    v, root, d = ses
    view_set(v, "curScan", 2)
    view_set(v, "curSlice", 4)
    E.mr_slice_export(v, None, [1, 3], str(tmp_path / "m.tif"), 1, [1])
    assert view_get(v, "curScan") == 2 and view_get(v, "curSlice") == 4
    mont = T.read_tiff(str(tmp_path / "m.tif"))[0]
    one = T.read_tiff(str(tmp_path / "im_01_01.tif"))[0]
    assert mont.shape[1] == 2 * one.shape[1]                     # 1 row, 2 columns


def test_mr_slice_export_blank_cells_and_matlab_crop(ses, tmp_path, headless_ui):
    v, root, d = ses
    E.mr_slice_export(v, None, [2], str(tmp_path / "m.tif"), 3, [1])      # 3 rows, 1 image
    mont = T.read_tiff(str(tmp_path / "m.tif"))[0]
    one = T.read_tiff(str(tmp_path / "im_01_02.tif"))[0]
    assert mont.shape[0] == 3 * one.shape[0] and not mont[one.shape[0]:].any()
    # MATLAB's crop takes columns from basedims(1) and rows from basedims(2): an unrotated axial
    # slice of this 7 x 9 anatomy has 7 rows and 9 columns, so MATLAB indexes rows 1:9 -- an
    # error (loadAnat's default rotation of 90 degrees happens to make it fit)
    view_set(v, "rotate", 0)
    with pytest.raises(IndexError, match="basedims"):
        E.mr_slice_export(v, None, [2], str(tmp_path / "m2.tif"), 1, [1], crop_from_image=False)
    assert E.mr_slice_export(v, None, [2], str(tmp_path / "m2.tif"), 1, [1]) is not None
    assert E.mr_slice_export(v, None, [2], str(tmp_path / "m3.tif"), 1, [3]) is None
    assert headless_ui.warnings[-1] == "There are only 2 scans"


def test_export_image_dialog_and_button(ses, tmp_path, headless_ui):
    v, root, d = ses
    assert E.export_image_command(v) is None                    # a modeless dialog
    c = headless_ui.calls_to("params_dialog")[-1]
    assert c.args[0] == "Export Slices Parameters" and c.kwargs["modal"] is False
    info = E.export_image_params_info(v)
    assert [e[0] for e in info] == ["tifFileName", "horizontalRange", "verticalRange",
                                    "scanList", "sliceList", "nRows", "exportImage"]
    assert info[0][1] == os.path.join(str(root), "Images", "image.tif")
    assert info[3][1] == "[1:1:2]" and info[4][1] == "[1:1:6]"
    params = {"tifFileName": str(tmp_path / "out" / "image.tif"),
              "horizontalRange": np.array([[0.0, 1.0]]), "verticalRange": np.array([[0.0, 1.0]]),
              "scanList": "[1:1:2]", "sliceList": "[3 1]", "nRows": 1.0}
    button = info[-1]
    fn, arg = button[button.index("callback") + 1], button[button.index("callbackArg") + 1]
    assert fn(arg, params) == str(tmp_path / "out" / "image.tif")
    assert sorted(os.listdir(tmp_path / "out")) == ["im_01_01.tif", "im_01_03.tif",
                                                     "im_02_01.tif", "im_02_03.tif", "image.tif"]
    # an error in the button's export is reported, not raised into the dialog
    assert fn(arg, dict(params, scanList="[1:")) is None
    assert headless_ui.errors and "scanList" in headless_ui.errors[-1].text
    headless_ui.errors.clear()


def test_montage_and_names():
    a = np.full((2, 3, 3), 10, np.uint8)
    b = np.full((2, 3, 3), 20, np.uint8)
    m = E.montage([a, b, a], 2, 2)
    assert m.shape == (4, 6, 3) and m[0, 0, 0] == 10 and m[0, 3, 0] == 20 and m[2, 0, 0] == 10
    assert not m[2:, 3:].any()
    assert E._fmt_d2(5) == "05" and E._fmt_d2(105) == "105"
    assert E._crop_indices([0.2, 0.8, 0.1, 0.9], 224, 320) == ([46, 180], [33, 289])


def test_export_anatomy_and_tseries_say_what_matlab_says(ses, headless_ui):
    v, root, d = ses
    assert E.export_anatomy_command(v) is None and E.export_tseries_command(v) is None
    assert headless_ui.warnings[-2:] == ["exportAnatomy not yet implemented",
                                         "exportTSeries not yet implemented"]


def test_mr_sub2ind():
    got = E.mr_sub2ind([3, 4, 5], [1, 3, 0, 2], [1, 4, 1, np.nan], [1, 5, 1, 2])
    assert got[:2].tolist() == [1.0, 60.0] and np.isnan(got[2:]).all()


# ==============================================================================================
# the registry entries
# ==============================================================================================
def test_file_export_and_import_items_are_registered():
    names = {"importGroupMenuItem": "import_group_scans", "importTSeriesMenuItem": "import_tseries",
             "importOverlayMenuItem": "import_overlay",
             "mlrExportForAnalysis": "export_for_analysis_command",
             "exportAnatomyMenuItem": "export_anatomy_command",
             "exportTSeriesMenuItem": "export_tseries_command",
             "exportOverlayMenuItem": "export_overlay_command",
             "exportROIMenuItem": "export_roi_command",
             "exportImageMenuItem": "export_image_command"}
    for name, fn in names.items():
        e = R.menu_entry(name)
        assert e.run is not None and str(e.run).endswith(":" + fn), name
        assert callable(R.resolve(e.run))
    assert R.menu_entry("exportROIMenuItem").done_text(["/a/r1.img"]) == \
        "Exported the ROI to r1.img"
    assert R.menu_entry("importTSeriesMenuItem").done_text(["x.nii"]) == "Imported 1 scan: x.nii"
    assert R.menu_entry("importOverlayMenuItem").done_text(None) is None
    assert R.check_registry() == []


# ==============================================================================================
# the example session (read only; the files go to tmp_path)
# ==============================================================================================
@pytest.fixture
def example(session_dir, monkeypatch):
    from mrpytools.core.mlr import close_session, open_session
    from mrpytools.core.view import new_view
    from mrpytools.io.session import load_analysis_file
    open_session(session_dir)
    monkeypatch.chdir(session_dir)
    v = new_view()
    view_set(v, "curGroup", "Averages")
    view_set(v, "newAnalysis", load_analysis_file(
        os.path.join(session_dir, "Averages", "corAnal", "corAnal.mat")))
    lv = matfile.loadmat(os.path.join(session_dir, "mrLastView.mat"), variable_names=["view"])
    view_set(v, "newROI", as_list(lv["view"].ROIs)[0])
    view_set(v, "currentROI", 1)
    yield v
    close_session()


def _load_left_flat(v):
    """load_anat of the example session's left Rad45 flat (Anatomy/*_left_WM_Flat_77_44_114_
    Rad45.hdr)."""
    anatomy = os.path.join(str(mlr.home_dir), "Anatomy")
    load_anat(v, _example_data.find_name(anatomy, "*_left_WM_Flat_77_44_114_Rad45.hdr"), anatomy)


@pytest.mark.session
def test_flat_roi_export_example_session(example, tmp_path):
    """The left flat map: the fixed export marks the flat pixels whose volume voxel is in the
    ROI (lV1, drawn on this flat); MATLAB's (fix_flat=False) writes zeros only."""
    v = example
    _load_left_flat(v)
    out = E.mlr_export_roi(v, [str(tmp_path / "flat.nii")])
    data, h = nifti.read_nifti(out[0])
    bins = 11
    assert data.shape == (361, 361, bins)
    n = int(data.sum())
    assert n > 1000 and set(np.unique(data)) == {0.0, 1.0}
    pix = np.ravel(h.pixdim)[1:4]
    assert np.all(np.abs(pix - 1) > 1e-6) and np.all(pix > 0.1)  # the estimated voxel size
    matlab = E.mlr_export_roi(v, [str(tmp_path / "flat_m.nii")], fix_flat=False)
    assert nifti.read_nifti(matlab[0])[0].sum() == 0


@pytest.mark.session
def test_export_images_one_image_per_depth_example_session(example, tmp_path):
    """Export Images on the left flat map, 'one image per depth' within the displayed range
    [0.4 0.5]: two images named by depth, the view's depth put back. MATLAB moves only the depth
    sliders, so its images are all the same (set_depth=False)."""
    v = example
    _load_left_flat(v)
    view_set(v, "corticalDepth", [0.4, 0.5])
    info = E.export_image_params_info(v)
    assert [e[0] for e in info][4] == "depthMode"
    params = {"tifFileName": str(tmp_path / "flat" / "image.tif"), "scanList": "[1]",
              "horizontalRange": np.array([[0.0, 1.0]]), "verticalRange": np.array([[0.0, 1.0]]),
              "depthMode": "one image per depth", "nRows": 1.0}
    E.export_images(v, params)
    assert sorted(os.listdir(tmp_path / "flat")) == ["im_01_0.400000.tif", "im_01_0.500000.tif",
                                                     "image.tif"]
    a, b = (T.read_tiff(str(tmp_path / "flat" / f"im_01_0.{k}00000.tif"))[0] for k in (4, 5))
    assert not np.array_equal(a, b)
    np.testing.assert_allclose(np.ravel(view_get(v, "corticalDepth")), [0.4, 0.5])
    E.mr_slice_export(v, None, [0.4, 0.5], str(tmp_path / "m" / "image.tif"), 1, [1],
                      set_depth=False, show=False)
    a, b = (T.read_tiff(str(tmp_path / "m" / f"im_01_0.{k}00000.tif"))[0] for k in (4, 5))
    assert np.array_equal(a, b)
    params["depthMode"] = "as displayed"
    E.export_images(v, params)
    assert "im_01_0.400000_0.500000.tif" in os.listdir(tmp_path / "flat")
