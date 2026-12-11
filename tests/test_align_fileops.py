"""Tests of align/fileops.py: loading the destination and source, Save Alignment (and to
files), the resampled saves, imports / exports of alignments, Set Base Coordinate Frame, Write
Tif, Quit and Preferences -- on synthetic NIfTI files written into tmp_path (and, read only, the
example subject's canonical volume and the example session's inplane header)."""

import os
import shutil
import struct

import numpy as np
import pytest

import _example_data       # (where the real example data are: tests/_example_data.py)
from mrpytools import mlab
from mrpytools.align import fileops, manual
from mrpytools.align.state import new_state
from mrpytools.core.viewget_analysis import MatlabError
from mrpytools.io import matfile, nifti
from mrpytools.io.matfile import MatStruct

# (the commands' mlr.warn messages: asserted through headless_ui.warnings)
pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


# ----------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------
def xf(diag, offset):
    m = np.diag([*diag, 1.0])
    m[:3, 3] = offset
    return m


def write_nii(path, shape, pix=(2.0, 2.0, 2.0), q=None, s=None, qcode=1, scode=1,
              dtype="float32", data=None, seed=0):
    """A NIfTI file (cbiWriteNifti; its header gets qform_code 1 for any qform, so a code 0 is
    patched in afterwards); returns the data written."""
    if data is None:
        data = np.random.default_rng(seed).random(shape) * 100 + 1
    pd = np.ones((8, 1))
    pd[1:4, 0] = pix
    if len(shape) > 3:
        pd[4, 0] = 1.5
    q = xf(pix, [-30, -40, -20]) if q is None else np.asarray(q, float)
    s = q.copy() if s is None else np.asarray(s, float)
    h = MatStruct(pixdim=pd, xyzt_units=10.0, qform44=q, qform_code=1.0, sform44=s,
                  sform_code=float(scode) if scode else 1.0)
    nifti.write_nifti(os.fspath(path), data, h, dtype)
    if not qcode or not scode or scode != 1:
        patch_header(path, qform_code=int(qcode), sform_code=int(scode))
    return data


def patch_header(path, **fields):
    """Set header fields the writers leave at their defaults (descrip, cal_max, ...)."""
    offsets = {"descrip": (148, "80s"), "aux_file": (228, "24s"), "cal_max": (124, "f"),
               "cal_min": (128, "f"), "intent_code": (68, "h"), "slice_duration": (132, "f"),
               "toffset": (136, "f"), "regular": (38, "c"), "db_name": (14, "18s"),
               "qform_code": (252, "h"), "sform_code": (254, "h")}
    hdr = nifti.nifti_paths(os.fspath(path))[1]
    with open(hdr, "r+b") as f:
        b = bytearray(f.read(348))
        for k, v in fields.items():
            off, fmt = offsets[k]
            struct.pack_into("<" + fmt, b, off, v.encode() if isinstance(v, str) else v)
        f.seek(0)
        f.write(b)


def header_bytes(path):
    single, hdr, _ = nifti.nifti_paths(os.fspath(path))
    with open(hdr, "rb") as f:
        return f.read(348) if single else f.read()


def file_bytes(path):
    with open(path, "rb") as f:
        return f.read()


@pytest.fixture
def state():
    s = new_state()
    s.refreshes = 0

    def hook(st):
        st.refreshes += 1
    s.refresh_hook = hook
    return s


@pytest.fixture
def pair(tmp_path, state, headless_ui):
    """A destination (canonical: qform = sform, code 1) and a source (sform shifted 2 mm) loaded."""
    vol = tmp_path / "vol.nii"
    inp = tmp_path / "inp.nii"
    write_nii(vol, (30, 32, 28), (2, 2, 2), xf((2, 2, 2), [-30, -32, -28]))
    qi = xf((3, 3, 4), [-25, -25, -20])
    si = qi.copy()
    si[0, 3] += 2
    write_nii(inp, (20, 20, 10), (3, 3, 4), qi, si, dtype="int16", seed=1)
    assert fileops.load_vol(state, vol)
    assert fileops.load_inplane(state, inp)
    headless_ui.calls.clear()
    return state, vol, inp


# ----------------------------------------------------------------------------------------------
# dialogs
# ----------------------------------------------------------------------------------------------
def test_path_dialogs_start_in_pwd_when_needed(tmp_path, monkeypatch, headless_ui):
    monkeypatch.chdir(tmp_path)
    assert fileops.get_path_str_dialog("/no/such/dir", "T", fileops.NIFTI_FILTER) is None
    (call,) = headless_ui.calls_to("get_file")
    assert call.kwargs["start_path"] == str(tmp_path) and call.args == ("T",)
    monkeypatch.setattr(headless_ui, "get_file", lambda *a, **k: str(tmp_path / "x.nii"))
    assert fileops.get_path_str_dialog(tmp_path, "T", multiselect=True) == [str(tmp_path /
                                                                              "x.nii")]
    assert fileops.put_path_str_dialog(None, "P") is None


def test_load_vol_asks_in_the_volume_directory(tmp_path, state, headless_ui, monkeypatch):
    from mrpytools.core import prefs
    monkeypatch.chdir(tmp_path)
    assert fileops.load_vol(state) is False
    assert headless_ui.calls_to("get_file")[0].kwargs["start_path"] == str(tmp_path)
    (tmp_path / "vols").mkdir()
    prefs.set_pref("volumeDirectory", str(tmp_path / "vols"))
    fileops.load_vol(state)
    call = headless_ui.calls_to("get_file")[1]
    assert call.args == ("Choose vAnatomy file",)
    assert call.kwargs["start_path"] == str(tmp_path / "vols")
    assert call.kwargs["filterspec"] == fileops.NIFTI_FILTER


# ----------------------------------------------------------------------------------------------
# Load Destination
# ----------------------------------------------------------------------------------------------
def test_load_vol_makes_a_base_and_sets_everything(tmp_path, state, headless_ui):
    q = xf((2, 2, 3), [-30, -32, -28])
    s = q.copy()
    s[0, 3] = -29
    data = write_nii(tmp_path / "v.nii", (30, 32, 20), (2, 2, 3), q, s)
    state.coords = [40, 5, 60]
    assert fileops.load_vol(state, tmp_path / "v.nii")
    assert headless_ui.warnings == []                        # not canonical: no warning
    assert state.volume_path == str(tmp_path / "v.nii")
    np.testing.assert_allclose(state.volume, data, rtol=1e-6)
    assert state.vol_size == (30, 32, 20) and state.coords == [30, 5, 20]
    np.testing.assert_array_equal(state.volume_voxel_size, [2, 2, 3])
    np.testing.assert_allclose(state.volume_permutation, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(state.volume_clip, fileops._clip_range(state.volume))
    assert state.vol_base.name == "v.nii"                    # isbase's getLastDir
    assert state.vol_base.vol2mag is None and state.vol_base.vol2tal is None
    assert "range" in state.vol_base and "clip" in state.vol_base
    assert np.array_equal(state.xform, np.eye(4))            # no source yet
    assert state.gui.title == "mrAlign: (none) -> v.nii"
    assert state.gui.orientation == "sagittal" and state.slice_orientation == 1
    assert state.gui.slice_max == 30
    m = state.gui.menu_enabled
    assert m["setTalXform"] and m["setBaseCoordinateFrameMenuItem"]
    assert not m["exportTal2Session"]
    assert state.refreshes == 2                              # sagittal callback + its own


def test_load_vol_canonical_and_talairach_warnings(tmp_path, state, headless_ui):
    q = xf((2, 2, 2), [-30, -32, -28])
    write_nii(tmp_path / "c.nii", (10, 12, 8), (2, 2, 2), q, q + 1e-7 * (np.eye(4) - np.eye(4)))
    fileops.load_vol(state, tmp_path / "c.nii")
    assert headless_ui.warnings == [fileops.CANONICAL_WARNING]
    np.testing.assert_array_equal(state.vol_base.vol2mag, nifti.read_header(
        tmp_path / "c.nii").qform44)
    assert "treating it  as" in fileops.CANONICAL_WARNING   # (MATLAB's two blanks)
    # sform_code 3, sform = qform: both warnings, vol2tal / vol2mag, Export Talairach enabled
    write_nii(tmp_path / "t.nii", (10, 12, 8), (2, 2, 2), q, q, scode=3)
    headless_ui.calls.clear()
    fileops.load_vol(state, tmp_path / "t.nii")
    assert headless_ui.warnings == [fileops.CANONICAL_WARNING, fileops.TALAIRACH_WARNING]
    assert state.gui.menu_enabled["exportTal2Session"]
    np.testing.assert_array_equal(state.vol_base.vol2tal, q)
    # sform_code 0: the two code warnings, no canonical one
    write_nii(tmp_path / "z.nii", (10, 12, 8), (2, 2, 2), q, q, qcode=0, scode=0)
    headless_ui.calls.clear()
    fileops.load_vol(state, tmp_path / "z.nii")
    assert headless_ui.warnings == [
        "(mrAlignGUI) No alignment information in the volume header.",
        "(mrAlignGUI) No base coordinate frame (i.e. sform_code = 0) in the volume header. "
        "Usually this is because the volume is straight off the magnet and has never had its "
        "base coordinate frame set. If this is a canonical base volume which you wish to align "
        "inplanes to, you should Set Base Coordinate Frame from the File menu."]


def test_load_vol_reads_the_base_mat(tmp_path, state, headless_ui):
    q = xf((2, 2, 2), [-30, -32, -28])
    write_nii(tmp_path / "v.nii", (10, 12, 8), (2, 2, 2), q, q)
    tal = np.eye(4) * 2
    base = MatStruct(name="other.nii", data=None, hdr=None, permutationMatrix=np.eye(3),
                     vol2tal=tal, vol2mag=q, talInfo=None, extraField=1.0)
    matfile.savemat(tmp_path / "v.mat", {"base": base})
    fileops.load_vol(state, tmp_path / "v.nii")
    assert headless_ui.warnings == []                        # a .mat: no canonical check
    assert state.vol_base.name == "other.nii" and "extraField" not in state.vol_base
    np.testing.assert_array_equal(state.vol_base.vol2tal, tal)
    assert state.gui.menu_enabled["exportTal2Session"]


def test_load_vol_mat_without_base_is_no_mat(tmp_path, state, headless_ui):
    q = xf((2, 2, 2), [-30, -32, -28])
    write_nii(tmp_path / "v.nii", (10, 12, 8), (2, 2, 2), q, q)
    matfile.savemat(tmp_path / "v.mat", {"params": MatStruct(x=1.0)})   # (MATLAB fails here)
    assert fileops.load_vol(state, tmp_path / "v.nii")
    assert headless_ui.warnings == [fileops.CANONICAL_WARNING]
    assert state.vol_base.name == "v.nii"


def test_load_vol_rank_warnings(tmp_path, state, headless_ui):
    """A singular sform: MATLAB's getPermutationMatrix warns 'Matrix is singular to working
    precision.' in the command window at each of mrAlignLoadVol's two calls and goes on with the
    identity permutation (mralignfile_check, case volSing)."""
    q = xf((2, 2, 2), [-30, -32, -28])
    s = q.copy()
    s[2, :3] = 0                                             # a corrupt sform
    write_nii(tmp_path / "v.nii", (10, 12, 8), (2, 2, 2), q, s)
    assert fileops.load_vol(state, tmp_path / "v.nii")
    assert headless_ui.warnings == [
        "(mrAlignGUI) Volume sform is not full rank (This is probably a corrupted file"]
    assert [m for m in headless_ui.messages if "singular" in m] == \
        ["Warning: Matrix is singular to working precision."] * 2
    np.testing.assert_array_equal(state.volume_permutation, np.eye(3))
    np.testing.assert_array_equal(state.vol_base.permutationMatrix, np.eye(3))


def test_load_vol_refuses_a_single_slice(tmp_path, state, headless_ui):
    write_nii(tmp_path / "v.nii", (10, 12, 1), (2, 2, 2))
    assert fileops.load_vol(state, tmp_path / "v.nii") is False
    assert headless_ui.warnings == ["(mrAlignGUI) Single-slice images are not supported"]
    assert state.volume is None and state.volume_path is None


def test_load_vol_4d_frame_dialog(tmp_path, state, headless_ui, monkeypatch):
    data = write_nii(tmp_path / "v4.nii", (8, 9, 7, 5), (2, 2, 2))
    data[1, 1, 1, 2] = np.nan
    write_nii(tmp_path / "v4.nii", (8, 9, 7, 5), (2, 2, 2), data=data)
    fileops.load_vol(state, tmp_path / "v4.nii")             # headless: 0, the mean
    (call,) = headless_ui.calls_to("params_dialog")
    assert call.args[0] == "Choose which frame of 4D file. 0 for mean"
    np.testing.assert_allclose(state.volume, mlab.nanmean(data.astype(np.float32), axis=3),
                               rtol=1e-6)
    assert state.vol_size == (8, 9, 7)
    assert state.vol_base.data.shape == (8, 9, 7, 5)         # (MATLAB keeps the 4-D data)
    monkeypatch.setattr(headless_ui, "params_dialog", lambda *a, **k: {"frameNum": 3})
    fileops.load_vol(state, tmp_path / "v4.nii")
    np.testing.assert_allclose(state.volume, data[:, :, :, 2].astype(np.float32), rtol=1e-6)


@pytest.mark.parametrize("matlab", [False, True])
def test_cancelled_4d_dialog_changes_nothing(tmp_path, state, headless_ui, monkeypatch, matlab):
    write_nii(tmp_path / "v.nii", (10, 12, 8), (2, 2, 2))
    fileops.load_vol(state, tmp_path / "v.nii")
    hdr_before = state.volume_hdr
    write_nii(tmp_path / "v4.nii", (8, 9, 7, 5), (2, 2, 2), scode=3)
    monkeypatch.setattr(headless_ui, "params_dialog", lambda *a, **k: None)
    assert fileops.load_vol(state, tmp_path / "v4.nii", matlab=matlab) is False
    assert state.volume_hdr is hdr_before
    if matlab:          # MATLAB's half-loaded state: the new path and base, the old header
        assert state.volume_path == str(tmp_path / "v4.nii")
        assert state.vol_base.name == "v4.nii"
        assert state.gui.menu_enabled["exportTal2Session"]
    else:
        assert state.volume_path == str(tmp_path / "v.nii")
        assert state.vol_base.name == "v.nii"
        assert not state.gui.menu_enabled["exportTal2Session"]


def test_load_vol_initial_xform_and_corrected_volumes(pair, headless_ui):
    state, vol, inp = pair
    vh, ih = nifti.read_header(vol), nifti.read_header(inp)
    np.testing.assert_allclose(state.xform, np.linalg.solve(vh.sform44, ih.sform44))
    state.corrected_volume = np.ones(3)
    state.corrected_inplanes = np.ones(3)
    fileops.load_vol(state, vol, matlab=True)
    assert state.corrected_volume is not None                # MATLAB keeps them
    fileops.load_vol(state, vol)
    assert state.corrected_volume is None and state.corrected_inplanes is None
    # qforms when the source has no sform
    write_nii(inp, (20, 20, 10), (3, 3, 4), xf((3, 3, 4), [-25, -25, -20]), scode=0)
    fileops.load_inplane(state, inp)
    fileops.load_vol(state, vol)
    np.testing.assert_allclose(state.xform, np.linalg.solve(vh.qform44,
                                                            nifti.read_header(inp).qform44))


# ----------------------------------------------------------------------------------------------
# Load Source
# ----------------------------------------------------------------------------------------------
def test_load_inplane(pair, headless_ui):
    state, vol, inp = pair
    assert state.inplane_size == (20, 20, 10)
    np.testing.assert_array_equal(state.inplane_voxel_size, [3, 3, 4])
    np.testing.assert_allclose(state.inplanes_clip, fileops._clip_range(state.inplanes))
    assert state.inplane_base.name == "inp.nii"
    assert state.inplane_base.vol2mag is None and state.inplane_base.vol2tal is None
    assert np.array_equal(state.xform_ic_correction, state.xform)
    assert state.gui.menu_enabled["loadSourceAsDestination"]
    assert state.gui.title == "mrAlign: inp.nii -> vol.nii"


def test_load_inplane_warnings_and_initial_xform(tmp_path, state, headless_ui):
    write_nii(tmp_path / "i.nii", (10, 10, 6), (3, 3, 4), qcode=0, scode=0)
    fileops.load_inplane(state, tmp_path / "i.nii")
    assert headless_ui.warnings == [
        "(mrAlignGUI) No scanner alignment information in the inplane header.",
        "(mrAlignGUI) No base coordinate frame (i.e. sform_code = 0) in the inplane header. "
        "Usually this is because this inplane has not yet been aligned.",
        "(mrAlignGUI) Initializing transformation to identity."]
    write_nii(tmp_path / "v.nii", (10, 12, 8), (2, 2, 2))
    fileops.load_vol(state, tmp_path / "v.nii")
    write_nii(tmp_path / "i.nii", (10, 10, 6), (3, 3, 4), scode=0)
    headless_ui.calls.clear()
    state.crop = np.ones((2, 3))
    state.corrected_volume = np.ones(2)
    fileops.load_inplane(state, tmp_path / "i.nii")
    assert headless_ui.warnings[-1] == "(mrAlignGUI) Initializing transformation from qforms."
    assert state.crop is None and state.corrected_volume is None
    write_nii(tmp_path / "i.nii", (10, 10, 6), (3, 3, 4), qcode=0, scode=0)
    headless_ui.calls.clear()
    fileops.load_inplane(state, tmp_path / "i.nii")
    assert headless_ui.warnings[-1] == "(mrAlignGUI) Initializing transformation to identity."


def test_load_inplane_single_slice_and_mat_files(tmp_path, state, headless_ui):
    write_nii(tmp_path / "s.nii", (10, 10, 1), (3, 3, 4))
    assert fileops.load_inplane(state, tmp_path / "s.nii") is False
    assert headless_ui.warnings == ["(mrAlignGUI) Single-slice images are not supported"]
    assert state.inplane_path is None
    write_nii(tmp_path / "i.nii", (10, 10, 6), (3, 3, 4))
    matfile.savemat(tmp_path / "i.mat", {"params": MatStruct(x=1.0)})
    fileops.load_inplane(state, tmp_path / "i.nii")
    assert state.inplane_base.name == "i.nii"                # a .mat without base: made here
    base = MatStruct(name="i.nii", data=None, hdr=None, permutationMatrix=np.eye(3),
                     vol2mag=np.eye(4), vol2tal=None, talInfo=None)
    matfile.savemat(tmp_path / "i.mat", {"base": base})
    fileops.load_inplane(state, tmp_path / "i.nii")
    np.testing.assert_array_equal(state.inplane_base.vol2mag, np.eye(4))


@pytest.mark.parametrize("matlab", [False, True])
def test_cancelled_4d_source_changes_nothing(pair, monkeypatch, headless_ui, matlab):
    state, vol, inp = pair
    d = os.path.dirname(inp)
    write_nii(os.path.join(d, "i4.nii"), (8, 8, 6, 3), (3, 3, 4))
    monkeypatch.setattr(headless_ui, "params_dialog", lambda *a, **k: None)
    hdr = state.inplane_hdr
    fileops.load_inplane(state, os.path.join(d, "i4.nii"), matlab=matlab)
    assert state.inplane_hdr is hdr
    assert state.inplane_path == (os.path.join(d, "i4.nii") if matlab else str(inp))


def test_reload_source_as_destination(pair, headless_ui):
    state, vol, inp = pair
    assert fileops.load_source_as_destination(state)
    assert state.volume_path == str(inp) and state.vol_size == (20, 20, 10)
    np.testing.assert_allclose(state.xform, np.eye(4), atol=1e-12)
    s2 = new_state()
    assert fileops.load_source_as_destination(s2) is False


# ----------------------------------------------------------------------------------------------
# Save Alignment
# ----------------------------------------------------------------------------------------------
def test_save_align_changes_only_the_sform_bytes(pair, headless_ui):
    state, vol, inp = pair
    patch_header(inp, descrip="my scan", cal_max=9.5, cal_min=1.5, intent_code=2,
                 slice_duration=0.07, toffset=3.0, regular="r", db_name="db")
    before = file_bytes(inp)
    h0 = nifti.read_header(inp)
    assert h0.scl_slope != 1                                  # (an int16 file: scaled)
    manual.trans_x(state, "1.5")
    manual.rot_z(state, "4")
    want = state.volume_hdr.sform44 @ state.gui_xform @ state.xform
    assert fileops.save_align(state) == os.path.realpath(inp)
    after = file_bytes(inp)
    assert len(after) == len(before)
    changed = [i for i in range(len(before)) if before[i] != after[i]]
    assert changed and all(254 <= i < 256 or 280 <= i < 328 for i in changed)
    h = nifti.read_header(inp)
    np.testing.assert_allclose(h.sform44, want.astype(np.float32), rtol=0, atol=1e-5)
    assert h.sform_code == 1 and h.scl_slope == h0.scl_slope and h.descrip == h0.descrip
    # in memory: MATLAB's cbiSetNiftiSform + the volume's code
    np.testing.assert_allclose(state.inplane_hdr.sform44, want)
    assert headless_ui.messages == ["(mrAlign) Saving alignment to file..."]
    # the base .mat beside it, with the destination's vol2mag (the canonical volume's qform)
    base = matfile.loadmat(os.path.join(os.path.dirname(inp), "inp.mat"))["base"]
    assert base.name == "inp.nii" and base.data is None and base.hdr is None
    np.testing.assert_array_equal(base.vol2mag, state.vol_base.vol2mag)
    assert base.vol2tal is None


@pytest.mark.parametrize("vol_code,written", [(0, 1), (1, 1), (2, 2), (3, 3)])
def test_save_align_sform_code(tmp_path, state, headless_ui, vol_code, written):
    """The code written: MATLAB's effective one. (Codes other than 1 and 3 are refused by
    default since 2026-12-05 -- test_save_align_refuses_a_destination_frame_mrloadret_ignores --:
    they are written here as MATLAB writes them, matlab=True.)"""
    q = xf((2, 2, 2), [-30, -32, -28])
    write_nii(tmp_path / "v.nii", (10, 12, 8), (2, 2, 2), q, q, scode=vol_code)
    write_nii(tmp_path / "i.nii", (10, 10, 6), (3, 3, 4))
    fileops.load_vol(state, tmp_path / "v.nii")
    fileops.load_inplane(state, tmp_path / "i.nii")
    fileops.save_align(state, matlab=vol_code not in (1, 3))
    assert nifti.read_header(tmp_path / "i.nii").sform_code == written
    assert state.inplane_hdr.sform_code == vol_code          # (MATLAB's memory)


def test_save_align_matlab_rebuilds_the_header(pair, headless_ui):
    state, vol, inp = pair
    patch_header(inp, descrip="my scan", cal_max=9.5)
    h0 = nifti.read_header(inp)
    fileops.save_align(state, matlab=True)
    h = nifti.read_header(inp)
    assert h.scl_slope == 1 and h0.scl_slope != 1            # MATLAB's data error
    assert h.descrip.strip("\x00") == "" and h.cal_max == 0
    assert h.datatype == h0.datatype and h.vox_offset == h0.vox_offset
    np.testing.assert_array_equal(h.pixdim, h0.pixdim)
    np.testing.assert_allclose(h.sform44, (state.volume_hdr.sform44 @ state.xform)
                               .astype(np.float32), atol=1e-5)


def test_save_align_pair_files(tmp_path, state, headless_ui):
    q = xf((2, 2, 2), [-30, -32, -28])
    write_nii(tmp_path / "v.nii", (10, 12, 8), (2, 2, 2), q, q)
    write_nii(tmp_path / "i.img", (10, 10, 6), (3, 3, 4))
    with open(tmp_path / "i.hdr", "ab") as f:                # an extension after the header
        f.write(b"EXTN")
    fileops.load_vol(state, tmp_path / "v.nii")
    fileops.load_inplane(state, tmp_path / "i.img")
    img_before = file_bytes(tmp_path / "i.img")
    fileops.save_align(state)
    assert file_bytes(tmp_path / "i.hdr")[348:] == b"EXTN"
    assert file_bytes(tmp_path / "i.img") == img_before
    assert [p for p in os.listdir(tmp_path) if p.startswith(".mrpy")] == []
    fileops.save_align(state, matlab=True)
    assert len(file_bytes(tmp_path / "i.hdr")) == 348        # MATLAB's fopen 'w'
    assert (tmp_path / "i.mat").is_file()


def test_save_align_refusals(pair, tmp_path, headless_ui):
    state, vol, inp = pair
    s2 = new_state()
    assert fileops.save_align(s2) is None
    assert headless_ui.warnings == [
        "(mrAlign) You have not yet loaded an inplane - no alignement to save"]
    s2.inplane_hdr = state.inplane_hdr
    assert fileops.save_align(s2) is None                     # no destination (MATLAB fails)
    before = file_bytes(inp)
    state.read_only = True
    assert fileops.save_align(state) is None
    assert headless_ui.warnings[-1].startswith("(mrAlign) Read-only: Save Alignment")
    state.read_only = False
    write_nii(inp, (20, 20, 12), (3, 3, 4))                   # the file changed since loading
    before = file_bytes(inp)
    assert fileops.save_align(state) is None
    assert file_bytes(inp) == before
    assert "no longer has the dimensions" in headless_ui.warnings[-1]


def test_save_align_path_with_blanks(tmp_path, state, headless_ui):
    d = tmp_path / "my data"
    d.mkdir()
    write_nii(d / "v.nii", (10, 12, 8), (2, 2, 2))
    write_nii(d / "i n.nii", (10, 10, 6), (3, 3, 4))
    fileops.load_vol(state, d / "v.nii")
    fileops.load_inplane(state, d / "i n.nii")
    fileops.save_align(state)                                 # (MATLAB's eval('save ...') fails)
    assert (d / "i n.mat").is_file()


def test_base_mat_name_follows_base_name_with_matlab(tmp_path, pair, headless_ui):
    state, vol, inp = pair
    state.inplane_base.name = "renamed.nii"
    fileops.save_align(state)
    assert os.path.isfile(os.path.join(os.path.dirname(inp), "inp.mat"))
    fileops.save_align(state, matlab=True)
    assert os.path.isfile(os.path.join(os.path.dirname(inp), "renamed.mat"))


def test_save_align_to_files(pair, tmp_path, headless_ui, monkeypatch):
    state, vol, inp = pair
    a, b = tmp_path / "a.nii", tmp_path / "b.img"
    write_nii(a, (6, 6, 4), (1, 1, 1))
    write_nii(b, (6, 6, 4), (1, 1, 1), scode=0)
    want = state.volume_hdr.sform44 @ state.gui_xform @ state.xform
    assert fileops.save_align_to_file(state) == []            # Cancel: MATLAB's loop over [],
    assert headless_ui.warnings[-1] == "File  not found."      # ['File ',[],' not found.']
    assert headless_ui.calls_to("get_file")[0].kwargs["multi_select"] is True
    monkeypatch.setattr(headless_ui, "get_file", lambda *a_, **k: [str(a), str(b),
                                                                    str(tmp_path / "c.nii")])
    out = fileops.save_align_to_file(state)
    assert len(out) == 2
    assert headless_ui.warnings[-1] == f"File {tmp_path / 'c.nii'} not found."
    for p in (a, b):
        h = nifti.read_header(p)
        np.testing.assert_allclose(h.sform44, want.astype(np.float32), atol=1e-5)
        assert h.sform_code == 1
    fileops.save_align_to_file(state, [str(a)], matlab=True)
    assert nifti.read_header(a).sform_code == 1


# ----------------------------------------------------------------------------------------------
# resampled saves
# ----------------------------------------------------------------------------------------------
def test_save_resampled_source(pair, tmp_path, headless_ui, monkeypatch):
    from mrpytools.align.numerics import interp_volume
    state, vol, inp = pair
    monkeypatch.chdir(tmp_path)
    manual.trans_y(state, "1")
    out = tmp_path / "rs.nii"
    assert fileops.save_aligned_source(state, out) == str(out)
    data, h = nifti.read_nifti(out)
    src, _ = nifti.read_nifti(inp)
    want = interp_volume(src, np.linalg.inv(state.gui_xform @ state.xform), (30, 32, 28))
    assert data.shape == (30, 32, 28)
    ok = ~np.isnan(want)
    assert ok.any()
    np.testing.assert_allclose(data[ok], want[ok], atol=2 * h.scl_slope)   # (int16, scaled)
    assert np.all(data[~ok] == 0)                                # NaN -> 0 in an int16 file
    vh = state.volume_hdr
    np.testing.assert_allclose(h.qform44, vh.qform44, atol=1e-5)
    np.testing.assert_allclose(h.sform44, vh.sform44, atol=1e-5)
    np.testing.assert_allclose(np.ravel(h.pixdim)[1:4], [2, 2, 2])
    assert h.datatype == 4                                        # the source's type
    assert not (tmp_path / "inp.mat").exists()                    # no base .mat in pwd
    fileops.save_aligned_source(state, tmp_path / "rs2.nii", matlab=True)
    assert (tmp_path / "inp.mat").exists()                        # MATLAB's, in pwd


def test_save_resampled_source_4d(tmp_path, state, headless_ui):
    q = xf((2, 2, 2), [-10, -10, -10])
    write_nii(tmp_path / "v.nii", (12, 12, 10), (2, 2, 2), q, q)
    src = write_nii(tmp_path / "i4.nii", (8, 8, 6, 3), (3, 3, 4), xf((3, 3, 4), [-9, -9, -8]))
    fileops.load_vol(state, tmp_path / "v.nii")
    fileops.load_inplane(state, tmp_path / "i4.nii")              # (the mean, headless)
    fileops.save_aligned_source(state, tmp_path / "r4.nii")
    data, h = nifti.read_nifti(tmp_path / "r4.nii")
    from mrpytools.align.numerics import interp_volume
    assert data.shape == (12, 12, 10, 3)
    w = interp_volume(src[..., 1].astype(np.float32), np.linalg.inv(state.xform), (12, 12, 10))
    ok = ~np.isnan(w)
    np.testing.assert_allclose(data[..., 1][ok], w[ok], rtol=1e-5)
    assert [c.args[0] for c in headless_ui.calls_to("progress")][-1] == "Computing alignment..."


def test_save_resampled_source_refusals(state, headless_ui):
    with pytest.raises(MatlabError, match="saveAlignedSource: Must load source"):
        fileops.save_aligned_source(state)


def test_save_resampled_source_cancel(pair, headless_ui):
    state, vol, inp = pair
    assert fileops.save_aligned_source(state) is None
    assert headless_ui.warnings == ["(mrAlignGUI) saveAlignedSource aborted"]
    assert headless_ui.calls_to("put_file")[0].args == ("Specify a nifti filename",)


def test_save_resampled_destination(pair, tmp_path, headless_ui, monkeypatch):
    from mrpytools.align.numerics import interp_volume
    state, vol, inp = pair
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "rd.nii"
    fileops.save_resampled_destination(state, out)
    data, h = nifti.read_nifti(out)
    out_vox = np.array([2.0, 2.0, 4.0])                          # vol x, y and the slices'
    vox = np.diag([*(out_vox / [3, 3, 4]), 1.0])
    x = state.gui_xform @ state.xform @ vox
    size = [int(v) for v in mlab.mround(np.array([20 * 3, 20 * 3]) / out_vox[:2])] + [10]
    assert data.shape == tuple(size) == (30, 30, 10)
    want = interp_volume(state.volume, x, size)
    ok = ~np.isnan(want)
    np.testing.assert_allclose(data[ok], want[ok], rtol=1e-6)
    np.testing.assert_allclose(h.qform44, state.volume_hdr.qform44 @ x, atol=1e-4)
    np.testing.assert_allclose(h.sform44, state.volume_hdr.qform44 @ x, atol=1e-4)
    np.testing.assert_allclose(np.ravel(h.pixdim)[1:4], out_vox)
    assert h.datatype == 16 and h.sform_code == 1 and h.qform_code == 1
    assert not (tmp_path / "inp.mat").exists()


# ----------------------------------------------------------------------------------------------
# imports and exports
# ----------------------------------------------------------------------------------------------
def test_import_align(pair, tmp_path, headless_ui):
    state, vol, inp = pair
    x = xf((1.1, 0.9, 1.0), [1, 2, 3])
    matfile.savemat(tmp_path / "a.mat", {"xform": x, "mrAlignVersion": 4.7})
    manual.rot_x(state, "5")
    fileops.import_align(state, tmp_path / "a.mat")
    np.testing.assert_array_equal(state.xform, x)
    assert state.gui.rot == ["0", "0", "0"] and headless_ui.warnings == []
    for version in (4.5, "4.7", None):
        d = {"xform": x} if version is None else {"xform": x, "mrAlignVersion": version}
        matfile.savemat(tmp_path / "a.mat", d)
        headless_ui.calls.clear()
        fileops.import_align(state, tmp_path / "a.mat")
        assert headless_ui.warnings == [
            '(mrAlignGUI) This alignment file appears to correspond to an older version of '
            'mrAlign. You may need to use "Import" from the "File" menu.']
    matfile.savemat(tmp_path / "b.mat", {"mrAlignVersion": 4.7})
    with pytest.raises(MatlabError, match="Invalid alignment file."):
        fileops.import_align(state, tmp_path / "b.mat")
    assert fileops.import_align(state) is None                     # Cancel
    assert fileops.import_align(state, tmp_path / "missing.mat") is None


@pytest.mark.parametrize("matlab", [False, True])
def test_compose_alignment(pair, tmp_path, headless_ui, matlab):
    state, vol, inp = pair
    x1 = xf((1.1, 0.9, 1.0), [1, 2, 3])
    x2 = xf((2.0, 1.0, 0.5), [0, -1, 4])
    matfile.savemat(tmp_path / "1.mat", {"xform": x1, "mrAlignVersion": 4.7})
    matfile.savemat(tmp_path / "2.mat", {"xform": x2, "mrAlignVersion": 4.7})
    fileops.compose_alignment(state, (tmp_path / "1.mat", tmp_path / "2.mat"), matlab=matlab)
    np.testing.assert_allclose(state.xform, x2 @ x1)
    matfile.savemat(tmp_path / "3.mat", {"other": 1.0})
    if matlab:          # MATLAB: the first file's xform is still there -- x1 * x1
        fileops.compose_alignment(state, (tmp_path / "1.mat", tmp_path / "3.mat"), matlab=True)
        np.testing.assert_allclose(state.xform, x1 @ x1)
    else:
        with pytest.raises(MatlabError, match="Invalid alignment file."):
            fileops.compose_alignment(state, (tmp_path / "1.mat", tmp_path / "3.mat"))


def test_compose_cancel_at_the_second_file(pair, tmp_path, headless_ui, monkeypatch):
    state, vol, inp = pair
    matfile.savemat(tmp_path / "1.mat", {"xform": np.eye(4), "mrAlignVersion": 4.7})
    x = state.xform.copy()
    assert fileops.compose_alignment(state, (tmp_path / "1.mat", None)) is None
    titles = [c.args[0] for c in headless_ui.calls_to("get_file")]
    assert titles == ["Choose second alignment file"]
    np.testing.assert_array_equal(state.xform, x)


def matlab_import_old(rot, trans, scale_fac, vol_size):
    """importOldAlignMenuItem_Callback, statement by statement."""
    S1 = np.eye(4)
    S1[:3, :3] = np.diag(scale_fac[0])
    S2 = np.eye(4)
    S2[:3, :3] = np.diag(scale_fac[1])
    Mi = np.eye(4)
    Mi[:3, :3] = rot
    Mi[:3, 3] = np.ravel(trans)
    x = S2 @ Mi @ np.linalg.inv(S1)
    x = np.vstack([x[2], x[0], x[1], x[3]])
    x[1] = -x[1]
    x[1, 3] += vol_size[1]
    x[2] = -x[2]
    x[2, 3] += vol_size[2]
    shift = np.eye(4)
    shift[:3, 3] = -1
    return np.linalg.inv(shift) @ x


def test_import_old_align(pair, tmp_path, headless_ui):
    state, vol, inp = pair
    rot = np.array([[0.9, 0.1, 0], [-0.1, 0.95, 0.05], [0.02, 0, 1.0]])
    trans = np.array([[3.0, -2.0, 1.0]])
    sf = np.array([[1 / 3, 1 / 3, 1 / 4], [0.5, 0.5, 0.5]])
    matfile.savemat(tmp_path / "old.mat", {"rot": rot, "trans": trans, "scaleFac": sf})
    fileops.import_old_align(state, tmp_path / "old.mat")
    np.testing.assert_allclose(state.xform, matlab_import_old(rot, trans, sf, state.vol_size),
                               atol=1e-12)
    matfile.savemat(tmp_path / "bad.mat", {"rot": rot})
    with pytest.raises(MatlabError, match="Invalid alignment file."):     # (MATLAB: myErrorDlg)
        fileops.import_old_align(state, tmp_path / "bad.mat")


def test_export_old_align_and_its_round_trip(pair, tmp_path, headless_ui):
    state, vol, inp = pair
    manual.rot_y(state, "7")
    m = state.gui_xform @ state.xform
    fileops.export_old_align(state, tmp_path / "old")
    c = matfile.loadmat(tmp_path / "old.mat")
    assert sorted(c) == ["mrAlignVersion", "rot", "scaleFac", "trans"]
    assert c["mrAlignVersion"] == "exported from mrAlign 4.7"
    np.testing.assert_allclose(c["scaleFac"], [[1 / 3, 1 / 3, 1 / 4], [0.5, 0.5, 0.5]])
    fileops.import_old_align(state, tmp_path / "old.mat")
    # MATLAB's two conversions are not inverses: import(export(M)) = inv(S) * M * S
    shift = np.eye(4)
    shift[:3, 3] = -1
    np.testing.assert_allclose(state.xform, np.linalg.inv(shift) @ m @ shift, atol=1e-10)


def test_import_from_flirt(pair, tmp_path, headless_ui):
    state, vol, inp = pair
    f = tmp_path / "flirt.mat"
    f.write_text("1  0  0  4  \n0  1  0  -6  \n0  0  1  2  \n0  0  0  1  \n")
    fileops.import_align_from_flirt(state, f)
    np.testing.assert_allclose(state.xform, xf((1, 1, 1), [2, -3, 1]))
    f.write_text("1,0,0,4\n0,1,0,-6\n0,0,1,2\n")
    headless_ui.calls.clear()
    assert fileops.import_align_from_flirt(state, f) is None
    assert headless_ui.warnings == [
        "(mrAlignGUI) Invalid transformation matrix in FLIRT alignment file."]
    f.write_text("hello world\n")
    headless_ui.calls.clear()
    assert fileops.import_align_from_flirt(state, f) is None
    assert headless_ui.warnings == ["(mrAlignGUI) Invalid FLIRT alignment file."]
    s2 = new_state()
    assert fileops.import_align_from_flirt(s2, f) is None
    assert headless_ui.warnings[-1] == ("(mrAlignGUI) You must load source and destination "
                                        "volumes before importing an alignment")


def test_export_align(pair, tmp_path, headless_ui):
    state, vol, inp = pair
    manual.trans_z(state, "2")
    out = fileops.export_align(state, tmp_path / "x")
    assert out == str(tmp_path / "x.mat")
    c = matfile.loadmat(out)
    assert sorted(c) == ["mrAlignVersion", "xform"] and c["mrAlignVersion"] == 4.7
    np.testing.assert_allclose(c["xform"], state.gui_xform @ state.xform)
    assert fileops.export_align(state) is None
    assert headless_ui.calls_to("put_file")[0].args == ("Specify alignment file",)
    state.read_only = True
    assert fileops.export_align(state, tmp_path / "y.mat") is None
    assert not (tmp_path / "y.mat").exists()


# ----------------------------------------------------------------------------------------------
# Set Base Coordinate Frame, Write Tif, Quit, Preferences
# ----------------------------------------------------------------------------------------------
def test_set_base_coordinate_frame(tmp_path, state, headless_ui):
    q = xf((2, 2, 2), [-30, -32, -28])
    s = q.copy()
    s[1, 3] = 5
    write_nii(tmp_path / "v.nii", (10, 12, 8), (2, 2, 2), q, s, scode=0, dtype="int16")
    patch_header(tmp_path / "v.nii", descrip="canonical")
    before = file_bytes(tmp_path / "v.nii")
    fileops.load_vol(state, tmp_path / "v.nii")
    assert fileops.set_base_coordinate_frame(state) == str(tmp_path / "v.mat")
    after = file_bytes(tmp_path / "v.nii")
    changed = [i for i in range(len(before)) if before[i] != after[i]]
    assert all(254 <= i < 256 or 280 <= i < 328 for i in changed)
    h = nifti.read_header(tmp_path / "v.nii")
    np.testing.assert_allclose(h.sform44, h.qform44, atol=1e-5)
    assert h.sform_code == 1
    base = matfile.loadmat(tmp_path / "v.mat")["base"]
    np.testing.assert_allclose(base.vol2mag, state.volume_hdr.qform44)
    assert base.data is None and base.name == "v.nii"
    assert headless_ui.messages[-2:] == [
        "(mrAlignGUI) Setting sform_code=1 and sform equal to qform and saving in nifti header",
        "(mrAlignGUI) Saving v.mat file"]
    assert state.volume_hdr.sform_code == 1                   # cbiSetNiftiSform: 0 -> 1


def test_set_base_coordinate_frame_talairach_and_matlab(tmp_path, state, headless_ui):
    q = xf((2, 2, 2), [-30, -32, -28])
    t = q.copy()
    t[0, 3] = 3
    write_nii(tmp_path / "t.nii", (10, 12, 8), (2, 2, 2), q, t, scode=3)
    before = file_bytes(tmp_path / "t.nii")
    fileops.load_vol(state, tmp_path / "t.nii")
    fileops.set_base_coordinate_frame(state)
    assert file_bytes(tmp_path / "t.nii") == before            # sform_code 3: no header write
    base = matfile.loadmat(tmp_path / "t.mat")["base"]
    np.testing.assert_allclose(base.vol2tal, t, atol=1e-5)
    np.testing.assert_allclose(base.vol2mag, q, atol=1e-5)
    assert headless_ui.messages[-2] == ("(mrAlignGUI) Talairach volume (sform_code=3). Setting "
                                        "vol2tal and vol2mag fields")
    write_nii(tmp_path / "v.nii", (10, 12, 8), (2, 2, 2), q, t, dtype="int16")
    fileops.load_vol(state, tmp_path / "v.nii")
    fileops.set_base_coordinate_frame(state, matlab=True)
    h = nifti.read_header(tmp_path / "v.nii")
    assert h.scl_slope == 1                                    # MATLAB's rebuilt header
    np.testing.assert_allclose(h.sform44, h.qform44, atol=1e-5)
    state.read_only = True
    assert fileops.set_base_coordinate_frame(state) is None


def test_write_tif(pair, tmp_path, headless_ui):
    from mrpytools.align.display import refresh_align_display
    from mrpytools.io.tiff import im2uint8, read_tiff
    state, vol, inp = pair
    state.gui.transpose = True
    out = fileops.write_tif(state, tmp_path / "a.tif")
    img, _ = read_tiff(out)
    np.testing.assert_array_equal(img, im2uint8(refresh_align_display(state)))
    assert fileops.write_tif(state) is None
    assert headless_ui.calls_to("put_file")[0].args == ("Specify alignment file",)
    assert fileops.write_tif(new_state(), tmp_path / "b.tif") is None
    assert headless_ui.warnings[-1] == ("(mrAlignGUI) Nothing to write: load a destination "
                                        "volume first")
    assert not (tmp_path / "b.tif").exists()


def test_quit_clears_and_saves_the_position(pair, tmp_path, monkeypatch, headless_ui):
    from mrpytools.core import prefs
    state, vol, inp = pair
    fn = tmp_path / "prefs.mat"
    p = MatStruct(**{f"p{i}": float(i) for i in range(8)})
    matfile.savemat(fn, {"figloc": MatStruct(mrLoadRetGUI=np.array([[1.0, 2, 3, 4]])),
                         "prefs": p}, compress=False)
    monkeypatch.setenv("MRPY_MRDEFAULTS", str(fn))
    prefs.reload_prefs()
    state.read_only = True
    assert fileops.quit_align(state, [10, 20, 800, 600]) == str(fn)
    assert state.volume is None and state.inplane_hdr is None and state.read_only
    assert state.refresh_hook is None and state.gui.title == "mrAlignGUI"
    raw = matfile.loadmat(fn)
    np.testing.assert_array_equal(raw["figloc"].mrAlignGUI, [[10, 20, 800, 600]])
    np.testing.assert_array_equal(raw["figloc"].mrLoadRetGUI, [[1, 2, 3, 4]])
    assert raw["prefs"].p7 == 7.0
    np.testing.assert_array_equal(fileops.get_fig_loc("mrAlignGUI"), [10, 20, 800, 600])
    assert fileops.get_fig_loc("nothing") is None
    s2 = new_state()
    assert fileops.quit_align(s2) is None                      # no position: nothing written


def test_edit_preferences(monkeypatch, headless_ui):
    from mrpytools.core.prefs import get_pref
    seen = []

    def dialog(title, info, defaults=None, **k):
        seen.append(title)
        out = dict(defaults)
        out["verbose"] = "Yes"
        return out
    monkeypatch.setattr(headless_ui, "params_dialog", dialog)
    assert fileops.edit_preferences() == {"verbose": "Yes"}
    assert seen == ["Set mrTools preferences"] and get_pref("verbose") == "Yes"


# ----------------------------------------------------------------------------------------------
# the real files (read only): the example subject's canonical volume, the example session's
# inplane geometry
# ----------------------------------------------------------------------------------------------
def _surfrelax():
    """The example subject's canonical volume (the *_mprage_pp.hdr of its surfRelax folder,
    MRPY_TEST_SURFRELAX: tests/_example_data.py)."""
    d = _example_data.require("MRPY_TEST_SURFRELAX")
    return _example_data.find_one(d, "*_mprage_pp.hdr")


def test_real_canonical_volume_and_inplane_geometry(tmp_path, state, headless_ui, session_dir):
    vol_path = _surfrelax()
    anat = os.path.join(session_dir, "Anatomy", "anat01_mr_0050.nii")
    if not os.path.isfile(anat):
        pytest.skip("the example session's anat01_mr_0050.nii is not there")
    assert fileops.load_vol(state, vol_path)
    assert headless_ui.warnings == []                          # its .mat holds the base
    assert state.vol_size == (176, 256, 256)
    np.testing.assert_array_equal(state.volume_voxel_size, [1, 1, 1])
    # the base its .mat holds is named as the volume's image file
    assert state.vol_base.name == os.path.splitext(os.path.basename(vol_path))[0] + ".img"
    vh = nifti.read_header(vol_path)
    np.testing.assert_allclose(state.vol_base.vol2mag, vh.qform44)
    assert not state.gui.menu_enabled["exportTal2Session"]
    # a small source with the example inplane's own qform and sform (copied, not the file)
    ah = nifti.read_header(anat)
    write_nii(tmp_path / "anat.nii", (16, 16, 12), np.ravel(ah.pixdim)[1:4], ah.qform44,
              ah.sform44, dtype="int16")
    shutil.copy(os.path.join(session_dir, "Anatomy", "anat01_mr_0050.mat"),
                tmp_path / "anat.mat")
    assert fileops.load_inplane(state, tmp_path / "anat.nii")
    np.testing.assert_allclose(state.xform, np.linalg.solve(vh.sform44, ah.sform44))
    assert state.inplane_base.name == "anat01_mr_0050.nii"     # the base the .mat holds
    fileops.save_align(state)                                  # nothing moved: the same sform
    h = nifti.read_header(tmp_path / "anat.nii")
    np.testing.assert_allclose(h.sform44, ah.sform44, atol=2e-5)
    assert h.sform_code == 1


def test_a_nan_sform_is_never_written(pair, headless_ui):
    state, vol, inp = pair
    before = file_bytes(inp)
    state.xform = np.full((4, 4), np.nan)
    with pytest.raises(ValueError, match="not finite"):
        fileops.save_align(state)
    assert file_bytes(inp) == before
    assert not os.path.exists(os.path.join(os.path.dirname(inp), "inp.mat"))


def test_save_align_to_files_writes_nothing_when_one_cannot_be_written(pair, tmp_path,
                                                                       headless_ui):
    state, vol, inp = pair
    a, b = tmp_path / "a.nii", tmp_path / "b.nii"
    write_nii(a, (6, 6, 4), (1, 1, 1))
    write_nii(b, (6, 6, 4), (1, 1, 1))
    os.chmod(b, 0o444)
    try:
        before = [file_bytes(a), file_bytes(b)]
        assert fileops.save_align_to_file(state, [str(a), str(b)]) == []
        assert [file_bytes(a), file_bytes(b)] == before
        assert headless_ui.warnings[-1].startswith("(mrAlignGUI) The alignment was not saved to "
                                                   "any file (nothing written)")
        assert fileops.header_write_problem(str(b)).endswith("is not writable")
        assert fileops.header_write_problem(str(tmp_path / "x.nii.gz")).endswith("compressed "
                                                                               "(MATLAB cannot "
                                                                               "write its header "
                                                                               "either)")
        assert fileops.header_write_problem(str(a)) is None
    finally:
        os.chmod(b, 0o644)


# ----------------------------------------------------------------------------------------------
# read-only before the dialogs; nothing left half-written; the base .mat checked first
# ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("fn,what", [
    (fileops.save_align_to_file, "Save Alignment to File(s)"),
    (fileops.save_aligned_source, "Save Resampled Source"),
    (fileops.save_resampled_destination, "Save Resampled Destination"),
    (fileops.export_align, "Export Alignment"),
    (fileops.export_old_align, "Export to mrLoadRet-3.1"),
    (fileops.write_tif, "Write Tif Image")])
def test_read_only_refuses_before_any_dialog(pair, headless_ui, fn, what):
    """--read-only: the command is refused with its warning, and no file dialog is shown."""
    state, vol, inp = pair
    state.read_only = True
    assert fn(state) in (None, [])
    assert headless_ui.calls_to("get_file") == [] and headless_ui.calls_to("put_file") == []
    assert headless_ui.calls == [c for c in headless_ui.calls if c.name in ("warn", "disp")]
    assert headless_ui.warnings == [f"(mrAlign) Read-only: {what} writes files; nothing was "
                                    "written"]


@pytest.mark.parametrize("how", ["write", "read_back"])
@pytest.mark.parametrize("matlab", [False, True])
def test_save_align_to_files_puts_every_header_back_after_a_failure(pair, tmp_path, headless_ui,
                                                                    monkeypatch, how, matlab):
    """'None written if one can't be' also for a failure half-way: at the second of three files
    (the header written and then the command failing, or a header that does not read back as
    written) every header written is put back -- also a .hdr's bytes after the 348, which
    MATLAB's way (matlab=True) drops."""
    state, vol, inp = pair
    manual.rot_y(state, "3")
    files = [tmp_path / "a.nii", tmp_path / "b.img", tmp_path / "c.nii"]
    for f in files:
        write_nii(f, (6, 6, 4), (1, 1, 1))
    with open(tmp_path / "b.hdr", "ab") as f:
        f.write(b"EXTN")
    kept = [files[0], tmp_path / "b.hdr", tmp_path / "b.img", files[2]]
    before = [file_bytes(p) for p in kept]
    n = []
    if how == "write":
        real = fileops.write_sform_into_header

        def flaky(p, *a, **k):
            n.append(p)
            out = real(p, *a, **k)
            if len(n) == 2:
                raise OSError("disk full")
            return out
        monkeypatch.setattr(fileops, "write_sform_into_header", flaky)
    else:
        real = fileops._check_written

        def flaky(p, *a, **k):
            n.append(p)
            if len(n) == 2:
                raise OSError(f"the header of {p} does not read back as written")
            return real(p, *a, **k)
        monkeypatch.setattr(fileops, "_check_written", flaky)
        if matlab:                       # (MATLAB's way does not read back: fail at its write)
            monkeypatch.setattr(fileops, "_put_header_bytes", _fail_second(fileops._put_header_bytes))
    with pytest.raises(OSError):
        fileops.save_align_to_file(state, [str(f) for f in files], matlab=matlab)
    assert [file_bytes(p) for p in kept] == before
    w = headless_ui.warnings[-1]
    assert w.startswith(f"(mrAlignGUI) Writing the header of {files[1]} failed (OSError: ")
    assert w.endswith("the alignment was not saved to any file: the headers of the 2 files it "
                      "wrote (or was writing) were put back as they were")


def _fail_second(real):
    n = []

    def put(path, data, **k):
        n.append(path)
        out = real(path, data, **k)
        if len(n) == 2:
            raise OSError(f"the header of {path} does not read back as written")
        return out
    return put


def test_save_align_puts_the_header_back_when_its_mat_cannot_be_saved(pair, headless_ui,
                                                                      monkeypatch):
    state, vol, inp = pair
    manual.trans_x(state, "2")
    before = file_bytes(inp)
    hdr, base = state.inplane_hdr, state.inplane_base

    def no_space(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(fileops, "_save_base_mat", no_space)
    with pytest.raises(OSError, match="disk full"):
        fileops.save_align(state)
    assert file_bytes(inp) == before
    assert state.inplane_hdr is hdr and state.inplane_base is base
    assert headless_ui.warnings[-1] == ("(mrAlign) The alignment was not saved (OSError: disk "
                                        "full): the header it wrote (or was writing) was put back "
                                        "as it was")


def test_set_base_coordinate_frame_puts_the_header_back_when_its_mat_cannot_be_saved(
        tmp_path, state, headless_ui, monkeypatch):
    q = xf((2, 2, 2), [-30, -32, -28])
    s = q.copy()
    s[1, 3] = 5
    write_nii(tmp_path / "v.nii", (10, 12, 8), (2, 2, 2), q, s, scode=0)
    fileops.load_vol(state, tmp_path / "v.nii")
    before = file_bytes(tmp_path / "v.nii")
    hdr = state.volume_hdr

    def no_space(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(fileops, "_save_base_mat", no_space)
    with pytest.raises(OSError, match="disk full"):
        fileops.set_base_coordinate_frame(state)
    assert file_bytes(tmp_path / "v.nii") == before and state.volume_hdr is hdr
    assert headless_ui.warnings[-1] == ("(mrAlignGUI) v.mat could not be saved (OSError: disk "
                                        "full): the header it wrote (or was writing) was put back "
                                        "as it was")


def test_a_read_only_base_mat_is_refused_before_the_header_is_written(pair, tmp_path,
                                                                     headless_ui):
    """MATLAB's save fails on a read-only .mat (after its header write); the port's rename would
    replace it silently: refused first, nothing written -- Save Alignment and Set Base
    Coordinate Frame."""
    state, vol, inp = pair
    mat = os.path.join(os.path.dirname(inp), "inp.mat")
    matfile.savemat(mat, {"base": MatStruct(name="inp.nii")})
    vmat = os.path.join(os.path.dirname(vol), "vol.mat")
    matfile.savemat(vmat, {"base": MatStruct(name="vol.nii")})
    before = {p: file_bytes(p) for p in (inp, mat, vol, vmat)}
    os.chmod(mat, 0o444)
    os.chmod(vmat, 0o444)
    try:
        assert fileops.save_align(state) is None
        assert headless_ui.warnings[-1] == f"(mrAlign) The alignment was not saved: {mat} is not " \
                                           "writable"
        state.volume_hdr.sform_code = 1.0
        assert fileops.set_base_coordinate_frame(state) is None
        assert headless_ui.warnings[-1] == f"(mrAlignGUI) Nothing was written: {vmat} is not " \
                                           "writable"
    finally:
        os.chmod(mat, 0o644)
        os.chmod(vmat, 0o644)
    assert {p: file_bytes(p) for p in before} == before
    # a folder where the .mat cannot be made (the .nii's own header could be written in place)
    os.remove(mat)
    d = os.path.dirname(inp)
    os.chmod(d, 0o555)
    try:
        assert fileops.save_align(state) is None
        assert headless_ui.warnings[-1] == (f"(mrAlign) The alignment was not saved: the folder "
                                            f"of {mat} is not writable")
    finally:
        os.chmod(d, 0o755)
    assert file_bytes(inp) == before[inp]


def test_exports_refuse_a_read_only_target(pair, tmp_path, headless_ui):
    state, vol, inp = pair
    t = tmp_path / "ro.mat"
    matfile.savemat(t, {"x": 1.0})
    tif = tmp_path / "ro.tif"
    tif.write_bytes(b"not a tif")
    b, bt = file_bytes(t), file_bytes(tif)
    os.chmod(t, 0o444)
    os.chmod(tif, 0o444)
    try:
        assert fileops.export_align(state, t) is None
        assert headless_ui.warnings[-1] == f"(mrAlignGUI) The alignment was not exported: {t} " \
                                           "is not writable"
        assert fileops.export_old_align(state, t) is None
        assert fileops.write_tif(state, tif) is None
        assert fileops.save_aligned_source(state, tif) is None
        assert fileops.save_resampled_destination(state, tif) is None
        assert headless_ui.warnings[-1] == f"(mrAlignGUI) Nothing was written: {tif} is not " \
                                           "writable"
    finally:
        os.chmod(t, 0o644)
        os.chmod(tif, 0o644)
    assert file_bytes(t) == b and file_bytes(tif) == bt


@pytest.mark.parametrize("matlab", [False, True])
def test_a_destination_without_mat_gets_a_base_of_its_own(tmp_path, state, headless_ui, matlab):
    """MATLAB's mrAlignLoadVol sets only name / data / hdr / permutationMatrix of the existing
    ALIGN.volBase when the new destination has no .mat: the previous destination's vol2tal and
    vol2mag survive (and would be exported). The port makes a fresh base; matlab=True keeps the
    leftovers as MATLAB."""
    q = xf((2, 2, 2), [-30, -32, -28])
    write_nii(tmp_path / "t.nii", (10, 12, 8), (2, 2, 2), q, q, scode=3)
    s = q.copy()
    s[0, 3] = -29
    write_nii(tmp_path / "v.nii", (10, 12, 8), (2, 2, 2), q, s)     # not canonical, no .mat
    fileops.load_vol(state, tmp_path / "t.nii", matlab=matlab)
    np.testing.assert_array_equal(state.vol_base.vol2tal, nifti.read_header(
        tmp_path / "t.nii").sform44)
    fileops.load_vol(state, tmp_path / "v.nii", matlab=matlab)
    assert state.vol_base.name == "v.nii"
    assert state.vol_base.hdr is state.volume_hdr
    if matlab:
        t = nifti.read_header(tmp_path / "t.nii")
        np.testing.assert_array_equal(state.vol_base.vol2tal, t.sform44)
        np.testing.assert_array_equal(state.vol_base.vol2mag, t.qform44)
    else:
        assert state.vol_base.vol2tal is None and state.vol_base.vol2mag is None


# ----------------------------------------------------------------------------------------------
# 2026-12-05 (found by the reviews of tutorial 3): a run's own .mat is not replaced by a base;
# a destination whose sform_code mrLoadRet does not use is refused; '~' in volumeDirectory
# ----------------------------------------------------------------------------------------------
_OLD_NS = 1_500_000_000 * 10 ** 9            # (2017): a time no write can give a file now


def _freeze(*paths):
    """Give each file an old modification time and keep its bytes: _frozen tells afterwards
    whether anything wrote to it."""
    for p in paths:
        os.utime(p, ns=(_OLD_NS, _OLD_NS))
    return {os.fspath(p): file_bytes(p) for p in paths}


def _frozen(old):
    return all(os.stat(p).st_mtime_ns == _OLD_NS and file_bytes(p) == b for p, b in old.items())


def _run_mat(kind):
    """What a run's own <tseries name>.mat holds -- the file motion compensation, Average and
    Concatenate save beside a new scan in <group>/TSeries (analysis/motioncomp.py, average.py,
    concat.py; MATLAB's motionComp*.m, averageTSeries.m, concatTSeries.m)."""
    transforms = np.empty((1, 3), dtype=object)
    for i in range(3):
        transforms[0, i] = np.eye(4) + 0.01 * i
    run = {"evalstr": "view = newView('Volume'); view = motionComp(view,params);",
           "params": MatStruct(baseScan=1.0, baseFrame="first"),
           "tseriesFileName": "tseries-261204-153210.nii"}
    if kind == "motioncomp":
        return dict(run, transforms=transforms)
    if kind == "between":                       # (motionCompBetweenScans: one transform)
        return dict(run, transform=np.eye(4))
    if kind == "average":
        return dict(run, evalstr="view = newView('Volume'); view = averageTSeries(view,params);")
    if kind == "concat":
        return {"evalstr": "view = newView; view = concatTSeries(view,params);",
                "params": MatStruct(groupName="MotionComp"),
                "concatInfo": MatStruct(n=2.0, runTransition=np.array([[1.0, 3.0], [4.0, 6.0]]))}
    raise ValueError(kind)


_MC_NAMES = "evalstr, params, tseriesFileName, transforms"


@pytest.fixture
def mc_run(tmp_path, state, headless_ui):
    """mrTools' second step: the session anatomy (code 1) as destination, the first MotionComp
    run as source (its mean) -- with the .mat motion compensation saved beside it."""
    anat = tmp_path / "Anatomy" / "anat.nii"
    anat.parent.mkdir()
    q = xf((2, 2, 2), [-30, -32, -28])
    write_nii(anat, (30, 32, 28), (2, 2, 2), q, q)
    tdir = tmp_path / "MotionComp" / "TSeries"
    tdir.mkdir(parents=True)
    run = tdir / "tseries-261204-153210.nii"
    write_nii(run, (20, 20, 10, 3), (3, 3, 4), xf((3, 3, 4), [-25, -25, -20]))
    mat = tdir / "tseries-261204-153210.mat"
    matfile.savemat(mat, _run_mat("motioncomp"))
    assert fileops.load_vol(state, anat)
    assert fileops.load_inplane(state, run)                  # (headless: 0, the mean)
    headless_ui.calls.clear()
    return state, run, mat


def test_save_align_refuses_to_replace_a_runs_own_mat(mc_run, headless_ui):
    """Save Alignment with a MotionComp run as source: MATLAB's ``save <run>.mat base`` replaces
    the file motion compensation saved beside the run -- its motion estimates (transforms: Plots
    > Motion Correction Matrices, viewGet 'transforms') -- by one holding only ``base``. Refused
    before anything is written: the header and the .mat keep their bytes and modification
    times, the state is unchanged."""
    state, run, mat = mc_run
    manual.trans_x(state, "1.5")
    old = _freeze(run, mat)
    hdr, base = state.inplane_hdr, state.inplane_base
    assert fileops.save_align(state) is None
    assert headless_ui.warnings == [
        f"(mrAlign) {mat} is not a base file (it holds {_MC_NAMES}: the run's own information, "
        "its motion compensation): the alignment was not saved. To store an alignment for this "
        "run, use File > Export > Export to mrLoadRet-4.5."]
    assert _frozen(old)
    assert state.inplane_hdr is hdr and state.inplane_base is base
    assert [w[0] for w in matfile.whosmat(mat)] == _MC_NAMES.split(", ")
    assert [p for p in os.listdir(os.path.dirname(run)) if p.startswith(".")] == []
    assert fileops.base_mat_problem(mat) == (f"{mat} is not a base file (it holds {_MC_NAMES}: "
                                             "the run's own information, its motion "
                                             "compensation)")


def test_save_align_matlab_overwrites_a_runs_own_mat(mc_run, headless_ui):
    state, run, mat = mc_run
    before = file_bytes(run)
    assert fileops.save_align(state, matlab=True) == os.path.realpath(run)
    assert [w[0] for w in matfile.whosmat(mat)] == ["base"]     # MATLAB's: the transforms gone
    assert file_bytes(run) != before


@pytest.mark.parametrize("kind,names,what", [
    ("between", "evalstr, params, tseriesFileName, transform", "its motion compensation"),
    ("average", "evalstr, params, tseriesFileName", "how it was made (e.g. by averaging)"),
    ("concat", "evalstr, params, concatInfo", "its concatenation")])
def test_base_mat_problem_says_what_a_runs_mat_seems_to_be(tmp_path, kind, names, what):
    mat = tmp_path / "tseries-1.mat"
    matfile.savemat(mat, _run_mat(kind))
    assert fileops.base_mat_problem(mat) == (f"{mat} is not a base file (it holds {names}: the "
                                             f"run's own information, {what})")


def test_base_mat_problem_other_files(tmp_path):
    mat = tmp_path / "x.mat"
    assert fileops.base_mat_problem(mat) is None                      # no file
    matfile.savemat(mat, {"base": MatStruct(name="x.nii")})
    assert fileops.base_mat_problem(mat) is None                      # a base file
    matfile.savemat(mat, {"base": MatStruct(name="x.nii"), "other": 1.0})
    assert fileops.base_mat_problem(mat) is None                      # (replaced, as in MATLAB)
    matfile.savemat(mat, {"xform": np.eye(4), "mrAlignVersion": 4.7})
    assert fileops.base_mat_problem(mat) == f"{mat} is not a base file (it holds xform, " \
                                            "mrAlignVersion)"
    mat.write_text("1 0 0 4\n0 1 0 -6\n0 0 1 2\n0 0 0 1\n")          # e.g. a FLIRT matrix
    assert fileops.base_mat_problem(mat) == (f"{mat} is not a base file (it could not be read as "
                                             "a MAT file: MatFileError: file too short to be a "
                                             "MAT file)")


def test_save_align_refuses_another_programs_mat(pair, headless_ui):
    state, vol, inp = pair
    mat = os.path.join(os.path.dirname(inp), "inp.mat")
    matfile.savemat(mat, {"xform": np.eye(4), "mrAlignVersion": 4.7})
    old = _freeze(inp, mat)
    assert fileops.save_align(state) is None
    assert headless_ui.warnings[-1] == (
        f"(mrAlign) {mat} is not a base file (it holds xform, mrAlignVersion): the alignment was "
        "not saved. Save Alignment would replace that file with the source's base: move it "
        "elsewhere, then save again.")
    assert _frozen(old)


def test_save_align_writes_a_new_mat_and_replaces_a_base_mat(pair, headless_ui):
    """No .mat beside the source: written, as before; a base .mat: replaced, as before (and as
    MATLAB)."""
    state, vol, inp = pair
    mat = os.path.join(os.path.dirname(inp), "inp.mat")
    assert not os.path.exists(mat)
    assert fileops.save_align(state) == os.path.realpath(inp)
    assert [w[0] for w in matfile.whosmat(mat)] == ["base"]
    matfile.savemat(mat, {"base": MatStruct(name="inp.nii", vol2mag=np.eye(4) * 2)})
    manual.trans_y(state, "2")
    assert fileops.save_align(state) == os.path.realpath(inp)
    base = matfile.loadmat(mat)["base"]
    np.testing.assert_array_equal(base.vol2mag, state.vol_base.vol2mag)
    assert not [w for w in headless_ui.warnings if "not a base file" in w]


@pytest.mark.parametrize("code", [1, 3])
def test_set_base_coordinate_frame_refuses_to_replace_a_runs_own_mat(tmp_path, state, headless_ui,
                                                                     code):
    """A MotionComp run as destination (Reload Source as Destination), then Set Base Coordinate
    Frame: MATLAB's save replaces the run's .mat (also with sform_code 3, where only the .mat is
    written). Refused before anything is written; matlab=True overwrites it as MATLAB."""
    tdir = tmp_path / "MotionComp" / "TSeries"
    tdir.mkdir(parents=True)
    run = tdir / "tseries-1.nii"
    q = xf((3, 3, 4), [-25, -25, -20])
    write_nii(run, (12, 12, 8, 3), (3, 3, 4), q, q, scode=code)
    mat = tdir / "tseries-1.mat"
    matfile.savemat(mat, _run_mat("motioncomp"))
    assert fileops.load_vol(state, run)                      # (headless: the mean)
    old = _freeze(run, mat)
    hdr, base = state.volume_hdr, state.vol_base
    headless_ui.calls.clear()
    assert fileops.set_base_coordinate_frame(state) is None
    assert headless_ui.warnings == [
        f"(mrAlignGUI) {mat} is not a base file (it holds {_MC_NAMES}: the run's own "
        "information, its motion compensation): nothing was written. Set Base Coordinate Frame "
        "would replace that file with the destination's base: to make a base volume of this "
        "image, load a copy of it (in another folder) as destination."]
    assert headless_ui.messages == []                        # (not even the sform_code 3 line)
    assert _frozen(old)
    assert state.volume_hdr is hdr and state.vol_base is base
    assert fileops.set_base_coordinate_frame(state, matlab=True) == str(mat)
    assert [w[0] for w in matfile.whosmat(mat)] == ["base"]


def test_set_base_coordinate_frame_replaces_a_base_mat(tmp_path, state, headless_ui):
    q = xf((2, 2, 2), [-30, -32, -28])
    write_nii(tmp_path / "v.nii", (10, 12, 8), (2, 2, 2), q, q)
    matfile.savemat(tmp_path / "v.mat", {"base": MatStruct(name="v.nii", vol2mag=np.eye(4) * 2)})
    assert fileops.load_vol(state, tmp_path / "v.nii")
    assert fileops.set_base_coordinate_frame(state) == str(tmp_path / "v.mat")
    np.testing.assert_allclose(matfile.loadmat(tmp_path / "v.mat")["base"].vol2mag, q, atol=1e-5)


_FRAME_0 = (
    "{p} The destination volume's sform_code is 0 (no base coordinate frame): its sform reads as "
    "the identity, so the sform saved would map the source to the destination's voxels, not to "
    "millimetres, and with sform_code 1 mrLoadRet would place the source by it, wrongly. {r}. "
    "Use File > Set Base Coordinate Frame first -- it sets the destination's sform to its qform, "
    "with sform_code 1, and writes the destination's header and its .mat (work on a copy if that "
    "folder is not yours) --, then save the alignment again.")
_FRAME_N = (
    "{p} The destination volume's sform_code is {c} ({m}): mrLoadRet uses only sform codes 1 "
    "(scanner anatomy) and 3 (Talairach) -- a scan or base anatomy whose sform_code is {c} is not "
    "placed by its sform --, so mrLoadRet will not use this alignment. Saved all the same (it is "
    "right in the destination's own frame, for programs that use that code). For mrLoadRet, align "
    "to a destination whose sform_code is 1 or 3 (e.g. the canonical volume that mrLoadRet's File "
    "> Base anatomy > Import FreeSurfer subject makes).")
_MEANING = {2: "aligned to another anatomy, as SPM or FSL write it",
            4: "MNI-152 space, as SPM or FSL write it"}


def _frame_warning(code, prefix, result):
    if code == 0:
        return _FRAME_0.format(p=prefix, r=result)
    return _FRAME_N.format(p=prefix, r=result, c=code, m=_MEANING[code])


def _code_pair(tmp_path, state, code):
    """A destination with sform_code ``code`` (sform = qform: a 2 mm grid far from the magnet's
    origin) and a source of the same scanner session, loaded; returns their paths."""
    q = xf((2, 2, 2), [-95, -110, -80])
    write_nii(tmp_path / "v.nii", (48, 52, 44), (2, 2, 2), q, q, scode=code)
    qi = xf((3, 3, 4), [-40, -45, -30])
    write_nii(tmp_path / "i.nii", (24, 28, 16), (3, 3, 4), qi, qi, dtype="int16", seed=1)
    assert fileops.load_vol(state, tmp_path / "v.nii")
    assert fileops.load_inplane(state, tmp_path / "i.nii")
    return tmp_path / "v.nii", tmp_path / "i.nii"


def _corner_error(a, b, shape):
    c = np.array([[i, j, k, 1.0] for i in (0, shape[0] - 1) for j in (0, shape[1] - 1)
                  for k in (0, shape[2] - 1)]).T
    return float(np.abs(((np.asarray(a, float) - np.asarray(b, float)) @ c)[:3]).max())


@pytest.mark.parametrize("code", [2, 4])
def test_save_align_warns_for_a_destination_frame_mrloadret_ignores(tmp_path, state, headless_ui,
                                                                    code):
    """Codes 2 and 4 (SPM's / FSL's frames): the source keeps a code mrLoadRet does not use --
    a warning, then saved all the same (the sform is right in that frame), as matlab=True."""
    vol, inp = _code_pair(tmp_path, state, code)
    headless_ui.calls.clear()
    assert fileops.save_align(state) == os.path.realpath(inp)
    assert headless_ui.warnings == [_frame_warning(code, "(mrAlign)",
                                                   "The alignment was not saved")]
    h = nifti.read_header(inp)
    assert h.sform_code == code
    np.testing.assert_allclose(h.sform44, (state.volume_hdr.sform44 @ state.xform)
                               .astype(np.float32), atol=1e-4)
    assert (tmp_path / "i.mat").exists()


@pytest.mark.parametrize("code", [0])
def test_save_align_refuses_a_destination_frame_mrloadret_ignores(tmp_path, state, headless_ui,
                                                                  code):
    """sform_code 0: the destination's sform reads as the identity, and MATLAB saves the
    source's voxels mapped to the destination's voxels, with sform_code 1 (tens of mm off).
    Refused before anything is written (before 'Saving alignment to file...'); matlab=True
    writes as MATLAB."""
    vol, inp = _code_pair(tmp_path, state, code)
    old = _freeze(vol, inp)
    hdr = state.inplane_hdr
    headless_ui.calls.clear()
    assert fileops.save_align(state) is None
    assert headless_ui.warnings == [_frame_warning(code, "(mrAlign)",
                                                   "The alignment was not saved")]
    assert headless_ui.messages == []
    assert _frozen(old) and not (tmp_path / "i.mat").exists()
    assert state.inplane_hdr is hdr
    assert fileops.save_align(state, matlab=True) == os.path.realpath(inp)
    h = nifti.read_header(inp)
    assert h.sform_code == (1 if code == 0 else code)
    np.testing.assert_allclose(h.sform44, (state.volume_hdr.sform44 @ state.xform)
                               .astype(np.float32), atol=1e-4)
    assert (tmp_path / "i.mat").exists()
    if code == 0:       # what MATLAB writes: off by the destination's qform (here 95 mm)
        truth = nifti.read_header(vol).qform44 @ state.xform
        assert _corner_error(h.sform44, truth, (24, 28, 16)) > 50


@pytest.mark.parametrize("code", [1, 3])
def test_save_align_with_a_destination_code_1_or_3_as_before(tmp_path, state, headless_ui, code):
    vol, inp = _code_pair(tmp_path, state, code)
    headless_ui.calls.clear()
    assert fileops.save_align(state) == os.path.realpath(inp)
    assert headless_ui.warnings == []
    h = nifti.read_header(inp)
    assert h.sform_code == code
    np.testing.assert_allclose(h.sform44, (state.volume_hdr.sform44 @ state.xform)
                               .astype(np.float32), atol=1e-4)


def test_set_base_coordinate_frame_then_save_align_gives_millimetres(tmp_path, state,
                                                                     headless_ui):
    """The code-0 refusal's advice: Set Base Coordinate Frame (sform = qform, code 1), then Save
    Alignment again -- the source's sform now maps its voxels to the destination's millimetres
    (here the source's own qform: both come from one scanner session)."""
    vol, inp = _code_pair(tmp_path, state, 0)
    assert fileops.save_align(state) is None
    assert fileops.set_base_coordinate_frame(state) == str(tmp_path / "v.mat")
    assert fileops.save_align(state) == os.path.realpath(inp)
    h = nifti.read_header(inp)
    assert h.sform_code == 1
    truth = nifti.read_header(vol).qform44 @ state.xform
    assert _corner_error(h.sform44, truth, (24, 28, 16)) < 1e-3
    assert _corner_error(h.sform44, h.qform44, (24, 28, 16)) < 1e-3


@pytest.mark.parametrize("code", [2, 4])
def test_save_align_to_files_warns_for_a_destination_frame_mrloadret_ignores(tmp_path, state,
                                                                             headless_ui, code):
    """The same rule as Save Alignment: codes 2 and 4 warn, then the files are written."""
    vol, inp = _code_pair(tmp_path, state, code)
    a = tmp_path / "a.nii"
    write_nii(a, (6, 6, 4), (1, 1, 1))
    headless_ui.calls.clear()
    assert fileops.save_align_to_file(state, [str(a)]) == [os.path.realpath(a)]
    assert headless_ui.warnings == [_frame_warning(
        code, "(mrAlignGUI)", "The alignment was not saved to any file (nothing written)")]
    assert nifti.read_header(a).sform_code == code


@pytest.mark.parametrize("code", [0])
def test_save_align_to_files_refuses_a_destination_frame_mrloadret_ignores(tmp_path, state,
                                                                           headless_ui, code):
    """The same sform, the same rule: code 0 refused before the file dialog; matlab=True writes
    as MATLAB."""
    vol, inp = _code_pair(tmp_path, state, code)
    a = tmp_path / "a.nii"
    write_nii(a, (6, 6, 4), (1, 1, 1))
    old = _freeze(a)
    headless_ui.calls.clear()
    assert fileops.save_align_to_file(state) == []
    assert headless_ui.calls_to("get_file") == []
    want = _frame_warning(code, "(mrAlignGUI)",
                          "The alignment was not saved to any file (nothing written)")
    assert headless_ui.warnings == [want]
    assert fileops.save_align_to_file(state, [str(a)]) == []
    assert headless_ui.warnings == [want, want]
    assert _frozen(old)
    assert fileops.save_align_to_file(state, [str(a)], matlab=True) == [os.path.realpath(a)]
    assert nifti.read_header(a).sform_code == (1 if code == 0 else code)


def test_volume_directory_with_a_tilde(tmp_path, state, headless_ui, monkeypatch):
    """A MATLAB user's ~/.mrDefaults.mat may hold volumeDirectory '~/data/...': MATLAB's
    mlrGetPathStrDialog (exist(...,'dir'), chdir) takes '~' as the home folder, and so does
    Load Destination's dialog now (it started in pwd); putPathStrDialog's too."""
    from mrpytools.core import prefs
    home = tmp_path / "home"
    (home / "data" / "anat").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    prefs.set_pref("volumeDirectory", "~/data/anat")
    assert fileops.load_vol(state) is False                  # (headless: cancelled)
    (call,) = headless_ui.calls_to("get_file")
    assert call.args == ("Choose vAnatomy file",)
    assert call.kwargs["start_path"] == str(home / "data" / "anat")
    assert fileops.put_path_str_dialog("~/data", "P") is None
    assert headless_ui.calls_to("put_file")[-1].kwargs["start_path"] == str(home / "data")
    assert fileops.get_path_str_dialog("~/no/such/folder", "T") is None
    assert headless_ui.calls_to("get_file")[-1].kwargs["start_path"] == str(work)   # pwd
