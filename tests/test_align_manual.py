"""Tests of align/manual.py: getGuiXform, the fields and arrows, the orientation buttons and
sliders, the Manual Alignment menu (identity, flips, swaps, Set sform, Set src to dest) and the
Compute Alignment menu's items (initialize from the headers, crop, stop, undo, the Advanced
Alignment Menu) -- against literal transcriptions of mrAlignGUI.m / getGuiXform.m."""

import numpy as np
import pytest

from mrpytools import mlab
from mrpytools.align import manual
from mrpytools.align.state import new_state
from mrpytools.core.ui import FieldCallbacks
from mrpytools.core.viewget_analysis import MatlabError
from mrpytools.io.matfile import MatStruct

# (the commands' mlr.warn messages: asserted through headless_ui.warnings)
pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


# ----------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------
def matlab_get_gui_xform(trans, rot, inplane_size, xform):
    """getGuiXform.m, statement by statement."""
    trans = np.array(trans, dtype=float)
    rot = np.pi / 180 * np.array(rot, dtype=float)
    cosx, sinx = np.cos(rot[0]), np.sin(rot[0])
    cosy, siny = np.cos(rot[1]), np.sin(rot[1])
    cosz, sinz = np.cos(rot[2]), np.sin(rot[2])
    r = np.eye(4)
    r[0, 0] = cosz * cosy + sinz * sinx * siny
    r[0, 1] = sinz * cosy - cosz * sinx * siny
    r[0, 2] = cosx * siny
    r[1, 0] = -sinz * cosx
    r[1, 1] = cosz * cosx
    r[1, 2] = sinx
    r[2, 0] = sinz * sinx * cosy - cosz * siny
    r[2, 1] = -cosz * sinx * cosy - sinz * siny
    r[2, 2] = cosx * cosy
    inp_center = np.ones(4)
    inp_center[:3] = np.array(inplane_size, dtype=float) / 2
    vol_center = np.asarray(xform, float) @ inp_center
    pre = np.eye(4)
    pre[:, 3] = -vol_center
    t = np.eye(4)
    t[:3, 3] = trans
    return t @ np.linalg.inv(pre) @ r @ pre


def header(q, s, qcode=1.0, scode=1.0, pixdim=(1, 1, 1)):
    pd = np.ones((8, 1))
    pd[1:4, 0] = pixdim
    return MatStruct(qform44=np.asarray(q, float), sform44=np.asarray(s, float),
                     qform_code=float(qcode), sform_code=float(scode), pixdim=pd)


@pytest.fixture
def state():
    s = new_state()
    s.refreshes = 0

    def hook(st):
        st.refreshes += 1
    s.refresh_hook = hook
    return s


def loaded(state, *, inp_vox=(2.0, 2.0, 3.0), vol_vox=(1.0, 1.0, 1.0), inp_det=1, vol_det=1):
    """A state with both headers 'loaded' (only what the menu items read)."""
    qi = np.diag([*inp_vox, 1.0])
    qi[:3, 3] = [-20, -30, -10]
    si = qi.copy()
    if inp_det < 0:
        si[0, :3] = -si[0, :3]
    qv = np.diag([*vol_vox, 1.0])
    qv[:3, 3] = [-90, -100, -80]
    sv = qv.copy()
    if vol_det < 0:
        sv[1, :3] = -sv[1, :3]
    state.inplane_hdr = header(qi, si, pixdim=inp_vox)
    state.volume_hdr = header(qv, sv, pixdim=vol_vox)
    state.inplane_voxel_size = np.array(inp_vox)
    state.volume_voxel_size = np.array(vol_vox)
    state.inplane_size = (40, 36, 12)
    state.vol_size = (160, 180, 150)
    state.inplanes = np.zeros(state.inplane_size)
    return state


# ----------------------------------------------------------------------------------------------
# getGuiXform, fields, arrows
# ----------------------------------------------------------------------------------------------
def test_gui_xform_is_identity_with_zero_fields(state):
    assert np.array_equal(manual.get_gui_xform(state), np.eye(4))


@pytest.mark.parametrize("trans,rot", [((0, 0, 0), (10, 0, 0)), ((1, -2, 3.5), (0, 0, 0)),
                                       ((1.5, 2, -3), (12.5, -33, 47)), ((0, 0, 0), (0, 90, 0))])
def test_gui_xform_matches_getguixform(state, trans, rot):
    state.inplane_size = (64, 50, 20)
    state.xform = np.array([[0.9, 0.1, 0, 3], [-0.1, 0.95, 0.05, -2], [0, 0.02, 1.1, 7],
                            [0, 0, 0, 1]])
    state.gui.trans = [repr(float(t)) for t in trans]
    state.gui.rot = [repr(float(r)) for r in rot]
    got = manual.get_gui_xform(state)
    want = matlab_get_gui_xform(trans, rot, state.inplane_size, state.xform)
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-12)
    # the rotation turns about the volume voxel the source's centre is at
    center = state.xform @ np.array([32, 25, 10, 1.0])
    np.testing.assert_allclose(got @ center, center + np.array([*trans, 0]), atol=1e-9)


def test_field_text_is_read_with_str2double(state):
    manual.trans_x(state, "abc")                     # NaN -> 0
    manual.trans_y(state, " 2.5 ")
    manual.rot_z(state, "1e1")
    assert state.gui.trans == ["abc", " 2.5 ", "0"]
    np.testing.assert_allclose(state.gui_xform,
                               matlab_get_gui_xform([0, 2.5, 0], [0, 0, 10], (64, 64, 64),
                                                    np.eye(4)), atol=1e-12)
    assert state.refreshes == 3


def test_each_field_callback_writes_its_field(state):
    for fn, tag in ((manual.trans_x, "transX"), (manual.trans_y, "transY"),
                    (manual.trans_z, "transZ"), (manual.rot_x, "rotX"), (manual.rot_y, "rotY"),
                    (manual.rot_z, "rotZ")):
        fn(state, "7")
        which, i = manual.FIELD_TAGS[tag]
        assert getattr(state.gui, which)[i] == "7"
    np.testing.assert_allclose(state.gui_xform,
                               matlab_get_gui_xform([7, 7, 7], [7, 7, 7], (64, 64, 64),
                                                    np.eye(4)), atol=1e-12)


@pytest.mark.parametrize("mods,inc", [((), 1), (("shift",), 10), (("command",), 0.1),
                                      (("shift", "command"), 10), (("control",), 1),
                                      (("alt",), 1)])
def test_increments_and_modifiers(state, mods, inc):
    manual.increment_trans(state, 2, 1, mods)
    assert state.gui.trans == ["0", mlab.num2str(inc), "0"]
    manual.increment_rot(state, 3, -1, mods)
    assert state.gui.rot == ["0", "0", mlab.num2str(-inc)]
    np.testing.assert_allclose(state.gui_xform,
                               matlab_get_gui_xform([0, inc, 0], [0, 0, -inc], (64, 64, 64),
                                                    np.eye(4)), atol=1e-12)
    assert state.refreshes == 2


def test_increments_go_through_num2str(state):
    for _ in range(3):
        manual.increment_trans(state, 1, 1, ("command",))
    assert state.gui.trans[0] == "0.3"               # 0.30000000000000004 shown as num2str's
    state.gui.rot = ["1,5", "x", "2"]                # str2double: '1,5' is 15 (a thousands
    manual.increment_rot(state, 1, 1)                # separator, even misplaced), 'x' NaN -> 0
    assert state.gui.rot == ["16", "0", "2"]


# MATLAB's str2double (its documented rules; the forms of its str2double.m): text -> value.
# Hexadecimal text as R2025b reads it (all recorded by mralignfile_check, the user's runs of
# 2026-12-01): '0x10' -> 16; a last digit e / E gives NaN; a point and a p exponent as strtod
# ('0x1.8' 1.5, '0x1p3' 8); binary and the literals' suffixes NaN (mlab.str2double's docstring)
STR2DOUBLE = [
    ("5.75", 5.75), (" 2.5 ", 2.5), ("\t7\n", 7.0), ("+5", 5.0), (".5", 0.5), ("5.", 5.0),
    ("-0", -0.0), ("1e1", 10.0), ("1E+2", 100.0), ("-.5e-1", -0.05), ("1,000", 1000.0),
    ("1,200.34", 1200.34), ("4,01", 401.0), ("Inf", np.inf), ("-inf", -np.inf),
    ("nan", np.nan), ("NaN", np.nan), ("1d3", np.nan), ("1D3", np.nan), ("1_0", np.nan),
    ("0x10", 16.0), ("0X1f", 31.0), ("-0x10", -16.0), (" 0x10 ", 16.0), ("0xE1", 225.0),
    ("0x1e2", 482.0), ("0x0E", np.nan), ("0x123e", np.nan), ("0x", np.nan), ("0x1.8", 1.5),
    ("0x1p3", 8.0), ("0b101", np.nan), ("0x10u8", np.nan), ("00x10", np.nan),
    ("abc", np.nan), ("", np.nan), ("1-2", np.nan), ("5 6", np.nan),
    (",", np.nan), ("1e", np.nan), ("Infinity", np.nan),
    ("2.7i-3.14", complex(-3.14, 2.7)), ("3.14 + 2.7i", complex(3.14, 2.7)),
    ("1+2i", complex(1, 2)), ("1 - 2*j", complex(1, -2)), ("2i", complex(0, 2)),
    ("i", complex(0, 1)), ("-i", complex(0, -1)), ("i+3", complex(3, 1)),
    ("-i - 4", complex(-4, -1)), ("1 + i", complex(1, 1))]


@pytest.mark.parametrize("text,value", STR2DOUBLE, ids=[repr(t) for t, _ in STR2DOUBLE])
def test_str2double(text, value):
    got = mlab.str2double(text)
    if isinstance(value, complex):
        assert isinstance(got, complex) and got == value
    elif np.isnan(value):
        assert isinstance(got, float) and np.isnan(got)
    else:
        assert isinstance(got, float) and got == value
        assert np.signbit(got) == np.signbit(value)


def test_str2double_of_other_things_and_lists():
    assert np.isnan(mlab.str2double(None)) and np.isnan(mlab.str2double(3.0))
    out = mlab.str2double(["1", "x", "1,5"])
    assert out.dtype == float and out[0] == 1 and np.isnan(out[1]) and out[2] == 15
    out = mlab.str2double(np.array([["1", "2i"]], dtype=object))
    assert out.shape == (1, 2) and out.dtype == complex and out[0, 1] == 2j


def test_fields_read_as_matlabs_str2double(state):
    """getGuiXform's read of the fields: MATLAB's str2double, NaN -> 0; a complex value (MATLAB:
    a complex guiXform its display cannot use) gives its real part, one with a NaN part 0."""
    state.gui.trans = ["1,000", "1_0", "1d3"]
    np.testing.assert_array_equal(state.gui.get_values("trans"), [1000, 0, 0])
    state.gui.rot = ["1+2i", "NaN+2i", "2i"]
    np.testing.assert_array_equal(state.gui.get_values("rot"), [1, 0, 0])
    assert state.gui.get_values("rot").dtype == float
    manual.trans_x(state, " 3.5 ")
    np.testing.assert_allclose(state.gui_xform,
                               matlab_get_gui_xform([3.5, 0, 0], [1, 0, 0], (64, 64, 64),
                                                    np.eye(4)), atol=1e-12)


def test_arrow_buttons(state):
    assert manual.ARROW_BUTTONS["pushbutton5"] == ("rot", 2, 1)
    manual.arrow_button(state, "Trans3L")
    manual.arrow_button(state, "pushbutton5", ("shift",))
    manual.arrow_button(state, "Rot1R")
    assert state.gui.trans == ["0", "0", "-1"]
    assert state.gui.rot == ["1", "10", "0"]


# ----------------------------------------------------------------------------------------------
# orientation, sliders, toggles, title
# ----------------------------------------------------------------------------------------------
def test_radio_buttons_follow_the_permutation_matrix(state):
    # a volume whose first dimension runs front-back, second up-down, third left-right
    state.volume_permutation = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=float)
    state.vol_size = (100, 120, 80)
    state.coords = [5, 6, 7]
    manual.sagittal_radio_button(state)
    assert state.slice_orientation == 3 and state.gui.orientation == "sagittal"
    assert state.gui.slice_max == 80 and state.gui.slice_min == 1
    assert state.gui.slice_step == (1 / 79, 10 / 79)
    manual.coronal_radio_button(state)
    assert state.slice_orientation == 1 and state.gui.slice_max == 100
    manual.axial_radio_button(state)
    assert state.slice_orientation == 2 and state.gui.slice_max == 120
    assert state.refreshes == 3


def test_slice_slider_rounds_as_matlab(state):
    state.slice_orientation = 2
    manual.slice_slider(state, 2.5)
    assert state.coords == [1, 3, 1]
    manual.slice_slider(state, 7.49)
    assert state.coords == [1, 7, 1]
    assert state.refreshes == 2


def test_single_slice_step_is_matlabs_infinity(state):
    manual.set_n_slices(state, 1)
    assert state.gui.slice_step == (np.inf, np.inf)


def test_toggles_and_alpha(state):
    manual.transparency_slider(state, 0.25)
    manual.overlay_button(state, False)
    manual.transpose_button(state, True)
    manual.flip_button(state, True)
    manual.flip_button(state)
    g = state.gui
    assert (g.alpha, g.overlay, g.transpose, g.flip) == (0.25, False, True, True)
    assert state.refreshes == 5


def test_title(state):
    assert manual.set_align_title(state) == "mrAlign: (none) -> (none)"
    state.volume_path = "/a/b/vol.nii"
    state.inplane_path = "/c/inp.img"
    assert manual.set_align_title(state) == "mrAlign: inp.img -> vol.nii"
    assert state.gui.title == "mrAlign: inp.img -> vol.nii"


# ----------------------------------------------------------------------------------------------
# Manual Alignment menu
# ----------------------------------------------------------------------------------------------
FLIPS = {
    manual.flip_x: lambda sz: [[-1, 0, 0, sz[0]], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
    manual.flip_y: lambda sz: [[1, 0, 0, 0], [0, -1, 0, sz[1]], [0, 0, 1, 0], [0, 0, 0, 1]],
    manual.flip_z: lambda sz: [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, sz[2]], [0, 0, 0, 1]],
    manual.swap_xy: lambda sz: [[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
    manual.swap_yz: lambda sz: [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]],
    manual.swap_xz: lambda sz: [[0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1]],
}


@pytest.mark.parametrize("fn", list(FLIPS), ids=lambda f: f.__name__)
def test_flips_and_swaps_fold_the_manual_alignment_in(state, fn):
    state.inplane_size = (40, 36, 12)
    state.xform = np.array([[2, 0, 0, 1], [0, 2, 0, 2], [0, 0, 3, 3], [0, 0, 0, 1.0]])
    manual.rot_y(state, "5")
    manual.trans_x(state, "2")
    gui = state.gui_xform.copy()
    before = state.xform.copy()
    fn(state)
    want = gui @ before @ np.array(FLIPS[fn](state.inplane_size), dtype=float)
    np.testing.assert_allclose(state.xform, want, atol=1e-12)
    assert state.gui.rot == ["0", "0", "0"] and state.gui.trans == ["0", "0", "0"]
    np.testing.assert_allclose(state.gui_xform, np.eye(4), atol=1e-15)


def test_identity_needs_both_images(state, headless_ui):
    manual.initialize_identity(state)
    assert headless_ui.warnings == ["(mrAlignGUI) Load source and destination"]


def test_identity_is_the_voxel_size_ratio(state, headless_ui):
    loaded(state)
    manual.rot_x(state, "30")
    manual.initialize_identity(state)
    np.testing.assert_allclose(state.xform, np.diag([2.0, 2.0, 3.0, 1.0]), atol=1e-15)
    assert state.gui.rot == ["0", "0", "0"] and state.xform_is_rigid_body
    assert headless_ui.calls_to("ask_question") == []        # same handedness: no question


def test_identity_asks_on_a_handedness_mismatch(state, headless_ui):
    loaded(state, inp_det=-1)
    manual.initialize_identity(state)                          # headless: 'Do nothing'
    (q,) = headless_ui.calls_to("ask_question")
    assert q.args == (manual.IDENTITY_QUESTION, ["Flip X", "Do nothing"], "Do nothing")
    assert manual.IDENTITY_QUESTION == (
        "It seems that one of the axes of this source has been previously flipped in order for "
        "the data to be in right-handed space. Setting the transformation matrix to identity "
        "will undo this. You should flip one axis before continuing. What do you want to do ?")
    np.testing.assert_allclose(state.xform, np.diag([2.0, 2.0, 3.0, 1.0]))


@pytest.mark.parametrize("matlab", [False, True])
def test_identity_flip_x(state, monkeypatch, headless_ui, matlab):
    loaded(state, vol_det=-1)
    manual.rot_z(state, "20")
    manual.trans_y(state, "3")
    old_gui = state.gui_xform.copy()
    monkeypatch.setattr(headless_ui, "ask_question", lambda q, c, d=None: "Flip X")
    manual.initialize_identity(state, matlab=matlab)
    ident = np.diag([2.0, 2.0, 3.0, 1.0])
    flip = np.array([[-1, 0, 0, 40], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
    want = (old_gui @ ident @ flip) if matlab else (ident @ flip)
    np.testing.assert_allclose(state.xform, want, atol=1e-12)
    assert state.gui.rot == ["0", "0", "0"] and state.gui.trans == ["0", "0", "0"]


def test_identity_ignores_mismatch_without_sform_codes(state, headless_ui):
    loaded(state, inp_det=-1)
    state.inplane_hdr.sform_code = 0.0
    manual.initialize_identity(state)
    assert headless_ui.calls_to("ask_question") == []


def test_set_sform_dialog_rows(state, headless_ui):
    assert manual.set_sform_params_info(state) == []
    assert manual.set_sform(state) is None
    assert headless_ui.calls_to("params_dialog") == []        # empty paramsInfo: no dialog
    loaded(state)
    state.xform = np.diag([2.0, 2.0, 3.0, 1.0])
    manual.trans_x(state, "1")
    rows = manual.set_sform_params_info(state)
    assert [r[0] for r in rows] == ["destQform", "destSform", "srcQform", "srcSform"]
    assert [any(isinstance(x, str) and x == "editable=0" for x in r) for r in rows] == \
        [True, True, True, False]
    np.testing.assert_allclose(rows[3][1],
                               state.volume_hdr.sform44 @ state.gui_xform @ state.xform)


def test_set_sform_sets_the_header_in_memory_and_the_xform(state, headless_ui):
    loaded(state)
    state.xform = np.diag([2.0, 2.0, 3.0, 1.0])
    manual.rot_x(state, "10")
    src = state.volume_hdr.sform44 @ state.gui_xform @ state.xform
    before = state.inplane_hdr
    manual.set_sform(state)                                    # headless OK: srcSform unedited
    (call,) = headless_ui.calls_to("params_dialog")
    assert call.args[0] == "Set sform of source directly" and call.kwargs["modal"]
    np.testing.assert_allclose(state.inplane_hdr.sform44, src)
    assert before.sform44 is not state.inplane_hdr.sform44     # (a new header, srows untouched)
    np.testing.assert_allclose(state.xform, np.linalg.solve(state.volume_hdr.sform44, src),
                               atol=1e-12)
    assert state.gui.rot == ["0", "0", "0"]
    new = np.diag([1.0, 1.0, 1.0, 1.0])
    manual.set_sform(state, src_sform=new)
    np.testing.assert_allclose(state.xform, np.linalg.solve(state.volume_hdr.sform44, new))


def test_set_sform_without_destination_changes_nothing(state, headless_ui):
    loaded(state)
    state.volume_hdr = None
    rows = manual.set_sform_params_info(state)
    assert [r[0] for r in rows] == ["srcQform"]
    x = state.xform.copy()
    assert manual.set_sform(state) is None
    assert np.array_equal(state.xform, x)


def test_set_source_to_destination(state, headless_ui):
    assert manual.set_source_to_destination(state) is None
    assert headless_ui.calls_to("params_dialog") == []
    loaded(state)
    state.xform = np.diag([2.0, 2.0, 3.0, 1.0])
    manual.trans_z(state, "4")
    want = state.gui_xform @ state.xform
    manual.set_source_to_destination(state)
    (call,) = headless_ui.calls_to("params_dialog")
    assert call.args[0] == "Set xfrom of source to dest"
    np.testing.assert_allclose(state.xform, want)
    assert state.gui.trans == ["0", "0", "0"]
    manual.set_source_to_destination(state, xform=np.eye(4) * 2)
    np.testing.assert_allclose(state.xform, np.eye(4) * 2)


# ----------------------------------------------------------------------------------------------
# Compute Alignment menu
# ----------------------------------------------------------------------------------------------
def test_initialize_from_headers(state, headless_ui):
    assert manual.initialize_from_qform(state) is None
    assert headless_ui.warnings == ["(mrAlignGUI) Need to load both src and dest images"]
    loaded(state)
    state.inplane_hdr.sform44 = state.inplane_hdr.sform44 + np.diag([0, 0, 0, 0.0])
    state.inplane_hdr.sform44 = np.array(state.inplane_hdr.sform44)
    state.inplane_hdr.sform44[0, 3] += 5
    manual.rot_x(state, "3")
    manual.initialize_from_qform(state)
    np.testing.assert_allclose(state.xform, np.linalg.solve(state.volume_hdr.qform44,
                                                            state.inplane_hdr.qform44))
    assert state.gui.rot == ["0", "0", "0"]
    manual.initialize_from_sform(state)
    np.testing.assert_allclose(state.xform, np.linalg.solve(state.volume_hdr.sform44,
                                                            state.inplane_hdr.sform44))
    state.volume_hdr.qform_code = 0.0
    state.inplane_hdr.sform_code = 0.0
    manual.initialize_from_qform(state)
    manual.initialize_from_sform(state)
    assert headless_ui.warnings[-2:] == ["(mrAlignGUI) Volume qform_code is not set.",
                                         "(mrAlignGUI) Inplanes sform_code is not set."]


def test_initialize_from_empty_qform_is_matlabs_error(state):
    loaded(state)
    state.volume_hdr.qform44 = None
    with pytest.raises(MatlabError, match="No alignment information in the volume header."):
        manual.initialize_from_qform(state)


def test_crop_without_source(state, headless_ui):
    state.crop = np.ones((2, 3))
    assert manual.crop_inplanes(state) is None
    assert headless_ui.warnings == ["(selectCropRegion) The source volume is empty"]
    assert state.crop is None


def test_crop_is_set_when_the_selector_finishes(state, headless_ui):
    state.inplanes = np.random.default_rng(1).random((20, 18, 6))
    sel = manual.crop_inplanes(state)
    assert sel is not None and headless_ui.figures[-1].spec is not None
    assert state.crop is None
    sel._finish(np.array([[2, 3, 1], [10, 12, 4]]))          # what the clicks end with
    np.testing.assert_array_equal(state.crop, [[2, 3, 1], [10, 12, 4]])
    sel2 = manual.crop_inplanes(state)
    sel2.handle.window_closed()                               # closed: the crop is kept
    np.testing.assert_array_equal(state.crop, [[2, 3, 1], [10, 12, 4]])
    manual.reset_crop(state)
    assert state.crop is None


def test_crop_is_not_set_when_the_source_changed_meanwhile(state, headless_ui):
    """The selector is asynchronous: a source loaded while it is open must not get the old
    source's region (nor Cancel's whole-volume region); a source loaded again from the same
    file is another array, so it counts as changed too."""
    changed = ("(mrAlignGUI) The source changed while the crop region was being selected: crop "
               "not set")
    rng = np.random.default_rng(2)
    state.inplanes = rng.random((20, 18, 6))
    state.crop = np.array([[1.0, 1, 1], [5, 5, 5]])
    sel = manual.crop_inplanes(state)
    state.inplanes = rng.random((24, 22, 8))                  # File > Load Source meanwhile
    sel._finish(np.array([[2, 3, 1], [10, 12, 4]]))
    np.testing.assert_array_equal(state.crop, [[1, 1, 1], [5, 5, 5]])   # (as it was)
    assert headless_ui.warnings == [changed]
    # closing the selector after a change sets nothing and says nothing
    sel2 = manual.crop_inplanes(state)
    state.inplanes = state.inplanes.copy()
    sel2.handle.window_closed()
    assert headless_ui.warnings == [changed]
    # the same source all along: set
    sel3 = manual.crop_inplanes(state)
    sel3._finish(np.array([[3, 4, 2], [11, 13, 5]]))
    np.testing.assert_array_equal(state.crop, [[3, 4, 2], [11, 13, 5]])
    assert headless_ui.warnings == [changed]


def test_stop_computing(state, headless_ui):
    manual.stop_computing(state)
    assert headless_ui.warnings == ["(mrAlignGUI) No Alignment Computation is running"]
    assert not state.stop_computing_alignment
    state.currently_computing_alignment = True
    manual.stop_computing(state)
    assert state.stop_computing_alignment
    assert headless_ui.warnings[-1] == ("(mrAlignGUI) Cancelling alignment computation. This "
                                        "might take some time. Please wait...")


def test_undo_last_alignment(state, headless_ui):
    assert manual.undo_last_alignment(state) is None
    assert headless_ui.warnings == ["(mrAlignGUI) There is no stored alignment"]
    state.xform = np.eye(4) * 3
    state.old_xform = np.diag([2.0, 2.0, 2.0, 1.0])
    state.old_gui_rotation = np.array([1.23456, 0, -2])
    state.old_gui_translation = np.array([0.5, 0, 1])
    manual.undo_last_alignment(state)
    np.testing.assert_allclose(state.xform, np.diag([2.0, 2.0, 2.0, 1.0]))
    assert state.old_xform is None and state.old_gui_rotation is None
    assert state.old_gui_translation is not None                # (MATLAB's misspelled clear)
    assert state.gui.rot == ["1.2346", "0", "-2"] and state.gui.trans == ["0.5", "0", "1"]
    # guiXform is read back from num2str's text, as getGuiXform does
    np.testing.assert_allclose(state.gui_xform,
                               matlab_get_gui_xform([0.5, 0, 1], [1.2346, 0, -2], (64, 64, 64),
                                                    state.xform), atol=1e-12)


@pytest.mark.parametrize("option,attr", [("robust", "robust_alignment"),
                                         ("rigid", "rigid_body_alignment"),
                                         ("reverse", "reverse_contrast_alignment"),
                                         ("ignore", "ignore_zero_voxels"),
                                         ("display", "display_alignment_steps")])
def test_set_alignment_option(state, option, attr):
    manual.set_alignment_option(state, option, {option: 0})
    assert getattr(state, attr) is False
    manual.set_alignment_option(state, option, MatStruct(**{option: 1.0}))
    assert getattr(state, attr) is True
    manual.set_alignment_option(state, "other", {"other": 1})


MATLAB_ADVANCED = [
    ("identity", "pushbutton", "Set Alignment to Identity",
     "Sets the transformation to dentiy, taking into account differences in voxel sizes between "
     "the source and destination volumes."),
    ("qform", "pushbutton", "Initialize Alignment from Header Qform",
     "Sets the transformation to the qform matrix of the NIFTI header. This will revert back to "
     "the original alignment of the volumes right off the scanner."),
    ("sform", "pushbutton", "Initialize Alignment from Header Sform",
     "Sets the transformation to the sform matrix of the NIFTI header. This will revert back to "
     "the last saved alignment."),
    ("set", "pushbutton", "Set Crop Region",
     "Sets a 3D box in the source volume that constrains the alignment estimation. Voxels "
     "outside this box are ignored in the motion estimation"),
    ("reset", "pushbutton", "Reset Crop Region", "Resets the 3D box to the whold source volume."),
    ("robust", "checkbox", "Robust Alignment",
     "Uses robust non-linear iterative motion estimation algorithm."),
    ("rigid", "checkbox", "Rigid-body Alignment",
     "Restricts the search space to rigid transformations (=6 degrees of freedom). If unchecked, "
     "an additional parameter of scaling is estiamting (7DOF)"),
    ("reverse", "checkbox", "Reverse Contrast (T2*)",
     "Reverses the source image contrast and treats the voxel values as periodic (phases of "
     "complex number on the unit circle). This is used mainly to align high-resolution "
     "T2(*)-weighted images to T1-weighted images"),
    ("ignore", "checkbox", "Ignore Zero Voxels",
     "Ignores voxels that are exactly 0 in the source and destination volumes"),
    ("display", "checkbox", "Display Alignment Steps",
     "Displays the new alignment in the main window at each iteration of the computation"),
    ("coarse", "pushbutton", "Compute Coarse Alignment",
     "Downsamples the images to a minimum of 3 mm resolution in all dimensions (2mm for reverse "
     "contrast) and computes the alignment"),
    ("fine", "pushbutton", "Compute Fine Alignment",
     "Computes the alignment at the native volume resolution (to a 1mm minimum voxels; .5 for "
     "reverse contrast)"),
    ("stop", "pushbutton", "Stop Computing", "Stops the current computation"),
    ("undo", "pushbutton", "Undo Last Alignment",
     "Undoes the last computed alignment and restore any manual alignment pre-existing to this "
     "alignment computation."),
]


def test_advanced_menu_rows_are_matlabs(state):
    from mrpytools.core.paramsinfo import parse_params_info
    params = parse_params_info(manual.advanced_alignment_params_info(state))
    got = [(p.name, p.kind, p.button_string, p.description) for p in params]
    assert got == MATLAB_ADVANCED
    defaults = {p.name: p.default for p in params if p.kind == "checkbox"}
    assert defaults == {"robust": 1, "rigid": 1, "reverse": 0, "ignore": 1, "display": 1}
    assert {p.name: p.callback_arg for p in params if p.kind == "checkbox"} == \
        {n: n for n in ("robust", "rigid", "reverse", "ignore", "display")}


def test_advanced_menu_buttons_run_their_commands(state, headless_ui, monkeypatch):
    from mrpytools.core.paramsinfo import parse_params_info
    calls = []
    info = manual.advanced_alignment_params_info(
        state, compute=lambda res: calls.append(("compute", res)),
        stop=lambda: calls.append(("stop",)))
    for name in ("identity", "qform", "sform", "undo"):
        monkeypatch.setattr(manual, {"identity": "initialize_identity",
                                     "qform": "initialize_from_qform",
                                     "sform": "initialize_from_sform",
                                     "undo": "undo_last_alignment"}[name],
                            lambda st, *a, _n=name, **k: calls.append((_n,)))
    buttons = {p.name: p for p in parse_params_info(info) if p.kind == "pushbutton"}
    for name in ("identity", "qform", "sform", "coarse", "fine", "stop", "undo"):
        buttons[name].callback()                      # (the dialog calls fn() for a push button)
    assert calls == [("identity",), ("qform",), ("sform",), ("compute", "coarse"),
                     ("compute", "fine"), ("stop",), ("undo",)]
    state.crop = np.ones((2, 3))
    buttons["reset"].callback()
    assert state.crop is None


def test_advanced_menu_checkboxes_set_the_options(state):
    info = manual.advanced_alignment_params_info(state)
    fields = FieldCallbacks(info)                    # what QtUI's modeless dialog calls
    values = {"robust": 1, "rigid": 0, "reverse": 1, "ignore": 1, "display": 1}
    changed = fields(values)
    assert sorted(changed) == ["reverse", "rigid"]
    assert state.rigid_body_alignment is False and state.reverse_contrast_alignment is True
    assert state.robust_alignment is True


def test_advanced_menu_is_modeless(state, headless_ui):
    assert manual.advanced_alignment_menu(state) is None
    (call,) = headless_ui.calls_to("params_dialog")
    assert call.args[0] == "Advanced Alignment Menu" and call.kwargs["modal"] is False


def test_coarse_and_fine_use_the_compute_hook(state):
    got = []
    manual.coarse_alignment(state, compute=got.append)
    manual.fine_alignment(state, compute=got.append)
    assert got == ["coarse", "fine"]


def test_default_compute_is_compute_alignment(state, monkeypatch):
    import types
    import sys
    fake = types.ModuleType("mrpytools.align.compute")
    seen = []
    fake.compute_alignment = lambda st, res, **k: seen.append((st, res)) or "done"
    monkeypatch.setitem(sys.modules, "mrpytools.align.compute", fake)
    import mrpytools.align as pkg
    monkeypatch.setattr(pkg, "compute", fake, raising=False)
    assert manual.coarse_alignment(state) == "done"
    assert seen == [(state, "coarse")]


# ----------------------------------------------------------------------------------------------
# mldivide
# ----------------------------------------------------------------------------------------------
def test_mldivide_matches_solve(headless_ui):
    a = np.array([[2.0, 1, 0, 3], [0, 3, 1, 1], [1, 0, 4, 2], [0, 0, 0, 1]])
    b = np.diag([1.0, 2, 3, 1])
    np.testing.assert_array_equal(manual.mldivide(a, b), np.linalg.solve(a, b))
    assert headless_ui.warnings == []


def test_mldivide_singular_warns_and_gives_inf_nan(headless_ui):
    a = np.diag([1.0, 0.0, 1.0, 1.0])
    out = manual.mldivide(a, np.eye(4))
    assert headless_ui.warnings == ["Matrix is singular to working precision."]
    assert not np.all(np.isfinite(out))
    assert np.isinf(out[1, 1]) and np.isnan(out[0, 1])       # (reference BLAS's dtrsm)
    np.testing.assert_array_equal(out[:, [0, 2, 3]], np.eye(4)[:, [0, 2, 3]])
    # a non-singular system through the same routine gives solve's answer
    a = np.array([[0.0, 2, 1, 0], [1, 1, 0, 2], [3, 0, 1, 1], [0, 0, 0, 1]])
    b = np.arange(16.0).reshape(4, 4)
    np.testing.assert_allclose(manual._lu_solve_with_zero_pivots(a, b), np.linalg.solve(a, b),
                               atol=1e-12)


def test_mldivide_close_to_singular_warns(headless_ui):
    a = np.diag([1.0, 1e-17, 1.0, 1.0])
    manual.mldivide(a, np.eye(4))
    assert headless_ui.warnings[0].startswith("Matrix is close to singular or badly scaled. "
                                              "Results may be inaccurate. RCOND = ")


def test_menu_commands_cover_the_menus():
    """Every menu item of mrAlignGUI.fig is ported by a module of the package (the Check
    Alignment and Talairach menus: align/checkfig.py and align/talairach.py); the items the .fig
    does not have (state.PORT_ONLY_TAGS: Compute Alignment with > a program) are
    align/external.py's."""
    from mrpytools.align import external, fileops, session_export
    from mrpytools.align.state import MENU_TAGS, PORT_ONLY_TAGS
    tags = {t for _m, (_l, items) in MENU_TAGS.items() for t, *_ in items}
    submenus = {"importMenu", "exportMenu", "externalAlignmentMenu"}
    others = {"showMosaicMenuItem", "jointHistogramMenuItem", "setTalXform"}
    mine = set(manual.MENU_COMMANDS) | set(fileops.MENU_COMMANDS) | set(session_export.MENU_COMMANDS)
    assert tags - submenus - others - PORT_ONLY_TAGS == mine
    assert set(external.MENU_COMMANDS) == PORT_ONLY_TAGS - submenus
    assert {t for t, *_ in MENU_TAGS["externalAlignmentMenu"][1]} == set(external.MENU_COMMANDS)
    for table in (manual.MENU_COMMANDS, fileops.MENU_COMMANDS, session_export.MENU_COMMANDS,
                  external.MENU_COMMANDS):
        assert all(callable(fn) for fn in table.values())
