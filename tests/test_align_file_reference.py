"""Compare align/manual.py, fileops.py and session_export.py with MATLAB's mrAlign callbacks:
validation/mralignfile_check.m's reference (suite 'mralignfile'). Each test replays one of the
check script's cases on the very files MATLAB wrote (their bytes are in the reference) with the
same answers to the same dialogs, then compares ALIGN, the window's controls, the warnings and
the files written. Where the port fixes a MATLAB failure or data error (docs/differences.md,
"mrAlign: File, Manual Alignment and Compute Alignment menus, ..."), the test checks that MATLAB
fails / does what the port's ``matlab=True`` does, and that the default does the documented fix.
Where an older mralignfile_check recorded a case wrongly, the test skips with a message saying
that a re-run of mralignfile_check is needed."""

import os

import numpy as np
import pytest

from _reference import reference
from mrpytools.align import fileops, manual, session_export
from mrpytools.align.state import new_state
from mrpytools.core.mlr import close_session, mlr
from mrpytools.core.paramsinfo import defaults_of, parse_params_info
from mrpytools.io import matfile, nifti
from mrpytools.io.matfile import MatStruct, MatStructArray, is_empty

pytestmark = [pytest.mark.matlab_reference("mralignfile"),
              pytest.mark.filterwarnings("ignore::UserWarning")]


@pytest.fixture(scope="module")
def ref():
    import _reference
    if "mralignfile" not in _reference.active_suites():        # (until tests/_reference.py has it)
        pytest.skip("MATLAB reference suite 'mralignfile' is not registered in tests/_reference.py")
    return reference("mralignfile")


# ----------------------------------------------------------------------------------------------
# reading the reference
# ----------------------------------------------------------------------------------------------
def items(x) -> list:
    """A MATLAB cell or struct array as a list (a 1x1 struct as [it], [] as [])."""
    if x is None:
        return []
    if isinstance(x, MatStruct):
        return [x]
    if isinstance(x, MatStructArray):
        return list(x)
    if isinstance(x, np.ndarray) and x.dtype == object:
        return list(x.ravel(order="F"))
    if isinstance(x, (list, tuple)):
        return list(x)
    if isinstance(x, np.ndarray) and x.size == 0:
        return []
    return [x]


def text(x) -> str:
    if x is None or (not isinstance(x, str) and is_empty(x)):
        return ""
    return str(x)


def raw(x) -> bytes:
    return np.asarray(x, dtype=np.uint8).ravel(order="F").tobytes()


def num(x):
    return None if x is None or is_empty(x) else np.asarray(x, dtype=float)


def bcase(ref, label):
    return ref.B[label]


def ccase(ref, label):
    return ref.C[label]


def out_file(c, name):
    """A file a case wrote (c.files), or None when it did not exist."""
    for e in items(c.files):
        if text(e.name).replace("\\", "/") == name and float(np.ravel(e.exists)[0]):
            return raw(e.bytes)
    return None


def write_files(entries, d):
    for e in items(entries):
        p = os.path.join(d, text(e.name))
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(raw(e.bytes))


def input_bytes(ref, name):
    for e in items(ref.inputs):
        if text(e.name) == name:
            return raw(e.bytes)
    raise KeyError(name)


def mat_from_bytes(b, tmp_path, name="x.mat"):
    p = tmp_path / name
    p.write_bytes(b)
    return matfile.loadmat(p)


def matlab_warnings(c, ref, replay):
    """The case's mrWarnDlg texts with MATLAB's folders put in ours."""
    out = []
    for w in items(c.warnings):
        w = text(w).replace(text(ref.inDir), replay.d)
        out.append(w)
    return out


def failed_in(c, *names):
    """MATLAB's case failed where the port says it does: an error was recorded and its stack
    (``name:line`` per frame, mralignfile_check's stackText) names each of ``names`` -- the
    callback or function that fails (a local function of mrAlignGUI.m appears as
    'mrAlignGUI>name'), not only some error anywhere (a stand-in, the check script)."""
    err, stack = text(c.error), text(c.get("stack"))
    assert err != "", f"MATLAB did not fail in {names}"
    frames = [line.rsplit(":", 1)[0] for line in stack.splitlines() if line.strip()]
    for n in names:
        assert any(f == n or f.endswith(">" + n) for f in frames), (n, err, frames)


# ----------------------------------------------------------------------------------------------
# the replay: the check script's case functions, with the port
# ----------------------------------------------------------------------------------------------
class Replay:
    def __init__(self, ref, tmp_path, ui, monkeypatch):
        self.d = str(tmp_path / "in")
        os.makedirs(self.d)
        write_files(ref.inputs, self.d)
        self.tmp = tmp_path
        self.state = new_state()
        self.ui = ui
        self.mp = monkeypatch
        self._answers = []
        self._params = []
        self._lists = []
        monkeypatch.setattr(ui, "ask_question", self._ask)
        monkeypatch.setattr(ui, "params_dialog", self._dialog)
        monkeypatch.setattr(ui, "select_from_list", self._list)

    def path(self, name):
        return os.path.join(self.d, name)

    # dialogs answered as the stand-ins answer them
    def _ask(self, question, choices, default=None):
        self.ui._record("ask_question", question, list(choices), default)
        return self._answers.pop(0) if self._answers else default

    def _dialog(self, title, info, defaults=None, **k):
        self.ui._record("params_dialog", title, info=info, **k)
        if k.get("modal") is False or not info:
            return None
        vals = defaults_of(parse_params_info(info))
        vals.update(defaults or {})
        if self._params:
            a = self._params.pop(0)
            if a == "cancel":
                return None
            if isinstance(a, dict):
                vals.update(a)
        return vals

    def _list(self, title, items_, preselected=None, **k):
        self.ui._record("select_from_list", title, list(items_), list(preselected or []))
        return self._lists.pop(0) if self._lists else None

    def answers(self, *a):
        self._answers = list(a)

    def params(self, *a):
        self._params = list(a)

    def lists(self, *a):
        self._lists = list(a)

    # the case functions
    def load_vol(self, name, **k):
        self.ui.calls.clear()
        return fileops.load_vol(self.state, self.path(name), **k)

    def setup_pair(self, inp, **k):
        self.load_vol("vol.nii", **k)
        return fileops.load_inplane(self.state, self.path(inp), **k)

    def set_fields(self, trans, rot):
        self.state.gui.trans = list(trans)
        self.state.gui.rot = list(rot)
        manual.trans_x(self.state)

    def fields_case(self):
        self.setup_pair("inp.nii")
        self.set_fields(("1.5", "0", "0"), ("0", "0", "4"))


@pytest.fixture
def rp(ref, tmp_path, headless_ui, monkeypatch):
    r = Replay(ref, tmp_path, headless_ui, monkeypatch)
    yield r
    close_session()


def check_state(cs, st, *, what=("xform", "guiXform", "sizes", "orientation", "gui"), tol=1e-10):
    """ALIGN and the controls as MATLAB recorded them (cs) against the port's state."""
    if "xform" in what:
        np.testing.assert_allclose(st.xform, num(cs.xform), rtol=0, atol=tol)
    if "guiXform" in what:
        np.testing.assert_allclose(st.gui_xform, num(cs.guiXform), rtol=0, atol=tol)
    if "sizes" in what:
        np.testing.assert_array_equal(np.asarray(st.vol_size, float), num(cs.volSize).ravel())
        np.testing.assert_array_equal(np.asarray(st.inplane_size, float),
                                      num(cs.inplaneSize).ravel())
        for mine, theirs in ((st.volume_voxel_size, cs.get("volumeVoxelSize")),
                             (st.inplane_voxel_size, cs.get("inplaneVoxelSize"))):
            if num(theirs) is None:
                assert mine is None
            else:
                np.testing.assert_allclose(np.ravel(mine), num(theirs).ravel(), atol=0)
    if "orientation" in what:
        assert st.slice_orientation == int(num(cs.sliceOrientation).ravel()[0])
        np.testing.assert_array_equal(np.asarray(st.coords, float), num(cs.coords).ravel())
    if "gui" in what:
        g = cs.gui
        assert st.gui.trans == [text(t) for t in items(g.trans)]
        assert st.gui.rot == [text(t) for t in items(g.rot)]
        assert st.gui.title == text(g.name)
        assert st.gui.slice_min == float(g.slider.min)
        assert st.gui.slice_max == float(g.slider.max)
        np.testing.assert_allclose(st.gui.slice_step, num(g.slider.step).ravel())
        for tag in ("setTalXform", "exportTal2Session", "setBaseCoordinateFrameMenuItem",
                    "loadSourceAsDestination"):
            assert st.gui.menu_enabled[tag] == (text(g.enable[tag]) == "on"), tag


# ----------------------------------------------------------------------------------------------
# A. getGuiXform, setAlignGUI, getAlignGUI, the arrows
# ----------------------------------------------------------------------------------------------
def test_gui_xform(ref):
    a = ref.A
    assert text(a.error) == "", text(a.get("stack"))
    for g in items(a.gui):
        s = new_state()
        s.inplane_size = tuple(num(g.inplaneSize).ravel())
        s.xform = num(g.xform)
        s.gui.set_values("trans", num(g.trans).ravel())
        s.gui.set_values("rot", num(g.rot).ravel())
        assert s.gui.trans == [text(t) for t in items(g.transText)]
        assert s.gui.rot == [text(t) for t in items(g.rotText)]
        np.testing.assert_allclose(manual.get_gui_xform(s), num(g.guiXform), rtol=0, atol=1e-12)


def test_num2str_texts(ref):
    s = new_state()
    s.gui.set_values("trans", num(ref.A.num2strValues).ravel())
    assert s.gui.trans == [text(t) for t in items(ref.A.num2strTexts)]


def test_str2double_of_odd_texts(ref):
    """getAlignGUI's str2double (NaN -> 0) -- align/state.py AlignGui.get_values --, and
    str2double's own values (NaN kept: mlab.str2double) where the reference has them (A.oddRaw,
    recorded since mralignfile_check of 2026-12-01 together with more hexadecimal / binary
    texts). R2025b reads '0x10' as 16."""
    from mrpytools import mlab
    s = new_state()
    texts = [text(t) for t in items(ref.A.oddTexts)]
    got, want = [], []
    for t, v in zip(texts, num(ref.A.oddValues).ravel()):
        s.gui.trans = [t, "0", "0"]
        got.append(float(s.gui.get_values("trans")[0]))
        want.append(float(v))
    assert got == want, [x for x in zip(texts, got, want) if x[1] != x[2]]
    if ref.A.get("oddRaw") is not None:
        theirs = num(ref.A.oddRaw).ravel()
        mine = np.array([mlab.str2double(t) for t in texts], dtype=float)
        assert np.array_equal(mine, theirs, equal_nan=True), \
            [x for x in zip(texts, mine, theirs) if not (x[1] == x[2] or np.isnan(x[1:]).all())]


def test_complex_field(ref, rp):
    """A complex number in a field: MATLAB's str2double gives it (as mlab.str2double does) and
    getGuiXform's matrix is complex; MATLAB stores it in ALIGN.guiXform and its redraw fails
    (case fieldsComplex: interp3's 'Input coordinates must be real.' in transformInplanes, from
    refreshAlignDisplay in transX_Callback). The port uses its real part (docs: differences)."""
    from mrpytools import mlab
    a = ref.A
    assert complex(np.ravel(np.asarray(a.complexValue))[0]) == mlab.str2double(text(a.complexText))
    theirs = np.asarray(a.complexGuiXform)
    assert np.iscomplexobj(theirs) and np.any(theirs.imag != 0)
    s = new_state()
    s.gui.trans = [text(a.complexText), "0", "0"]
    np.testing.assert_allclose(manual.get_gui_xform(s), theirs.real, atol=1e-12)
    c = bcase(ref, "fieldsComplex")
    assert "Input coordinates must be real." in text(c.error)
    failed_in(c, "transX_Callback", "refreshAlignDisplay", "transformInplanes")
    assert np.iscomplexobj(np.asarray(c.state.guiXform))
    rp.setup_pair("inp.nii")
    rp.set_fields(("1+2i", "0", "0"), ("0", "0", "0"))
    np.testing.assert_allclose(rp.state.gui_xform, np.real(np.asarray(c.state.guiXform)),
                               atol=1e-10)
    assert rp.state.gui.trans == [text(t) for t in items(c.state.gui.trans)]


def test_arrow_buttons(ref):
    s = new_state()
    for tag in ("Trans3L", "pushbutton5", "Rot1R"):
        manual.arrow_button(s, tag)
    assert s.gui.trans == [text(t) for t in items(ref.A.arrowTrans)]
    assert s.gui.rot == [text(t) for t in items(ref.A.arrowRot)]
    np.testing.assert_allclose(s.gui_xform, num(ref.A.arrowGuiXform), atol=1e-12)


# ----------------------------------------------------------------------------------------------
# B. loads
# ----------------------------------------------------------------------------------------------
def test_load_vol(ref, rp):
    c = bcase(ref, "loadVol")
    assert text(c.error) == ""
    rp.load_vol("vol.nii")
    check_state(c.state, rp.state)
    np.testing.assert_allclose(rp.state.volume_clip, num(c.state.volumeClip).ravel(), atol=1e-9)
    np.testing.assert_allclose(rp.state.volume_permutation, num(c.state.volumePermutation),
                               atol=1e-12)
    assert rp.ui.warnings == matlab_warnings(c, ref, rp)
    assert text(rp.state.vol_base.name) == text(c.state.volBase.name)
    np.testing.assert_array_equal(rp.state.vol_base.vol2mag, num(c.state.volBase.vol2mag))


def test_load_inplane(ref, rp):
    c = bcase(ref, "loadInplane")
    assert text(c.error) == ""
    rp.setup_pair("inp.nii")
    check_state(c.state, rp.state)
    np.testing.assert_allclose(rp.state.inplanes_clip, num(c.state.inplanesClip).ravel(),
                               atol=1e-9)
    np.testing.assert_allclose(rp.state.xform_ic_correction, num(c.state.xformICCorrection),
                               atol=1e-12)
    assert rp.ui.warnings == matlab_warnings(c, ref, rp)


@pytest.mark.parametrize("label,name", [("volTal", "volTal.nii"), ("volMat", "volMat.nii"),
                                        ("volCode0", "volCode0.nii")])
def test_load_vol_variants(ref, rp, label, name):
    c = bcase(ref, label)
    assert text(c.error) == ""
    rp.load_vol(name)
    check_state(c.state, rp.state)
    assert rp.ui.warnings == matlab_warnings(c, ref, rp)
    assert text(rp.state.vol_base.name) == text(c.state.volBase.name)
    for f in ("vol2mag", "vol2tal"):
        theirs = num(c.state.volBase.get(f))
        mine = rp.state.vol_base.get(f)
        if theirs is None:
            assert mine is None or is_empty(mine)
        else:
            np.testing.assert_allclose(mine, theirs, atol=1e-6)


def test_load_vol_mat_without_base(ref, rp):
    """MATLAB fails (``base`` undefined); the port takes the .mat as no .mat."""
    c = bcase(ref, "volNoBase")
    failed_in(c, "mrAlignLoadVol")                             # ALIGN.volBase = base (undefined)
    assert rp.load_vol("volNoBase.nii")
    assert rp.state.vol_base.name == "volNoBase.nii"


def test_load_vol_single_slice(ref, rp):
    """MATLAB fails at min(coords, volSize); the port refuses."""
    c = bcase(ref, "volSingle")
    failed_in(c, "mrAlignLoadVol")                             # min(ALIGN.coords, ALIGN.volSize)
    assert rp.load_vol("volSingle.nii") is False
    assert rp.ui.warnings == ["(mrAlignGUI) Single-slice images are not supported"]


def test_load_vol_singular_sform(ref, rp):
    """A singular sform (its third row 0) does not stop MATLAB: getPermutationMatrix's inv warns
    'Matrix is singular to working precision.' in the command window -- once in each of
    mrAlignLoadVol's two calls -- and the load goes on, with the rank warning; the permutation
    matrix is the identity (inv of the diagonal 3x3 term by term, qr leaving the identity).
    The port: the same state, mrWarnDlg warnings and command-window warnings."""
    c = bcase(ref, "volSing")
    assert text(c.error) == ""
    assert rp.load_vol("volSing.nii")
    check_state(c.state, rp.state)
    assert rp.ui.warnings == matlab_warnings(c, ref, rp) == [
        "(mrAlignGUI) Volume sform is not full rank (This is probably a corrupted file"]
    np.testing.assert_array_equal(num(c.state.volumePermutation), np.eye(3))
    np.testing.assert_array_equal(rp.state.volume_permutation, num(c.state.volumePermutation))
    np.testing.assert_array_equal(rp.state.vol_base.permutationMatrix,
                                  num(c.state.volBase.permutationMatrix))
    n = text(c.printed).count("Warning: Matrix is singular to working precision.")
    assert n == 2
    assert [m for m in rp.ui.messages if "singular" in m] == \
        ["Warning: Matrix is singular to working precision."] * n


@pytest.mark.parametrize("label,answer", [("vol4dMean", {"frameNum": 0}),
                                          ("vol4dFrame", {"frameNum": 3})])
def test_load_4d(ref, rp, label, answer):
    c = bcase(ref, label)
    assert text(c.error) == ""
    rp.load_vol("vol.nii")
    rp.params(answer)
    rp.ui.calls.clear()
    fileops.load_vol(rp.state, rp.path("vol4d.nii"))
    np.testing.assert_allclose(rp.state.volume, num(c.state.volume), rtol=0, atol=1e-12)
    titles = [text(e.title) for e in items(c.log) if text(e.kind) == "params"]
    assert titles == [call.args[0] for call in rp.ui.calls_to("params_dialog")]


@pytest.mark.parametrize("matlab", [False, True])
def test_load_4d_cancel(ref, rp, matlab):
    c = bcase(ref, "vol4dCancel")
    rp.load_vol("vol.nii")
    rp.params("cancel")
    fileops.load_vol(rp.state, rp.path("vol4d.nii"), matlab=matlab)
    theirs = text(c.state.volumePath).replace(text(ref.inDir), rp.d)
    if matlab:
        assert rp.state.volume_path == theirs                   # MATLAB's half-loaded state
    else:
        assert rp.state.volume_path == rp.path("vol.nii") != theirs


@pytest.mark.parametrize("label,name", [("inpNoS", "inpNoS.nii"), ("inpNoQ", "inpNoQ.nii"),
                                        ("inp4d", "inp4d.nii"), ("inpSingle", "volSingle.nii")])
def test_load_inplane_variants(ref, rp, label, name):
    c = bcase(ref, label)
    assert text(c.error) == ""
    rp.setup_pair(name)
    check_state(c.state, rp.state)
    assert rp.ui.warnings == matlab_warnings(c, ref, rp)


def _base_fields(base) -> list:
    """A base's field names in MATLAB's order (isbase's orderfields)."""
    return sorted(base.keys(), key=lambda f: [ord(ch) for ch in f])


def test_reload_source_as_destination(ref, rp):
    """inp.nii has no .mat: MATLAB's mrAlignLoadVol sets only name / data / hdr /
    permutationMatrix of the existing ALIGN.volBase, so vol.nii's vol2mag (its qform: a canonical
    volume) survives into the new destination's base -- reproduced with matlab=True; the port's
    default gives the new destination a base of its own (vol2mag and vol2tal empty: inp.nii's
    qform and sform differ)."""
    c = bcase(ref, "reloadSource")
    assert text(c.error) == ""
    rp.setup_pair("inp.nii", matlab=True)
    fileops.load_source_as_destination(rp.state, matlab=True)
    check_state(c.state, rp.state)
    theirs, mine = c.state.volBase, rp.state.vol_base
    assert text(mine.name) == text(theirs.name)
    assert [text(f) for f in items(theirs.fieldNames)] == _base_fields(mine)
    for f in ("vol2mag", "vol2tal", "permutationMatrix", "range", "clip"):
        if num(theirs.get(f)) is None:
            assert mine.get(f) is None or is_empty(mine.get(f)), f
        else:
            np.testing.assert_allclose(np.asarray(mine.get(f), float), num(theirs.get(f)),
                                       atol=1e-9, err_msg=f)
    vol_q = nifti.read_header(rp.path("vol.nii")).qform44
    np.testing.assert_allclose(num(theirs.vol2mag), vol_q, atol=1e-6)    # the previous volume's
    # the fix
    rp.setup_pair("inp.nii")
    fileops.load_source_as_destination(rp.state)
    check_state(c.state, rp.state)
    assert rp.state.vol_base.vol2mag is None and rp.state.vol_base.vol2tal is None


def test_inplane_only_set_sform(ref, rp):
    """MATLAB's Set sform fails without a destination (volumeHdr.sform44 of []); the port shows
    the source's qform and changes nothing."""
    c = bcase(ref, "inpOnly")
    failed_in(c, "setSform_Callback")
    fileops.load_inplane(rp.state, rp.path("inp.nii"))
    assert manual.set_sform(rp.state) is None


# ----------------------------------------------------------------------------------------------
# B. Save Alignment and the files it writes
# ----------------------------------------------------------------------------------------------
def test_fields(ref, rp):
    c = bcase(ref, "fields")
    rp.fields_case()
    check_state(c.state, rp.state)


def test_save_align_matlab_bytes(ref, rp, tmp_path):
    c = bcase(ref, "saveAlign")
    assert text(c.error) == ""
    rp.fields_case()
    fileops.save_align(rp.state, matlab=True)
    with open(rp.path("inp.nii"), "rb") as f:
        mine = f.read()
    assert mine == out_file(c, "inp.nii")                      # every byte, as MATLAB writes
    theirs = mat_from_bytes(out_file(c, "inp.mat"), tmp_path)["base"]
    got = matfile.loadmat(rp.path("inp.mat"))["base"]
    assert matfile.mat_diff(theirs, got, "base") == []
    check_state(c.state, rp.state)


def test_save_align_default_changes_only_the_sform(ref, rp):
    c = bcase(ref, "saveAlign")
    rp.fields_case()
    fileops.save_align(rp.state)
    with open(rp.path("inp.nii"), "rb") as f:
        mine = f.read()
    original = input_bytes(ref, "inp.nii")
    theirs = out_file(c, "inp.nii")
    assert mine[254:256] == theirs[254:256] and mine[280:328] == theirs[280:328]
    assert mine[:254] == original[:254] and mine[328:] == original[328:]
    assert theirs[112:116] != original[112:116]                 # MATLAB resets scl_slope


def test_save_align_pair(ref, rp):
    c = bcase(ref, "saveAlignPair")
    assert text(c.error) == ""
    rp.load_vol("vol.nii")
    fileops.load_inplane(rp.state, rp.path("inpPair.img"))
    fileops.save_align(rp.state, matlab=True)
    with open(rp.path("inpPair.hdr"), "rb") as f:
        assert f.read() == out_file(c, "inpPair.hdr")           # 348 bytes: the extension gone
    with open(rp.path("inpPair.img"), "rb") as f:
        assert f.read() == out_file(c, "inpPair.img")
    write_files(ref.inputs, rp.d)
    rp.load_vol("vol.nii")
    fileops.load_inplane(rp.state, rp.path("inpPair.img"))
    fileops.save_align(rp.state)
    with open(rp.path("inpPair.hdr"), "rb") as f:
        mine = f.read()
    assert mine[348:] == b"EXTN" and mine[280:328] == out_file(c, "inpPair.hdr")[280:328]


def test_save_align_in_a_folder_with_a_blank(ref, rp):
    """MATLAB writes the header, then its eval('save <path> base') fails on the blank."""
    c = bcase(ref, "saveAlignBlank")
    failed_in(c, "saveAlignMenuItem_Callback")                 # its eval('save <path> base')
    assert out_file(c, "my dir/inp.nii") != input_bytes(ref, "inp.nii")
    assert out_file(c, "my dir/inp.mat") is None
    d = os.path.join(rp.d, "my dir")
    os.makedirs(d)
    with open(os.path.join(d, "inp.nii"), "wb") as f:
        f.write(input_bytes(ref, "inp.nii"))
    rp.load_vol("vol.nii")
    fileops.load_inplane(rp.state, os.path.join(d, "inp.nii"))
    fileops.save_align(rp.state, matlab=True)
    with open(os.path.join(d, "inp.nii"), "rb") as f:
        assert f.read() == out_file(c, "my dir/inp.nii")
    assert os.path.isfile(os.path.join(d, "inp.mat"))


def test_save_align_to_files(ref, rp):
    c = bcase(ref, "saveAlignToFiles")
    assert text(c.error) == ""
    rp.fields_case()
    rp.ui.calls.clear()
    fileops.save_align_to_file(rp.state, [rp.path("copyA.nii"), rp.path("copyB.img"),
                                          rp.path("missing.nii")], matlab=True)
    with open(rp.path("copyA.nii"), "rb") as f:
        assert f.read() == out_file(c, "copyA.nii")
    with open(rp.path("copyB.hdr"), "rb") as f:
        assert f.read() == out_file(c, "copyB.hdr")
    assert rp.ui.warnings == matlab_warnings(c, ref, rp)[-1:]


def test_save_align_to_files_cancel(ref, rp):
    """Cancel: R2025b's exist([],'file') is 0 (no error): MATLAB's loop runs once with the
    dialog's [] and warns 'File  not found.' (['File ',[],' not found.']); nothing changes. The
    port the same."""
    c = bcase(ref, "saveAlignToFilesCancel")
    assert text(c.error) == ""
    rp.fields_case()
    rp.ui.calls.clear()
    assert fileops.save_align_to_file(rp.state) == []
    assert rp.ui.warnings == matlab_warnings(c, ref, rp)[-1:] == ["File  not found."]
    (dlg,) = [e for e in items(c.log) if text(e.kind) == "getPath"
              and text(e.title) == "Choose one or more nifti files"]
    assert text(dlg.multiselect) == "on"
    (call,) = rp.ui.calls_to("get_file")
    assert call.args[0] == text(dlg.title) and call.kwargs["multi_select"] is True
    check_state(c.state, rp.state)
    with open(rp.path("inp.nii"), "rb") as f:
        assert f.read() == input_bytes(ref, "inp.nii")


# ----------------------------------------------------------------------------------------------
# B. resampled saves
# ----------------------------------------------------------------------------------------------
def _nifti_from_bytes(b, tmp_path, name):
    p = tmp_path / name
    p.write_bytes(b)
    return nifti.read_nifti(p)


def test_save_resampled_source(ref, rp, tmp_path, monkeypatch):
    c = bcase(ref, "saveResampledSource")
    assert text(c.error) == ""
    rp.setup_pair("inp.nii")
    rp.set_fields(("0", "1", "0"), ("0", "0", "0"))
    os.makedirs(os.path.join(rp.d, "pwdSource"))
    monkeypatch.chdir(os.path.join(rp.d, "pwdSource"))
    fileops.save_aligned_source(rp.state, rp.path("rs.nii"), matlab=True)
    theirs, th = _nifti_from_bytes(out_file(c, "rs.nii"), tmp_path, "theirs.nii")
    mine, mh = nifti.read_nifti(rp.path("rs.nii"))
    assert mine.shape == theirs.shape
    np.testing.assert_allclose(mine, theirs, rtol=0, atol=2 * max(float(th.scl_slope), 1e-12))
    for f in ("datatype", "qform_code", "sform_code"):
        assert float(mh[f]) == float(th[f]), f
    np.testing.assert_allclose(mh.qform44, th.qform44, atol=1e-5)
    np.testing.assert_allclose(mh.sform44, th.sform44, atol=1e-5)
    np.testing.assert_allclose(mh.pixdim, th.pixdim, atol=1e-6)
    # MATLAB's base .mat in pwd (matlab=True writes it there too)
    theirs_mat = out_file(c, "pwdSource/inp.mat")
    assert theirs_mat is not None
    got = matfile.loadmat(os.path.join(rp.d, "pwdSource", "inp.mat"))["base"]
    assert matfile.mat_diff(mat_from_bytes(theirs_mat, tmp_path)["base"], got, "base") == []


def test_save_resampled_destination(ref, rp, tmp_path):
    """MATLAB writes the file, then fails ([byteswritten,hdr] of mlrImageWriteNifti, which
    assigns no output) before its base .mat."""
    c = bcase(ref, "saveResampledDestination")
    failed_in(c, "saveResampledDestination_Callback")
    assert out_file(c, "pwdDestination/inp.mat") is None
    rp.setup_pair("inp.nii")
    rp.set_fields(("0", "1", "0"), ("0", "0", "0"))
    fileops.save_resampled_destination(rp.state, rp.path("rd.nii"))
    theirs, th = _nifti_from_bytes(out_file(c, "rd.nii"), tmp_path, "rd_theirs.nii")
    mine, mh = nifti.read_nifti(rp.path("rd.nii"))
    assert mine.shape == theirs.shape
    np.testing.assert_allclose(mine, theirs, rtol=1e-6, atol=1e-5, equal_nan=True)
    np.testing.assert_allclose(mh.qform44, th.qform44, atol=1e-4)
    np.testing.assert_allclose(mh.sform44, th.sform44, atol=1e-4)
    np.testing.assert_allclose(mh.pixdim, th.pixdim, atol=1e-6)
    assert float(mh.datatype) == float(th.datatype)


def test_save_resampled_cancel(ref, rp):
    c = bcase(ref, "saveResampledCancel")
    rp.setup_pair("inp.nii")
    rp.ui.calls.clear()
    assert fileops.save_aligned_source(rp.state) is None
    assert rp.ui.warnings == matlab_warnings(c, ref, rp)[-1:] == \
        ["(mrAlignGUI) saveAlignedSource aborted"]


# ----------------------------------------------------------------------------------------------
# B. imports and exports
# ----------------------------------------------------------------------------------------------
def _import_setup(rp):
    rp.setup_pair("inp.nii")
    rp.set_fields(("0", "0", "0"), ("5", "0", "0"))


@pytest.mark.parametrize("name", ["a", "aOld", "aStr", "aNone"])
def test_import_align(ref, rp, name):
    c = bcase(ref, f"import_{name}")
    assert text(c.error) == ""
    _import_setup(rp)
    fileops.import_align(rp.state, rp.path(name + ".mat"))
    check_state(c.state, rp.state, what=("xform", "guiXform", "gui"))
    assert rp.ui.warnings == matlab_warnings(c, ref, rp)


def test_import_errors(ref, rp):
    c = bcase(ref, "import_noX")
    assert "Invalid alignment file." in text(c.error)
    failed_in(c, "mrErrorDlg", "importAlignMenuItem_Callback")
    _import_setup(rp)
    from mrpytools.core.viewget_analysis import MatlabError
    with pytest.raises(MatlabError, match="Invalid alignment file."):
        fileops.import_align(rp.state, rp.path("noX.mat"))
    # Cancel: R2025b's exist([],'file') is 0 -- the callback returns, nothing changes, nothing
    # is said
    c = bcase(ref, "importCancel")
    assert text(c.error) == ""
    _import_setup(rp)
    assert fileops.import_align(rp.state) is None
    assert rp.ui.warnings == matlab_warnings(c, ref, rp)
    titles = [text(e.title) for e in items(c.log) if text(e.kind) == "getPath"]
    assert titles[-1] == "Choose alignment file" == rp.ui.calls_to("get_file")[-1].args[0]
    check_state(c.state, rp.state, what=("xform", "guiXform", "gui"))


def test_compose(ref, rp):
    c = bcase(ref, "compose_ab")
    assert text(c.error) == ""
    _import_setup(rp)
    fileops.compose_alignment(rp.state, (rp.path("a.mat"), rp.path("b.mat")))
    check_state(c.state, rp.state, what=("xform", "guiXform"))
    c = bcase(ref, "compose_aNoX")
    assert text(c.error) == ""                                  # MATLAB composes a with a
    fileops.compose_alignment(rp.state, (rp.path("a.mat"), rp.path("noX.mat")), matlab=True)
    check_state(c.state, rp.state, what=("xform",))
    c = bcase(ref, "compose_cancel2")
    failed_in(c, "composeAlignmentMenuItem_Callback")           # load([]) before the test
    assert fileops.compose_alignment(rp.state, (rp.path("a.mat"), None)) is None


def test_import_old(ref, rp):
    c = bcase(ref, "importOld")
    assert text(c.error) == ""
    _import_setup(rp)
    fileops.import_old_align(rp.state, rp.path("old42.mat"))
    check_state(c.state, rp.state, what=("xform", "guiXform"))
    c = bcase(ref, "importOldBad")
    assert "myErrorDlg" in text(c.error)                       # MATLAB's undefined function
    failed_in(c, "importOldAlignMenuItem_Callback")


@pytest.mark.parametrize("label", ["flirt1", "flirt2", "flirt3"])
def test_flirt(ref, rp, label):
    c = bcase(ref, label)
    assert text(c.error) == ""
    _import_setup(rp)
    fileops.import_align_from_flirt(rp.state, rp.path(label + ".txt"))
    check_state(c.state, rp.state, what=("xform", "guiXform"))
    want = [w for w in matlab_warnings(c, ref, rp) if "FLIRT" in w]
    assert [w for w in rp.ui.warnings if "FLIRT" in w] == want


def test_flirt_without_destination(ref, rp):
    c = bcase(ref, "flirtNoVolume")
    rp.setup_pair("inp.nii")
    rp.state.volume_voxel_size = None
    rp.ui.calls.clear()
    fileops.import_align_from_flirt(rp.state, rp.path("flirt1.txt"))
    assert rp.ui.warnings == matlab_warnings(c, ref, rp)[-1:]


def test_export_align(ref, rp, tmp_path):
    c = bcase(ref, "exportAlign")
    assert text(c.error) == ""
    rp.setup_pair("inp.nii")
    rp.set_fields(("0", "0", "2"), ("0", "7", "0"))
    out = fileops.export_align(rp.state, rp.path("exp.mat"))
    mine = matfile.loadmat(out)
    theirs = c.mat
    assert sorted(mine) == sorted(theirs.keys())
    np.testing.assert_allclose(mine["xform"], num(theirs.xform), atol=1e-12)
    assert float(mine["mrAlignVersion"]) == float(theirs.mrAlignVersion)
    b = out_file(c, "exp.mat")
    with open(out, "rb") as f:
        m = f.read()
    import struct
    assert struct.unpack("<I", m[128:132]) == struct.unpack("<I", b[128:132])   # compressed (v7)


def test_export_old_and_round_trip(ref, rp):
    c = bcase(ref, "exportOld")
    assert text(c.error) == ""
    rp.setup_pair("inp.nii")
    rp.set_fields(("0", "0", "2"), ("0", "7", "0"))
    out = fileops.export_old_align(rp.state, rp.path("old.mat"))
    mine = matfile.loadmat(out)
    for k in ("rot", "trans", "scaleFac"):
        np.testing.assert_allclose(mine[k], num(c.mat[k]), atol=1e-12)
    assert mine["mrAlignVersion"] == text(c.mat.mrAlignVersion)
    c = bcase(ref, "exportOldRoundTrip")
    fileops.import_old_align(rp.state, out)
    check_state(c.state, rp.state, what=("xform",))


# ----------------------------------------------------------------------------------------------
# B. Manual Alignment
# ----------------------------------------------------------------------------------------------
def _identity(rp, inp, answers):
    rp.setup_pair(inp)
    rp.set_fields(("0", "3", "0"), ("30", "0", "20"))
    rp.answers(*answers)


def test_identity(ref, rp):
    c = bcase(ref, "identity")
    _identity(rp, "inp.nii", [])
    manual.initialize_identity(rp.state)
    check_state(c.state, rp.state)
    assert [e for e in items(c.log) if text(e.kind) == "questdlg"] == []


@pytest.mark.parametrize("label,answer", [("identityFlip", "Flip X"),
                                          ("identityNothing", "Do nothing")])
def test_identity_question(ref, rp, label, answer):
    c = bcase(ref, label)
    assert text(c.error) == ""
    (q,) = [e for e in items(c.log) if text(e.kind) == "questdlg"]
    assert text(q.question) == manual.IDENTITY_QUESTION
    assert [text(x) for x in items(q.args)] == [manual.IDENTITY_TITLE, "Flip X", "Do nothing",
                                                "Do nothing"]
    _identity(rp, "inpDet.nii", [answer])
    manual.initialize_identity(rp.state, matlab=True)
    check_state(c.state, rp.state)
    if answer == "Flip X":       # the default: the flipped identity, without the old gui xform
        _identity(rp, "inpDet.nii", [answer])
        manual.initialize_identity(rp.state)
        ident = np.diag([3.0 / 2, 3.0 / 2, 4.0 / 2, 1.0])
        flip = np.array([[-1, 0, 0, 20], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
        np.testing.assert_allclose(rp.state.xform, ident @ flip, atol=1e-12)


@pytest.mark.parametrize("op", ["flipXMenuItem", "flipYMenuItem", "flipZMenuItem",
                                "swapXYmenuItem", "swapYZmenuItem", "swapXZmenuItem"])
def test_flips_and_swaps(ref, rp, op):
    c = bcase(ref, f"flip_{op}")
    assert text(c.error) == ""
    rp.setup_pair("inp.nii")
    rp.state.xform = np.array([[2, 0, 0, 1], [0, 2, 0, 2], [0, 0, 3, 3], [0, 0, 0, 1.0]])
    rp.set_fields(("2", "0", "0"), ("0", "5", "0"))
    fn = {"flipXMenuItem": manual.flip_x, "flipYMenuItem": manual.flip_y,
          "flipZMenuItem": manual.flip_z, "swapXYmenuItem": manual.swap_xy,
          "swapYZmenuItem": manual.swap_yz, "swapXZmenuItem": manual.swap_xz}[op]
    fn(rp.state)
    check_state(c.state, rp.state)


def _rows(entry):
    return [(text(r.name), [text(o) for o in items(r.options) if text(o) != ""])
            for r in items(entry.rows)]


def _port_rows(info):
    return [(row[0], [o for o in row[2:] if isinstance(o, str) and o != ""]) for row in info]


@pytest.mark.parametrize("label,answer", [
    ("setSform", {"srcSform": np.array([[3, 0, 0, -20], [0, 3, 0, -24], [0, 0, 4, -18],
                                        [0, 0, 0, 1.0]])}),
    ("setSformDefault", None)])
def test_set_sform(ref, rp, label, answer):
    c = bcase(ref, label)
    assert text(c.error) == ""
    rp.setup_pair("inp.nii")
    rp.state.xform = np.diag([1.5, 1.5, 2, 1.0])
    rp.set_fields(("0", "0", "0"), ("10", "0", "0"))
    (dlg,) = [e for e in items(c.log) if text(e.kind) == "params"]
    assert text(dlg.title) == manual.SET_SFORM_TITLE
    assert _rows(dlg) == _port_rows(manual.set_sform_params_info(rp.state))
    rp.params(answer)
    manual.set_sform(rp.state)
    check_state(c.state, rp.state)
    np.testing.assert_allclose(rp.state.inplane_hdr.sform44, num(c.state.inplaneHdr.sform44),
                               atol=1e-12)


def test_set_src_to_dest(ref, rp):
    c = bcase(ref, "setSrcToDest")
    assert text(c.error) == ""
    rp.setup_pair("inp.nii")
    rp.set_fields(("0", "0", "4"), ("0", "0", "0"))
    rp.params({"srcToDestXform": np.array([[2, 0, 0, 1], [0, 2, 0, 0], [0, 0, 2, -1],
                                           [0, 0, 0, 1.0]])})
    manual.set_source_to_destination(rp.state)
    check_state(c.state, rp.state)
    (dlg,) = [e for e in items(c.log) if text(e.kind) == "params"]
    assert text(dlg.title) == manual.SET_SRC_TO_DEST_TITLE


#: what a test says when the reference holds the sform cases as mralignfile_check recorded them
#: before 2026-12-01
RERUN_SFORM = (
    "re-run mralignfile_check in MATLAB: this reference was recorded before the check script's "
    "fix of 2026-12-01 -- it called initializeFromSformMenuItem_Callback through mrAlignGUI "
    "(gui_mainfcn) with hObject [], because mrAlignGUI.fig has no menu item for it (only the "
    "Advanced Alignment Menu's 'Initialize Alignment from Header Sform' button calls it, "
    "directly), and gui_mainfcn's ishghandle([]) failed ('Operands to the logical AND (&&) and "
    "OR (||) operators must be ...') before the callback ran: nothing of MATLAB's callback is "
    "recorded")


def _skip_old_sform_record(c):
    """Skip (RERUN_SFORM) a case of the old check script whose sform callback never ran: its
    error is gui_mainfcn's own, the first frame of its stack."""
    frames = [line.rsplit(":", 1)[0] for line in text(c.get("stack")).splitlines()
              if line.strip()]
    if frames and frames[0] == "gui_mainfcn" and "Operands to the logical AND" in text(c.error):
        pytest.skip(RERUN_SFORM)


@pytest.mark.parametrize("label,fn", [("initQform", manual.initialize_from_qform),
                                      ("initSform", manual.initialize_from_sform)])
def test_initialize_from_headers(ref, rp, label, fn):
    c = bcase(ref, label)
    _skip_old_sform_record(c)
    assert text(c.error) == ""
    rp.setup_pair("inp.nii")
    s = np.array(rp.state.inplane_hdr.sform44)
    s[0, 3] += 5
    rp.state.inplane_hdr.sform44 = s
    rp.set_fields(("0", "0", "0"), ("3", "0", "0"))
    fn(rp.state)
    check_state(c.state, rp.state)
    assert rp.ui.warnings == matlab_warnings(c, ref, rp)


def test_initialize_with_codes_0(ref, rp):
    c = bcase(ref, "initCodes0")
    _skip_old_sform_record(c)
    assert text(c.error) == ""
    rp.load_vol("volCode0.nii")
    fileops.load_inplane(rp.state, rp.path("inpNoQ.nii"))
    manual.initialize_from_qform(rp.state)
    manual.initialize_from_sform(rp.state)
    check_state(c.state, rp.state)
    assert rp.ui.warnings == matlab_warnings(c, ref, rp)


# ----------------------------------------------------------------------------------------------
# B. Set Base Coordinate Frame, Write Tif, undo, stop, orientation, Advanced menu, crop
# ----------------------------------------------------------------------------------------------
def test_set_base_coordinate_frame(ref, rp, tmp_path):
    c = bcase(ref, "setBaseFrame0")
    assert text(c.error) == ""
    rp.load_vol("volCode0.nii")
    fileops.set_base_coordinate_frame(rp.state, matlab=True)
    with open(rp.path("volCode0.nii"), "rb") as f:
        assert f.read() == out_file(c, "volCode0.nii")
    theirs = mat_from_bytes(out_file(c, "volCode0.mat"), tmp_path)["base"]
    assert matfile.mat_diff(theirs, matfile.loadmat(rp.path("volCode0.mat"))["base"],
                            "base") == []
    write_files(ref.inputs, rp.d)
    rp.load_vol("volCode0.nii")
    fileops.set_base_coordinate_frame(rp.state)
    with open(rp.path("volCode0.nii"), "rb") as f:
        mine = f.read()
    t = out_file(c, "volCode0.nii")
    original = input_bytes(ref, "volCode0.nii")
    assert mine[280:328] == t[280:328] and mine[254:256] == t[254:256]
    assert mine[:254] == original[:254] and mine[328:] == original[328:]


def test_set_base_coordinate_frame_talairach(ref, rp, tmp_path):
    c = bcase(ref, "setBaseFrame3")
    assert text(c.error) == ""
    assert out_file(c, "volTal.nii") == input_bytes(ref, "volTal.nii")
    rp.load_vol("volTal.nii")
    fileops.set_base_coordinate_frame(rp.state)
    theirs = mat_from_bytes(out_file(c, "volTal.mat"), tmp_path)["base"]
    assert matfile.mat_diff(theirs, matfile.loadmat(rp.path("volTal.mat"))["base"],
                            "base") == []


def test_write_tif(ref, rp):
    from mrpytools.io.tiff import read_tiff
    c = bcase(ref, "writeTif")
    assert text(c.error) == ""
    rp.setup_pair("inp.nii")
    rp.state.gui.transpose = True
    out = fileops.write_tif(rp.state, rp.path("a.tif"))
    img, _ = read_tiff(out)
    np.testing.assert_array_equal(img, np.asarray(ref.B.writeTif.tif, dtype=np.uint8))


def test_write_tif_without_volume(ref, rp):
    """MATLAB fails: refreshAlignDisplay returns no image."""
    c = bcase(ref, "writeTifNoVolume")
    failed_in(c, "writeTifMenuItem_Callback")
    assert fileops.write_tif(new_state(), rp.path("b.tif")) is None


def test_undo(ref, rp):
    c = bcase(ref, "undoNone")
    rp.setup_pair("inp.nii")
    rp.ui.calls.clear()
    manual.undo_last_alignment(rp.state)
    assert rp.ui.warnings == matlab_warnings(c, ref, rp)[-1:]
    c = bcase(ref, "undo")
    assert text(c.error) == ""
    rp.state.xform = np.diag([3.0, 3.0, 3.0, 1.0])
    rp.state.old_xform = np.array([[2, 0, 0, 1], [0, 2, 0, 2], [0, 0, 3, 3], [0, 0, 0, 1.0]])
    rp.state.old_gui_rotation = np.array([1.23456, 0, -2])
    rp.state.old_gui_translation = np.array([0.5, 0, 1])
    manual.undo_last_alignment(rp.state)
    check_state(c.state, rp.state)
    assert float(c.state.hasMisspelledField) == 1                 # ALIGN.oldGuiTranlastion
    assert num(c.state.oldGuiTranslation) is not None            # not cleared
    assert rp.state.old_gui_translation is not None and rp.state.old_xform is None


@pytest.mark.parametrize("label,computing", [("stop0", 0), ("stop1", 1)])
def test_stop(ref, rp, label, computing):
    c = bcase(ref, label)
    rp.state.currently_computing_alignment = bool(computing)
    manual.stop_computing(rp.state)
    assert rp.ui.warnings == matlab_warnings(c, ref, rp)
    assert rp.state.stop_computing_alignment == bool(float(np.ravel(c.stopFlag)[0]))


def test_orientation_buttons_and_slider(ref, rp):
    c = bcase(ref, "orientation")
    assert text(c.error) == ""
    rp.load_vol("volPerm.nii")
    rp.state.coords = [5, 6, 7]
    o = c.orientation
    for name, fn in (("sagittalRadioButton", manual.sagittal_radio_button),
                     ("coronalRadioButton", manual.coronal_radio_button),
                     ("axialRadioButton", manual.axial_radio_button)):
        fn(rp.state)
        assert rp.state.slice_orientation == int(num(o[name].sliceOrientation).ravel()[0])
        assert rp.state.gui.slice_max == float(o[name].slider.max)
        np.testing.assert_allclose(rp.state.gui.slice_step, num(o[name].slider.step).ravel())
    manual.slice_slider(rp.state, 2.5)
    np.testing.assert_array_equal(np.asarray(rp.state.coords, float),
                                  num(o.coordsAfterSlider).ravel())


def test_advanced_alignment_menu(ref, rp):
    c = bcase(ref, "advanced")
    assert text(c.error) == ""
    (dlg,) = [e for e in items(c.log) if text(e.kind) == "params"]
    assert text(dlg.title) == manual.ADVANCED_TITLE and float(dlg.modal) == 0
    info = manual.advanced_alignment_params_info(rp.state)
    assert _rows(dlg) == _port_rows(info)
    theirs = [num(r.default) for r in items(dlg.rows)]
    mine = [float(row[1]) for row in info]
    assert [float(np.ravel(t)[0]) for t in theirs] == mine


def test_crop(ref, rp):
    """Set Crop Region: selectCropRegion gets ALIGN.inplanes (its size recorded) and the region
    it answers (the stand-in's, recorded as its answer) is stored as ALIGN.crop as it is -- the
    port's selector, given the same answer, stores what MATLAB stored --; Reset Crop Region
    empties it; nothing else of ALIGN or the window changes. (The log entry's fields are read
    with [...]: ``.size`` of a MatStruct is the struct's own number of elements.)"""
    c = bcase(ref, "crop")
    assert text(c.error) == ""
    (sel,) = [e for e in items(c.log) if text(e.kind) == "selectCropRegion"]
    rp.setup_pair("inp.nii")
    np.testing.assert_array_equal(num(sel["size"]).ravel(), np.asarray(rp.state.inplanes.shape))
    s = manual.crop_inplanes(rp.state)
    s._finish(num(sel["answer"]))
    np.testing.assert_array_equal(rp.state.crop, num(c.crop))       # MATLAB's ALIGN.crop then
    assert rp.state.crop.shape == num(c.crop).shape == (2, 3)
    manual.reset_crop(rp.state)
    assert rp.state.crop is None and num(c.state.crop) is None
    check_state(c.state, rp.state)


# ----------------------------------------------------------------------------------------------
# C. the session exports
# ----------------------------------------------------------------------------------------------
def _session(ref, tmp_path, parent=None):
    """The case's session, as mralignfile_check made it, in <tmp_path>[/<parent>]/session (the
    folder's name is in MATLAB's questions)."""
    d = str(tmp_path / "session") if parent is None else str(tmp_path / parent / "session")
    os.makedirs(d)
    write_files(ref.sessionInputs, d)
    return d


def _scan_header(d, s):
    with open(os.path.join(d, "Raw", "TSeries", f"run{s:02d}.nii"), "rb") as f:
        return f.read(352)


def _scan_params(d):
    g = matfile.loadmat(os.path.join(d, "mrSession.mat"))["groups"]
    g = g if isinstance(g, MatStruct) else list(g)[0]
    return items(g.scanParams)


def _check_scans(c, d, *, header_bytes=True):
    for s in (1, 2):
        if header_bytes:
            assert _scan_header(d, s) == raw(items(c.scanHeaders)[s - 1]), s
    for mine, theirs in zip(_scan_params(d), items(c.scanParams)):
        for f in ("vol2tal", "vol2mag"):
            a, b = num(mine.get(f)), num(theirs.get(f))
            assert (a is None) == (b is None), f
            if a is not None:
                np.testing.assert_allclose(a, b, atol=1e-12)
        np.testing.assert_allclose(mine.niftiHdr.sform44, theirs.niftiHdr.sform44, atol=1e-6)
        assert float(mine.niftiHdr.sform_code) == float(theirs.niftiHdr.sform_code)


def test_save_sform_from_pwd(ref, rp, tmp_path, monkeypatch):
    """From pwd's session, base 1 removed from its mrLastView.mat -- whose bases hold graphics
    handles (MCOS objects) in h, as MATLAB's mrSaveView saves a window's: the port keeps the
    other base byte for byte, with its handle."""
    from mrpytools.io.matfile import MatOpaque
    c = ccase(ref, "saveSformPwd")
    assert text(c.error) == ""
    d = _session(ref, tmp_path)
    lvv = matfile.loadmat(os.path.join(d, "mrLastView.mat"))["view"]
    assert [b.h.classname if isinstance(b.h, MatOpaque) else None for b in lvv.baseVolumes] == \
        [text(x) for x in items(ref.lastViewHandleClasses)]
    monkeypatch.chdir(d)
    rp.answers("Yes")
    rp.lists([1])
    session_export.save_sform(num(c.exportSform), num(c.exportSformCode), None,
                              num(c.state.volBase.vol2mag), matlab=True)
    _check_scans(c, d)
    lv = session_export.last_view_base_names(os.path.join(d, "mrLastView.mat"))
    assert lv == [text(n) for n in items(c.lastViewBases)]
    (left,) = list(matfile.loadmat(os.path.join(d, "mrLastView.mat"))["view"].baseVolumes)
    assert isinstance(left.h, MatOpaque)
    assert left.h.classname == text(items(ref.lastViewHandleClasses)[1])
    qs = [text(e.question) for e in items(c.log) if text(e.kind) == "questdlg"]
    assert qs == [call.args[0] for call in rp.ui.calls_to("ask_question")]


@pytest.mark.parametrize("label,answer", [("saveSformDialogYes", "Yes"),
                                          ("saveSformDialogNo", "No")])
def test_save_sform_through_the_file_dialog(ref, rp, tmp_path, monkeypatch, label, answer):
    c = ccase(ref, label)
    assert text(c.error) == ""
    d = _session(ref, tmp_path)
    monkeypatch.chdir(rp.d)
    monkeypatch.setattr(rp.ui, "get_file", lambda *a, **k: os.path.join(d, "mrSession.mat"))
    rp.answers(answer)
    session_export.save_sform(num(c.exportSform), num(c.exportSformCode), None,
                              num(c.state.volBase.vol2mag), remove_bases=[], matlab=True)
    qs = [text(e.question) for e in items(c.log) if text(e.kind) == "questdlg"]
    assert qs == [call.args[0] for call in rp.ui.calls_to("ask_question")]
    assert rp.ui.warnings == [w for w in matlab_warnings(c, ref, rp)
                              if w.startswith("(saveSform)")]
    _check_scans(c, d)


def test_save_sform_other_file(ref, rp, tmp_path, monkeypatch):
    c = ccase(ref, "saveSformOther")
    monkeypatch.chdir(rp.d)
    monkeypatch.setattr(rp.ui, "get_file", lambda *a, **k: os.path.join(rp.d, "other.mat"))
    assert session_export.save_sform(np.eye(4), 1) is None
    assert rp.ui.warnings == [w for w in matlab_warnings(c, ref, rp) if "(saveSform)" in w]


def test_export_tal_scans(ref, rp, tmp_path):
    c = ccase(ref, "exportTal")
    assert text(c.error) == ""
    d = _session(ref, tmp_path)
    session_export.export_tal2mrlr(num(c.exportVol2tal), num(c.exportVol2mag), None,
                                   session_dir=d, types=["EPIs_"])
    _check_scans(c, d, header_bytes=False)
    assert [w for w in rp.ui.warnings if "scanTalInfo" in w] == \
        [w for w in matlab_warnings(c, ref, rp) if "scanTalInfo" in w]


@pytest.mark.parametrize("answer", ["Skip", "Continue", "Abort"])
def test_export_tal_different_volume_fails_in_matlab(ref, answer):
    """``any(strcmp(sameVol,'Skip'),strcmp(sameVol,''))``: MATLAB fails whatever the answer."""
    c = ccase(ref, f"exportTalDiff_{answer}")
    failed_in(c, "exportTal2mrLR")
    qs = [text(e.question) for e in items(c.log) if text(e.kind) == "questdlg"]
    assert qs[-1].startswith("Scan 2 in Raw group is aligned to a different volume.")


@pytest.mark.parametrize("matlab", [False, True])
def test_export_tal_sform_code_3(ref, rp, tmp_path, matlab):
    c = ccase(ref, "exportTalCode3")
    assert text(c.error) == ""
    d = _session(ref, tmp_path)
    # the session as the case made it before the export: scan 1's sform_code 3
    from mrpytools.core.mlr import open_session, save_session
    from mrpytools.core.view import new_view, view_set
    open_session(d)
    v = new_view()
    view_set(v, "scansformcode", 3.0, 1, 1)
    save_session(force=True)
    close_session()
    session_export.export_tal2mrlr(num(c.exportVol2tal), num(c.exportVol2mag), None,
                                   session_dir=d, types=["EPIs_"], matlab=matlab)
    if matlab:
        _check_scans(c, d, header_bytes=False)
    else:   # the fix: scan 2 (code 1) gets the transform
        sp = _scan_params(d)
        np.testing.assert_allclose(num(sp[1].vol2tal), num(c.exportVol2tal))


def _dialogs_from_first_question(log) -> list:
    """A case's questdlg / mrParamsDialog / file dialogs as (kind, question or title), from its
    first question on (the case's own loads of the destination and source come before)."""
    entries = items(log)
    first = next(i for i, e in enumerate(entries) if text(e.kind) == "questdlg")
    out = []
    for e in entries[first:]:
        k = text(e.kind)
        if k == "questdlg":
            out.append((k, text(e.question)))
        elif k in ("params", "getPath"):
            out.append((k, text(e.title)))
    return out


def _port_dialogs(ui) -> list:
    """The port's dialogs in the same form (ask_question / params_dialog / get_file)."""
    kinds = {"ask_question": "questdlg", "params_dialog": "params", "get_file": "getPath"}
    return [(kinds[c.name], c.args[0]) for c in ui.calls if c.name in kinds]


def test_export_tal_rois_and_bases(ref, rp, tmp_path, monkeypatch):
    c = ccase(ref, "exportTalRois")
    assert text(c.error) == ""
    theirs = c.roi.r1
    d = _session(ref, tmp_path)
    os.makedirs(os.path.join(d, "ROIs"))
    roi = MatStruct(name="r1", voxelSize=np.array([[1.0, 1.0, 1.0]]), xform=np.eye(4),
                    coords=np.array([[1.0], [2.0], [3.0], [1.0]]), color="blue", sformCode=1.0)
    matfile.savemat(os.path.join(d, "ROIs", "r1.mat"), {"r1": roi})
    vol2tal = np.diag([1.1, 1.05, 0.95, 1.0])
    vol2mag = num(c.state.volBase.vol2mag)
    session_export.export_tal2mrlr(vol2tal, vol2mag, None, session_dir=d, types=["ROIs_"],
                                   rois=[os.path.join(d, "ROIs", "r1.mat")])
    mine = matfile.loadmat(os.path.join(d, "ROIs", "r1.mat"))["r1"]
    np.testing.assert_allclose(mine.vol2tal, num(theirs.vol2tal))
    np.testing.assert_allclose(mine.vol2mag, num(theirs.vol2mag))
    # the bases, through the dialogs as the case answered them: Yes to 'Save Talairach
    # information to session?', only Bases_, then exportTal2mrLR's base loop -- 'Would you like
    # to choose another base ...?' answered Yes (a_anat.nii picked) and No, loadAnat's file
    # dialog after each answer, also after No (cancelled)
    c = ccase(ref, "exportTalBases")
    assert text(c.error) == ""
    ask = "Would you like to choose another base to add the Talaiarch transform to?"
    theirs_dialogs = _dialogs_from_first_question(c.log)
    assert theirs_dialogs == [
        ("questdlg", "Save Talairach information to session?"),
        ("params", "Choose types of files to export Talairach information to"),
        ("questdlg", ask), ("getPath", "Choose anatomy file"),
        ("questdlg", ask), ("getPath", "Choose anatomy file")]
    d2 = _session(ref, tmp_path, "bases")
    monkeypatch.chdir(d2)
    rp.answers("Yes", "Yes", "No")
    rp.params({"ROIs_": 0, "EPIs_": 0})
    picks = [[os.path.join(d2, "Anatomy", "a_anat.nii")]]

    def get_file(title, start_path=None, filterspec=None, *, multi_select=False, default=None):
        rp.ui._record("get_file", title, start_path=start_path, filterspec=filterspec,
                      multi_select=multi_select, default=default)
        return picks.pop(0) if picks else None

    monkeypatch.setattr(rp.ui, "get_file", get_file)
    rp.ui.calls.clear()
    done = session_export.export_tal2mrlr(vol2tal, vol2mag, None)
    assert _port_dialogs(rp.ui) == theirs_dialogs
    printed = text(c.printed)
    for line in ("You will now choose base anatomies one at a time to save the Talaiarach "
                 "information to.", "vol2tal for Base a_anat has been added",
                 "vol2mag for Base a_anat has been added"):
        assert line in printed and line in rp.ui.messages, line
    assert len(done["bases"]) == 1
    base = matfile.loadmat(os.path.join(d2, "Anatomy", "a_anat.mat"))["base"]
    np.testing.assert_allclose(base.vol2tal, num(c.base.base.vol2tal))
    np.testing.assert_allclose(base.vol2mag, num(c.base.base.vol2mag))
