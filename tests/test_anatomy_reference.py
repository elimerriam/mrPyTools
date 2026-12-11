"""plugins/mlrAnatomy.py's Make plane, roi/fslabel.py's label import and core/panels.py's
uicontrol defaults against MATLAB, using validation/reference_anatomy.mat (suite 'anatomy':
validation/anatomy_check.m, its sections A, D and E; sections B and C belong to
tests/test_multibase_reference.py).

Run ``anatomy_check`` in MATLAB first; every test here skips while the reference file is absent.
The view is anatomy_check's, built in the same order: the session opened read-only, load_anat of
Anatomy/anat01_mr_0050.nii, then mrLastView.mat's left and right white-matter surfaces
(``*_left_WM``, ``*_right_WM``) and its ``tseries-<date>-<time>`` base installed with viewSet
newBase (bases 1-4).

A. ref.plane: the plane base made from anat01_mr_0050 (320 x 320 x 224) at its default placement
   and three others, and from the 168 x 54 x 204 tseries base at two -- the vertices
   (coordMap.innerVtcs) within 1e-9 (exactly at the default placement), the triangles exactly,
   the resliced data (interp3 'linear', 0 outside) within 1e-9 -- and what viewSet newBase
   installs: the base's fields, coordMap and plane fields and sizes, the canonical kept as the
   volume's data. Also the order of Make plane's dialog list (the volume with most voxels first).
D. ref.label: mlrGetSurfaceNames('surfPath', <surfRelax>/*_left_GM.off) (the example subject's
   left grey-matter surface), and
   mlrImportFreesurferLabel of the two label files anatomy_check writes (the left GM vertices
   within 10 mm of a vertex): the ROI's coordinates exactly, in MATLAB's order, its voxelSize,
   xform, name, createdBy, colour and field names. No error is expected for either region:
   importSurfaceOFF stores coordMap.dims = hdr.dim([3 2 4]) = [256 176 256] for this anatomy,
   so mlrMakeROIFromSurfaceVertices' dims = coordMap.dims([2 1 3]) is the anatomy's own [176
   256 256], and region B, whose second coordinate reaches 208, lies inside it (anatomy_check.m
   and docs/differences.md say the same). Should the file record an error all the same, the
   port must reproduce it with ``fix_out_of_range=False`` and give the intended voxels -- every
   distinct rounded blend, in the order MATLAB's index sorts them -- by default.
E. ref.uicontrol: uicontrols made in an invisible figure as mlrAdjustGUI's addControl makes them:
   the String an edit box returns after set(h,'String',x) for eight numbers -- '%g', six
   significant digits (R2025b; the panel model's core/panels.py uicontrol_number_text: the
   assumption of num2str's text was wrong, 1/3 shows '0.333333') -- and num2str itself (at most
   16 significant digits: mlab.num2str); the properties
   of a control just made and of mlrAnatomy's popups (the Overlay popup made without a Value),
   radio button, checkbox, sliders, edit box and text, against the model's defaults
   (core/panels.py PROPERTIES, add_control). A case MATLAB recorded an error for is skipped;
   these tests skip for a reference file made before section E existed.
"""

import fnmatch
import os

import numpy as np
import pytest

import _example_data       # (where the real example data are: tests/_example_data.py)
from _reference import reference
from mrpytools.core import prefs
from mrpytools.core.mlr import close_session, open_session
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.core.viewget_analysis import MatlabError
from mrpytools.io import matfile
from mrpytools.io.anat import load_anat
from mrpytools.io.matfile import MatStruct, as_list, is_empty
from mrpytools.io.surface import import_surface_off, load_surf_off
from mrpytools.mlab import mcolon, mround

pytestmark = pytest.mark.matlab_reference("anatomy")

ANAT = "anat01_mr_0050.nii"
TOL = 1e-9
#: the bases of mrLastView.mat anatomy_check installs after ANAT, in its order (bases 2-4): the
#: left and right white-matter surfaces and the Averages group's mean time series
LAST_VIEW_BASES = ("*_left_WM", "*_right_WM", "tseries-*")


@pytest.fixture(scope="module")
def ref():
    return reference("anatomy")


@pytest.fixture
def anat():
    import mrpytools.plugins.mlrAnatomy as A
    A.register()
    return A


def _num(x):
    return float(np.ravel(np.asarray(x, dtype=float))[0])


def _row(x):
    return np.ravel(np.asarray(x, dtype=float), order="F")


def _cellstr(x) -> list:
    """A MATLAB cell of strings (any shape, linear order) as a list; a lone string as one."""
    if x is None:
        return []
    if isinstance(x, str):
        return [x]
    return [str(s) for s in np.ravel(np.asarray(x, dtype=object), order="F")]


def _cells(x) -> list:
    if isinstance(x, np.ndarray) and x.dtype == object:
        return list(np.ravel(x, order="F"))
    return [x]


def _matlab_class(a) -> str:
    return {np.dtype(np.float64): "double", np.dtype(np.float32): "single"}.get(
        np.asarray(a).dtype, str(np.asarray(a).dtype))


def _matlab_size(a) -> list:
    shape = list(np.shape(a))
    while len(shape) > 2 and shape[-1] == 1:
        shape.pop()
    return shape if len(shape) >= 2 else shape + [1] * (2 - len(shape))


def _one_name(names, pattern):
    """The one name in ``names`` that matches the glob ``pattern``."""
    hits = [n for n in names if fnmatch.fnmatchcase(n, pattern)]
    assert len(hits) == 1, f"{len(hits)} bases of mrLastView.mat match {pattern}: {hits}"
    return hits[0]


@pytest.fixture
def aview(ref, session_dir, monkeypatch):
    for name, value in ref.prefs.items():
        if not is_empty(value):
            prefs.set_pref(name, value)
    open_session(session_dir)
    monkeypatch.chdir(session_dir)
    v = new_view()
    load_anat(v, ANAT, os.path.join(session_dir, "Anatomy"))
    nums = {view_get(v, "baseName"): int(view_get(v, "currentBase"))}
    lv = matfile.loadmat(os.path.join(session_dir, "mrLastView.mat"), variable_names=["view"])
    byname = {b.name: b for b in as_list(lv["view"].baseVolumes)}
    del lv
    for name in [_one_name(byname, pattern) for pattern in LAST_VIEW_BASES]:
        view_set(v, "newBase", byname[name])
        nums[name] = int(view_get(v, "currentBase"))
    del byname
    yield v, nums
    close_session()


# ----------------------------------------------------------------------------------------------
# A. Make plane
# ----------------------------------------------------------------------------------------------
def test_the_view_and_the_dialog_list(ref, aview, anat):
    v, nums = aview
    assert _cellstr(ref.baseNames) == view_get(v, "baseNames")
    assert [int(t) for t in _row(ref.baseTypes)] == \
        [int(_num(view_get(v, "baseType", b))) for b in range(1, 5)]
    assert anat.plane_dialog_list(v) == _cellstr(ref.planeDialogList)


def test_plane_coordinates_and_data(ref, aview, anat):
    v, nums = aview
    for P in as_list(ref.plane):
        name = str(P.canonicalName)
        num = nums[name]
        np.testing.assert_array_equal(_row(view_get(v, "baseDims", num)), _row(P.canonicalDims))
        view_set(v, "curBase", num)
        b = anat.make_plane_base(view_get(v, "base", num))
        assert (b.plane.width, b.plane.height) == (_num(P.width), _num(P.height)), name
        tris = np.asarray(P.tris, dtype=float)
        np.testing.assert_array_equal(b.coordMap.tris, tris, err_msg=name)
        placements = np.atleast_2d(np.asarray(P.placements, dtype=float))
        vtcs, data = _cells(P.vtcs), _cells(P.data)
        assert np.all(_row(P.trisSame)) and np.all(_row(P.coordsSame))
        for p, q in enumerate(placements):
            b2 = b.copy(deep=False)
            b2.plane = b.plane.copy(deep=False)
            for f, val in zip(("x", "y", "z", "xRot", "yRot", "zRot"), q):
                b2.plane[f] = float(val)
            out = anat.calc_plane_coords(b2)
            what = f"{name} placement {q.tolist()}"
            mvt = np.asarray(vtcs[p], dtype=float)
            assert out.coordMap.innerVtcs.shape == mvt.shape, what
            if not np.any(q[3:]):                     # no rotation: the arithmetic is exact
                np.testing.assert_array_equal(out.coordMap.innerVtcs, mvt, err_msg=what)
            np.testing.assert_allclose(out.coordMap.innerVtcs, mvt, rtol=0, atol=TOL,
                                       err_msg=what)
            md = np.asarray(data[p], dtype=float)
            assert out.data.shape == md.shape, what
            np.testing.assert_allclose(out.data, md, rtol=0, atol=TOL, err_msg=what)
            np.testing.assert_array_equal(out.coordMap.tris, tris, err_msg=what)
            for f in ("coords", "innerCoords", "outerCoords"):
                np.testing.assert_array_equal(out.coordMap[f].reshape(-1, 3),
                                              out.coordMap.innerVtcs)


def test_the_installed_plane_base(ref, aview, anat):
    v, nums = aview
    for P in as_list(ref.plane):
        I = P.installed
        name = str(P.canonicalName)
        num = nums[name]
        view_set(v, "curBase", num)
        canonical = view_get(v, "base", num)
        b = anat.make_plane_base(canonical)
        view_set(v, "newBase", b)
        plane_num = int(view_get(v, "currentBase"))
        inst = view_get(v, "base", plane_num)
        # (I["fieldnames"]: a MatStruct's .fieldnames is its own list of fields)
        assert list(inst.keys()) == _cellstr(I["fieldnames"]), name
        assert inst.name == str(I.name) and _num(inst.type) == _num(I.type)
        assert list(inst.coordMap.keys()) == _cellstr(I.coordMapFieldnames), name
        np.testing.assert_array_equal(_row(inst.coordMap.dims), _row(I.coordMapDims))
        assert inst.coordMap.anatFileName == str(I.anatFileName)
        assert inst.coordMap.path == ("" if is_empty(I.path) else str(I.path))
        files = [inst.coordMap[f] for f in ("innerSurfaceFileName", "innerCoordsFileName",
                                             "outerSurfaceFileName", "outerCoordsFileName",
                                             "curvFileName")]
        assert files == ["" if is_empty(f) else str(f) for f in _cells(I.fileNames)]
        assert list(inst.plane.keys()) == _cellstr(I.planeFieldnames), name
        assert _matlab_size(inst.plane.canonical) == [int(x) for x in _row(I.planeCanonicalSize)]
        assert _matlab_class(inst.plane.canonical) == str(I.planeCanonicalClass)
        assert bool(_num(I.planeCanonicalEqual))
        assert inst.plane.canonical is view_get(v, "baseVolume", num).data   # not a copy
        assert _matlab_size(inst.data) == [int(x) for x in _row(I.dataSize)]
        assert _matlab_class(inst.data) == str(I.dataClass)
        assert bool(_num(I.dataEqual)) and np.array_equal(inst.data, b.data)
        for f in ("clip", "range", "gamma"):
            np.testing.assert_array_equal(_row(inst[f]), _row(I[f]), err_msg=f)
        np.testing.assert_array_equal(_row(view_get(v, "baseDims", plane_num)), _row(I.baseDims))
        assert _num(view_get(v, "baseType", plane_num)) == _num(I.baseType)
        assert plane_num == int(_num(I.baseNum))
        view_set(v, "deleteBase", plane_num)


# ----------------------------------------------------------------------------------------------
# D. FreeSurfer label import
# ----------------------------------------------------------------------------------------------
def _surfrelax(ref):
    """The example subject's surfRelax folder (MRPY_TEST_SURFRELAX: tests/_example_data.py), else
    the folder anatomy_check read, if it is here."""
    p = _example_data.data_path("MRPY_TEST_SURFRELAX")
    if p is None:
        p = str(ref.surfRelaxDir)
    if not os.path.isdir(p):
        pytest.skip("the example subject's surfRelax not available (MRPY_TEST_SURFRELAX: "
                    "tests/_example_data.py)")
    return p


def _same_names(ours, matlabs, what):
    m = dict(matlabs)
    mpath = str(m.pop("path"))
    o = dict(ours)
    opath = str(o.pop("path"))
    assert {k: str(x) for k, x in o.items()} == {k: str(x) for k, x in m.items()}, what
    assert os.path.basename(os.path.normpath(opath)) == \
        os.path.basename(os.path.normpath(mpath)), what
    if os.path.isdir(mpath):
        assert os.path.realpath(opath) == os.path.realpath(mpath), what


def _write_label(path, vno, xyz):
    """validation/anatomy_check.m's writeLabel (the header line names FreeSurfer's sample subject:
    mlrImportFreesurferLabel skips it)."""
    with open(path, "w") as f:
        f.write("#!ascii label  , from subject bert vox2ras=TkReg\n")
        f.write(f"{len(vno)}\n")
        for n, p in zip(vno, xyz):
            f.write(f"{int(n)}  {p[0]:.3f}  {p[1]:.3f}  {p[2]:.3f} {0:.10f}\n")


def test_label_import(ref, tmp_path):
    from mrpytools.roi import fslabel as F
    L = ref.label
    sr = _surfrelax(ref)
    gm_file = _example_data.find_one(sr, "*_left_GM.off")
    left, right = F.mlr_get_surface_names(surf_path=gm_file)
    _same_names(left, L.leftNames, "leftNames")
    _same_names(right, L.rightNames, "rightNames")
    gm = load_surf_off(gm_file)
    assert gm.vtcs.shape[0] == int(_num(L.gmNvtcs))
    base = import_surface_off(None, params=left)
    np.testing.assert_array_equal(_row(base.coordMap.dims), _row(L.coordMapDims))
    inner = np.asarray(base.coordMap.innerCoords, dtype=float).reshape(-1, 3)
    outer = np.asarray(base.coordMap.outerCoords, dtype=float).reshape(-1, 3)
    c2 = np.maximum(inner[:, 1], outer[:, 1])
    centres = [int(np.argmin(np.abs(c2 - 100))) + 1, int(np.argmax(c2)) + 1]     # 1-based
    assert centres == [int(x) for x in _row(L.centreVertex)]
    for k, R in enumerate(as_list(L.region)):
        centre = gm.vtcs[centres[k] - 1]
        d = np.sqrt(((gm.vtcs - centre) ** 2).sum(axis=1))
        vno = np.flatnonzero(d <= 10)
        np.testing.assert_array_equal(vno, _row(R.vno).astype(int))
        label = os.path.join(str(tmp_path), str(R.fileName))
        _write_label(label, vno, gm.vtcs[vno])
        roi = F.mlr_import_freesurfer_label(label, left_surface_names=left,
                                            right_surface_names=right)
        intended = np.vstack([mround(dd * inner[vno] + (1 - dd) * outer[vno])
                              for dd in mcolon(0, 0.1, 1).ravel()])
        intended = np.unique(intended, axis=0)
        intended = intended[np.lexsort((intended[:, 0], intended[:, 1], intended[:, 2]))]
        np.testing.assert_array_equal(roi.coords.T, intended)
        if not is_empty(R.error):
            # MATLAB failed (sub2ind): the port fails the same way when asked to
            assert "subscript" in str(R.error).lower(), str(R.error)
            with pytest.raises(MatlabError, match="Out of range subscript"):
                F.mlr_import_freesurfer_label(label, left_surface_names=left,
                                              right_surface_names=right,
                                              fix_out_of_range=False)
            continue
        S = R.roi
        assert isinstance(S, MatStruct), f"region {k + 1}: no ROI recorded"
        assert list(roi.keys()) == _cellstr(S["fieldnames"])
        assert roi.name == str(S.name) == str(R.fileName)
        np.testing.assert_array_equal(np.asarray(roi.coords, dtype=float),
                                      np.asarray(S.coords, dtype=float))        # order too
        np.testing.assert_array_equal(_row(roi.voxelSize), _row(S.voxelSize))
        np.testing.assert_array_equal(np.asarray(roi.xform, dtype=float),
                                      np.asarray(S.xform, dtype=float))
        assert roi.createdBy == str(S.createdBy)
        assert roi.color == str(S.color)
        assert is_empty(S.vertexNums) and "surface" not in roi     # isroi removed roi.surface


# ----------------------------------------------------------------------------------------------
# E. uicontrols as mlrAdjustGUI makes them
# ----------------------------------------------------------------------------------------------
def _callback(*args):
    pass


# section E's controls: the property pairs anatomy_check sets on each, in its order (those of
# mlrAnatomyPlugin.m:28-76; 'created' is a control with none)
E_CONTROLS = {
    "created": [],
    "overlayPopup": ["style", "popup", "position", [0.22, 0.68, 0.72, 0.07],
                     "String", ["none", "yellow", "magenta"], "Callback", _callback],
    "listboxPopup": ["style", "popupmenu", "position", [0.01, 0.92, 0.98, 0.07],
                     "Callback", _callback, "String", ["empty"], "Value", 1],
    "radio": ["style", "radio", "position", [0.22, 0.52, 0.15, 0.07], "String", "X",
              "Callback", _callback, "Visible", "off"],
    "checkbox": ["style", "checkbox", "position", [0.01, 0.84, 0.48, 0.07],
                 "String", "MultiDisplay", "Callback", (_callback, "base")],
    "slider": ["style", "slider", "position", [0.22, 0.76, 0.57, 0.07], "String", "Alpha",
               "SliderStep", [0.1, 0.25], "Callback", _callback],
    "rotateSlider": ["style", "slider", "position", [0.22, 0.44, 0.57, 0.07], "String", "Rotate",
                     "SliderStep", np.array([1.0, 15.0]) / 360, "Callback", _callback,
                     "Max", 360, "Min", 0, "Visible", "off"],
    "centerSlider": ["style", "slider", "position", [0.22, 0.28, 0.57, 0.07], "String", "Rotate",
                     "SliderStep", np.array([1.0, 10.0]) / 200, "Callback", _callback,
                     "Max", 100, "Min", -100, "Visible", "off"],
    "edit": ["style", "edit", "position", [0.8, 0.76, 0.19, 0.07], "Callback", _callback],
    "text": ["style", "text", "position", [0.01, 0.76, 0.2, 0.07], "String", "Alpha"],
}


def _uicontrols(ref):
    U = ref.get("uicontrol")
    if U is None:
        pytest.skip("validation/reference_anatomy.mat was made before anatomy_check's section E: "
                    "run anatomy_check again")
    if not is_empty(U.get("error")):
        pytest.skip(f"anatomy_check's section E failed in MATLAB: {U.error}")
    return U


def _text(x) -> str:
    return "" if is_empty(x) else str(x)


def _value(x):
    """A uicontrol's Value as the model keeps it: a float, a tuple of floats, None for []."""
    if is_empty(x):
        return None
    a = _row(x)
    return float(a[0]) if a.size == 1 else tuple(float(t) for t in a)


def test_a_number_set_as_an_edit_boxs_string(ref):
    """set(h,'String',x) on an edit box: what get(h,'String') returns, of class char, is what the
    panel model stores (core/panels.py uicontrol_number_text: '%g' as measured, not num2str); and
    num2str itself (mlab.num2str)."""
    from mrpytools import mlab
    from mrpytools.core import panels as P
    U = _uicontrols(ref)
    values = _row(U.editValues)
    strings, classes, errors = _cells(U.editString), _cells(U.editClass), _cells(U.editError)
    assert len(values) == len(strings) == len(classes) == len(errors) == 8
    edit = P.add_control(P.Panel(1, "anatomy_check E", 0.5), "edit", "style", "edit")
    compared = 0
    for x, s, cls, err in zip(values, strings, classes, errors):
        if not is_empty(err):
            continue                # (MATLAB refused the number: nothing to compare)
        what = f"set(h,'String',{float(x)!r}) in MATLAB {U.matlabVersion}"
        assert _text(cls) == "char", f"{what}: get(h,'String') is a {_text(cls)}, not text"
        edit.set("String", x)
        assert edit.get("String") == _text(s) == P.uicontrol_number_text(x), what
        compared += 1
    assert compared, "MATLAB refused every number: the model's text of a number is unverified"
    # num2str itself (Combine/Transform's expressions use mlab.num2str)
    for x, s in zip(_row(U.num2strValues), _cells(U.num2str)):
        assert mlab.num2str(x) == _text(s), f"num2str({float(x)!r})"


def test_uicontrol_defaults_are_the_panel_models(ref):
    """Each control made as mlrAdjustGUI makes it, with the same property pairs, in the panel
    model (core/panels.py add_control): Style, Value (a popup made without one), Min, Max,
    SliderStep, String, HorizontalAlignment, Units, Visible and Enable as MATLAB's get returns
    them."""
    from mrpytools.core import panels as P
    U = _uicontrols(ref)
    assert _text(U.createdBeforeUnits.Units) != "normalized"     # (addControl's set makes it so)
    panel = P.Panel(1, "anatomy_check E", 0.5)
    compared = []
    for name, props in E_CONTROLS.items():
        M = U[name]
        if not is_empty(M.get("error")):
            continue                # (MATLAB could not make it: nothing to compare)
        c = P.add_control(panel, name, *props)
        warned = "" if is_empty(M.warning) else f"; MATLAB warned: {_text(M.warning)}"
        what = f"{name} (MATLAB {U.matlabVersion}{warned})"
        got = {p: c.get(p) for p in ("Style", "Value", "Min", "Max", "SliderStep", "String",
                                     "HorizontalAlignment", "Units", "Visible", "Enable")}
        string = _cellstr(M.String) if _text(M.StringClass) == "cell" else _text(M.String)
        if c.get("Style") in ("popupmenu", "listbox") and isinstance(string, str):
            string = [string] if string else []
        want = {"Style": _text(M.Style), "Value": _value(M.Value), "Min": _num(M.Min),
                "Max": _num(M.Max), "SliderStep": tuple(float(t) for t in _row(M.SliderStep)),
                "String": string, "HorizontalAlignment": _text(M.HorizontalAlignment).lower(),
                "Units": _text(M.Units), "Visible": _text(M.Visible), "Enable": _text(M.Enable)}
        assert got == want, what
        compared.append(name)
    assert "overlayPopup" in compared and "created" in compared, compared
