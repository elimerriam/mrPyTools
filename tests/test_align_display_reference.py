"""Compare mrAlign's image, its Talairach tool and its Check Alignment windows with MATLAB:
validation/mraligndisplay_check.m (suite 'mraligndisplay' of tests/_reference.py; the tests skip
while validation/reference_mraligndisplay.mat is missing). The script ran mrTools' own code --
refreshAlignDisplay on mrAlign's window, talairach driven through its dialog's callbacks and its
mouse handler, setTalXform_Callback, checkAlignmentGUI -- and harvested what they made.

A. refreshAlignDisplay: the image of 17 states (orientations, alpha, Overlay, Transpose, Flip,
   xforms, NaN, a constant clip, single precision, edges) -- align/display.py, to 1e-12.
B. talairach: after every step of seven runs (clicks at the CurrentPoint MATLAB read, edits,
   arrows, OK / Cancel, a window closed, the dialog's close button), gTalairach's state, the
   views' images, titles, labels, pointers and the dialog's fields -- align/talairach.py with
   ``matlab=True`` (its pos(3) = currentPos(2)); where MATLAB's redraw fails (a point outside the
   view volume) the port's views go to the nearest slice instead, the rest is compared; the
   talinfo returned; the views' ticks.
C. setTalXform_Callback: the base .mat saved (vol2tal, talInfo), exportTal2Session; the vol2tal
   initialisation and a path with a blank fail in MATLAB and work here.
D. checkAlignmentGUI on 5 and 12 slices and with constant slices: title per correction, window
   colour, controls, axes, images, the colours MATLAB's colour limits give, slider.
E. setTalXform_Callback's arithmetic. F. MATLAB's default ticks (talairach.py auto_ticks)."""

import os

import numpy as np
import pytest

from _reference import SUITES, reference
from mrpytools import mlab
from mrpytools.align import checkfig as C
from mrpytools.align import talairach as T
from mrpytools.align.display import refresh_align_display
from mrpytools.align.state import new_state
from mrpytools.core.validate import isbase
from mrpytools.io import matfile, nifti
from mrpytools.io.matfile import MatStruct, is_empty
from mrpytools.plot.figure import Image, image_rgb

pytestmark = pytest.mark.matlab_reference("mraligndisplay")
if "mraligndisplay" not in SUITES:      # (until tests/_reference.py registers the suite)
    pytest.skip("MATLAB reference suite 'mraligndisplay' is not registered in "
                "tests/_reference.py yet", allow_module_level=True)

DISPLAY_CASES = ["so1", "so2_alpha", "so3_transpose", "so3_flip", "so1_both", "overlay_off",
                 "rot_scale", "oblique", "outside", "no_inplanes", "const_clip", "sforms",
                 "single", "edge_last", "edge_first", "nan_inplane", "nan_inplane_shift"]
TAL_RUNS = ["full", "cancel", "closefig", "talinfo", "outside", "closebutton", "fourD"]
SETTAL_CASES = ["scratch", "talInfo", "vol2tal", "blank", "cancel"]
CHECKFIG_CASES = ["corr0", "corr1", "corr2", "slices12", "constant"]


@pytest.fixture(scope="module")
def ref():
    return reference("mraligndisplay")


@pytest.fixture(autouse=True)
def _close_tools():
    yield
    t = T.current_tool()
    if t is not None:
        t.close()
    g = C.open_check_alignment()
    if g is not None:
        g.close()


def _cells(x):
    return mlab.as_cell_items(x)


def _section(ref, name):
    s = ref[name]
    err = s.get("error", "") if isinstance(s, MatStruct) else ""
    if err:
        pytest.fail(f"MATLAB's part '{name}' failed: {err}")
    return s


def _by_name(items, name, key="name"):
    for it in _cells(items):
        if str(it[key]) == name:
            return it
    pytest.fail(f"no case {name!r} in the reference")


def _arr(x):
    return np.asarray(x, dtype=float) if x is not None else np.zeros((0,))


def _text(x) -> str:
    """A char MATLAB saved ('' may come back as None)."""
    return "" if x is None else str(x)


def _labels(x) -> list:
    """XTickLabel / YTickLabel as MATLAB returned them (a cell column, or a char matrix)."""
    if x is None:
        return []
    if isinstance(x, str):
        return [s.strip() for s in x.splitlines()] if "\n" in x else [x.strip()]
    if isinstance(x, np.ndarray) and x.dtype.kind in "US":
        return ["".join(r).strip() for r in np.atleast_2d(x)]
    return [str(s).strip() for s in _cells(x)]


# ==============================================================================================
# A. refreshAlignDisplay
# ==============================================================================================
def _display_state(a, c):
    s = new_state()
    vol = a.volumeSingle if c.volumeKind == "single" else a.volume
    s.volume = np.asarray(vol)
    clip = a.volumeClip if is_empty(c.volumeClip) else c.volumeClip
    s.volume_clip = _arr(clip).ravel()
    kind = str(c.inplanesKind)
    if kind == "none":
        s.inplanes = None
    elif kind == "single":
        s.inplanes = np.asarray(a.inplanes, dtype=np.float32)
    elif kind == "same":
        s.inplanes = s.volume
    elif kind == "nan":
        s.inplanes = np.asarray(a.inplanesNan, dtype=float)
    else:
        s.inplanes = np.asarray(a.inplanes, dtype=float)
    s.inplanes_clip = s.volume_clip if kind == "same" else _arr(a.inplanesClip).ravel()
    s.xform = _arr(c.xform)
    s.gui_xform = _arr(c.guiXform)
    s.slice_orientation = int(c.sliceOrientation)
    s.coords = [int(v) for v in _arr(c.coords).ravel()]
    s.gui.alpha = float(c.alpha)
    s.gui.overlay = bool(c.overlay)
    s.gui.transpose = bool(c.transpose)
    s.gui.flip = bool(c.flip)
    s.base_cmap = _arr(a.baseCmap)
    s.overlay_cmap = _arr(a.overlayCmap)
    return s


def test_display_colormaps_are_the_states(ref):
    a = _section(ref, "display")
    s = new_state()
    assert np.array_equal(_arr(a.baseCmap), s.base_cmap)
    assert np.allclose(_arr(a.overlayCmap), s.overlay_cmap, rtol=0, atol=1e-15)


@pytest.mark.parametrize("name", DISPLAY_CASES)
def test_display_case(ref, name):
    a = _section(ref, "display")
    c = _by_name(a.cases, name)
    assert not c.error, f"MATLAB's refreshAlignDisplay failed for {name}: {c.error}"
    img = refresh_align_display(_display_state(a, c))
    want = _arr(c.img)
    assert img.shape == want.shape, (img.shape, want.shape)
    diff = np.abs(img - want)
    assert np.all(diff <= 1e-12), (
        f"{name}: {int(np.count_nonzero(diff > 1e-12))} of {diff.size // 3} pixels differ, "
        f"at most {float(diff.max()):.3g}")


# ==============================================================================================
# B. talairach
# ==============================================================================================
def _write_volume(path, data, qform):
    h = MatStruct()
    h.qform44 = _arr(qform)
    h.qform_code = 1.0
    h = nifti.create_header(h, np.asarray(data, dtype=float))
    nifti.write_nifti(str(path), np.asarray(data, dtype=float), h, prec="float32")
    return str(path)


class _Replay:
    """A MATLAB run replayed on the port: the same file name in tmp_path, the same steps.
    ``dialogs``: the keyword arguments of each 'Set Talairach Points' dialog the tool opened (its
    callbacks, which a GUI's dialog calls: the headless UI opens none)."""

    def __init__(self, b, run, tmp_path, monkeypatch, headless_ui):
        self.b, self.run = b, run
        d = tmp_path / "tal"
        d.mkdir(exist_ok=True)
        self.mpath = str(b.filename)
        self.ppath = _write_volume(d / "talvol.nii", b.volume, b.qform)
        self.done = []
        self.dialogs = []
        name = str(run.name)
        if name == "fourD":
            self.mpath = str(b.filename4)
            self.ppath = _write_volume(d / "talvol4.nii", b.volume4, b.qform)
        orig = headless_ui.params_dialog

        def params_dialog(title, info, defaults=None, **kw):
            if name == "fourD" and title == "Choose volume to use (0 for mean)":
                return {"volNum": 2.0}
            if title == T.DIALOG_TITLE:
                self.dialogs.append(kw)
            return orig(title, info, defaults, **kw)
        monkeypatch.setattr(headless_ui, "params_dialog", params_dialog)
        if name == "talinfo":
            arg = MatStruct(dict(b.talinfoIn.items()))
            arg.filename = self.ppath
        else:
            arg = self.ppath
        self.tool = T.talairach(arg, on_done=self.done.append, matlab=True)
        assert self.tool is not None

    def apply(self, st):
        t = self.tool
        action = str(st.action)
        if action == "click":
            p = _arr(st.click.point).ravel()
            t.click(int(st.view), p[0], p[1])
        elif action == "edit":
            name = str(st.name)
            value = st.value
            if isinstance(value, np.ndarray) and value.size > 1:
                value = _arr(value).ravel()
            elif not isinstance(value, str):
                value = float(np.ravel(value)[0])
            t.edit(**{name: value})
        elif action == "step":
            t.step(str(st.name), float(st.value))
        elif action == "closefig":
            h = t.handles[int(st.view) - 1]
            h.window_closed()
        elif action == "closereq":
            # the dialog's close button: the port's dialog (gui/paramsdialog.py) calls the
            # cancel_callback it was given
            dialogs = getattr(self, "dialogs", None)
            if dialogs:
                dialogs[-1]["cancel_callback"]()
            else:
                t.cancel()
        elif action == "ok":
            t.ok_pressed()
        elif action == "cancel":
            t.cancel()
        else:
            raise AssertionError(f"unknown step {action}")


def _crashed(st) -> bool:
    """MATLAB's step failed in its redraw: a point outside the view volume."""
    err = str(st.get("error", "") or "")
    return bool(err) and ("ndex" in err or "exceeds" in err or "position" in err)


def _compare_state(rp, st, where):
    t = rp.tool
    s = st.state
    crashed = _crashed(st)
    if "vol2view" in s:
        assert np.allclose(t.vol2view, _arr(s.vol2view), rtol=0, atol=1e-12), where
    for name in T.REF_POINTS:
        if name in s:
            assert np.allclose(t.points[name], _arr(s[name]).ravel(), rtol=0, atol=1e-12), \
                (where, name, t.points[name], s[name])
    if "displayPoints" in s:
        assert float(t.display_points) == float(s.displayPoints), where
    if "ACPCSliceCoords" in s:
        if is_empty(s.ACPCSliceCoords):
            assert t.acpc_slice_coords is None, where
        else:
            assert np.allclose(t.acpc_slice_coords, _arr(s.ACPCSliceCoords), rtol=0,
                               atol=1e-9), where
    if "pos" in s:
        mpos = [int(v) for v in _arr(s.pos).ravel()]
        if crashed:
            want = [min(max(v, 1), n) for v, n in zip(mpos, t.dim)]
            assert t.pos == want, (where, "the port's nearest slice", t.pos, mpos)
        else:
            assert t.pos == mpos, (where, t.pos, mpos)
    return crashed


def _compare_views(rp, st, where, crashed):
    t = rp.tool
    for i, w in enumerate(_cells(st.views)):
        h = t.handles[i]
        if not float(w.open):
            assert h is None or h.closed, (where, i)
            continue
        assert h is not None and not h.closed, (where, i)
        assert _text(w.pointer) == t.pointer[i], (where, i, w.pointer, t.pointer[i])
        p = h.spec.panels[0]
        assert _text(w.title).replace(rp.mpath, rp.ppath) == p.title, (where, w.title, p.title)
        assert (_text(w.xlabel), _text(w.ylabel)) == (p.xlabel, p.ylabel), where
        assert h.spec.name == _text(w.name), where
        if crashed or "cdata" not in w:
            continue
        want = _arr(w.cdata)
        got = p.image.data
        assert got.shape == want.shape, (where, i, got.shape, want.shape)
        assert np.array_equal(np.isnan(got), np.isnan(want)), (where, i, "NaN")
        assert np.allclose(got, want, rtol=0, atol=1e-9, equal_nan=True), (
            where, i, float(np.nanmax(np.abs(got - want))))


def _compare_fields(rp, st, where):
    f = st.get("fields")
    if f is None or not isinstance(f, MatStruct):
        return
    shown = rp.tool.shown
    for k in ("setPoint", "displayPlane", "straighten", "showPoint"):
        if k in f:
            assert str(f[k]) == str(shown[k]), (where, k, f[k], shown[k])
    for k in ("currentX", "currentY", "currentZ", "displayPoints"):
        if k in f:
            assert float(np.ravel(f[k])[0]) == float(np.ravel(shown[k])[0]), (where, k)
    for k in T.REF_POINTS:
        if k in f:
            assert np.allclose(_arr(f[k]).ravel(), _arr(shown[k]).ravel(), rtol=0,
                               atol=1e-12), (where, k)


def _talinfo_equal(got, want, rp):
    assert got is not None
    for k in T.REF_POINTS:
        assert np.allclose(_arr(got[k]).ravel(), _arr(want[k]).ravel(), rtol=0, atol=1e-12), k
    assert np.allclose(got.vol2view, _arr(want.vol2view), rtol=0, atol=1e-12)
    assert str(got.filename) == str(want.filename).replace(rp.mpath, rp.ppath)
    assert got.fieldnames == list(want.fieldnames), (got.fieldnames, list(want.fieldnames))


@pytest.mark.parametrize("name", TAL_RUNS)
def test_talairach_run(ref, name, tmp_path, monkeypatch, headless_ui):
    b = _section(ref, "talairach")
    run = _by_name(b.runs, name)
    assert float(run.ready), f"the dialog never came up in MATLAB ({run.timerError})"
    steps = _cells(run.steps)
    rp = _Replay(b, run, tmp_path, monkeypatch, headless_ui)
    if name == "fourD":
        assert str(run.volDialog) == "answered"
        assert np.allclose(rp.tool.vol, _arr(b.volume4)[:, :, :, 1])
    init = steps[0]
    assert str(init.action) == "init"
    crashed = _compare_state(rp, init, (name, "init"))
    _compare_views(rp, init, (name, "init"), crashed)
    _compare_fields(rp, init, (name, "init"))
    v0 = _cells(init.views)[0]
    if "colormap" in v0:
        assert np.allclose(_arr(v0.colormap), T.talairach_colormap(), rtol=0, atol=1e-15)
    if "plotBoxAspectRatio" in v0:
        assert np.allclose(_arr(v0.plotBoxAspectRatio).ravel(), [1, 1, 1])  # axis square
    for k, st in enumerate(steps[1:], start=1):
        where = (name, k, str(st.action), str(st.get("name", "")))
        if name == "closefig" and str(st.action) == "closefig" and int(run.stepsRun) == k \
                and run.talinfo is not None and not is_empty(run.talinfo):
            pytest.xfail("MATLAB's talairach returned when a view was closed in this run "
                         "(endHandler's uiresume reached the figure it waits on); the port keeps "
                         "the dialog, as MATLAB does when the user closes a window "
                         "(docs/differences_mralign_display.md)")
        rp.apply(st)
        if rp.tool.ended:
            break
        crashed = _compare_state(rp, st, where)
        _compare_views(rp, st, where, crashed)
        _compare_fields(rp, st, where)
    want = run.talinfo
    if want is None or is_empty(want):
        assert rp.done == [None], rp.done
    else:
        assert len(rp.done) == 1
        _talinfo_equal(rp.done[0], want, rp)


def test_talairach_outside_click_fails_in_matlab(ref, tmp_path, monkeypatch, headless_ui):
    """The edit after a click outside the image: MATLAB's redraw fails (pos(2) = 40 > 28); the
    port's views go to the nearest slice."""
    b = _section(ref, "talairach")
    run = _by_name(b.runs, "outside")
    steps = _cells(run.steps)
    assert _crashed(steps[2]), steps[2].get("error")


def test_talairach_close_button(ref, tmp_path, monkeypatch, headless_ui):
    """The dialog's close button. The port's is Cancel: the tool ends with nothing. MATLAB's
    altCloseHandler sets gParams.ok = -1 and uiresume's the current figure -- the dialog, which
    the script makes current as a click on it does --, while talairach's bare uiwait waits on the
    figure current when it began (mrParamsDialog's hidden help figure): expected to do nothing,
    the dialog and the views staying until Cancel ends the run (docs/differences_mralign_display.md,
    'Other differences'). The other outcome -- talairach resumed and failing on its unset
    gTalairach.ok -- is reported as an xfail: then the docs need the other wording."""
    b = _section(ref, "talairach")
    run = _by_name(b.runs, "closebutton")
    assert float(run.ready), f"the dialog never came up in MATLAB ({run.timerError})"
    steps = _cells(run.steps)
    assert [str(s.action) for s in steps[:3]] == ["init", "edit", "closereq"]
    close = steps[2]
    assert not _text(close.error), close.error
    rp = _Replay(b, run, tmp_path, monkeypatch, headless_ui)
    rp.apply(steps[1])
    assert not rp.tool.ended
    rp.apply(close)
    assert rp.tool.ended and rp.done == [None]
    where = (f"talairach waited on {_text(steps[0].get('waiting'))!r}, the current figure was "
             f"{_text(close.get('gcfBefore'))!r} before the click, gParams.ok "
             f"{close.get('gParamsOk')!r}")
    err = _text(run.error)
    if err:
        assert int(run.stepsRun) == 2, (run.stepsRun, err)
        pytest.xfail(f"MATLAB's close button resumed talairach, which then failed "
                     f"({err.splitlines()[0]}; {where}): docs/differences_mralign_display.md "
                     "says it probably does nothing -- correct it")
    assert int(run.stepsRun) == 3, (run.stepsRun, where)          # Cancel ran after it
    assert float(close.dialogOpen) == 1.0, where                  # the dialog stayed ...
    assert all(float(w.open) for w in _cells(close.views)), where   # ... and the views
    assert run.talinfo is None or is_empty(run.talinfo)            # Cancel: []


def test_talairach_ticks(ref, tmp_path, monkeypatch, headless_ui):
    """Each view's ticks ('full' run, as it opened): MATLAB's y labels flipped as dispVolumeSlice
    flips them (label t at YLim(2) - t), and the port's -- view_ticks and the panel's ticks on its
    unit square -- equal to MATLAB's XTick, XTickLabel, YTick and YTickLabel. Where MATLAB chose
    other tick values than auto_ticks (its rule also weighs the axes' size in pixels, which the
    figure positions mlrSmartfig remembers set), that view is reported as an xfail."""
    b = _section(ref, "talairach")
    run = _by_name(b.runs, "full")
    w = _cells(_cells(run.steps)[0].views)
    rp = _Replay(b, run, tmp_path, monkeypatch, headless_ui)
    off = []
    for i, v in enumerate(w):
        ylim2 = _arr(v.ylim).ravel()[1]
        yt = [float(y) for y in _arr(v.ytick).ravel()]
        labels = _labels(v.yticklabel)
        assert [float(s) for s in labels] == [float(ylim2 - y) for y in yt], (i, labels, yt)
        xt = [float(x) for x in _arr(v.xtick).ravel()]
        port = rp.tool.view_ticks(i + 1)
        if xt != port["xtick"] or not np.allclose(yt, port["ytick"], rtol=0, atol=1e-9):
            off.append((i, xt, labels, list(_arr(v.axesPixels).ravel())))
            continue
        assert port["yticklabel"] == labels, (i, port["yticklabel"], labels)
        assert port["xticklabel"] == _labels(v.xticklabel), (i, port["xticklabel"], v.xticklabel)
        nrows, ncols = _arr(v.cdata).shape
        p = rp.tool.handles[i].spec.panels[0]
        assert np.allclose(p.xticks, [(x - 0.5) / ncols for x in xt], rtol=0, atol=1e-12)
        assert np.allclose(p.yticks, [(y - 0.5) / nrows for y in yt], rtol=0, atol=1e-12)
        assert p.xticklabels == port["xticklabel"] and p.yticklabels == labels
    if off:
        pytest.xfail(f"MATLAB chose other ticks for the axes it had (its size: the figure "
                     f"positions mlrSmartfig remembers): {off}")


# ==============================================================================================
# C. setTalXform_Callback
# ==============================================================================================
def _settal_replay(b, cc, tmp_path, headless_ui):
    d = tmp_path / str(cc.folder)
    d.mkdir()
    path = _write_volume(d / "talvol.nii", b.volume, b.qform)
    base = MatStruct(dict(cc.volBase.items()))
    base.data = np.asarray(b.volume, dtype=float)
    base.name = path
    if "talInfo" in base and isinstance(base.talInfo, MatStruct):
        base.talInfo = MatStruct(dict(base.talInfo.items()))
    _, base = isbase(base)
    s = new_state()
    s.volume_path = path
    s.vol_base = base
    out = []
    tool = T.set_tal_xform(s, on_done=out.append, matlab=True)
    assert tool is not None
    rp = type("RP", (), {})()
    rp.tool, rp.mpath, rp.ppath, rp.done = tool, str(cc.filename), path, out
    steps = _cells(cc.run.steps)
    for st in steps[1:]:
        _Replay.apply(rp, st)
        if tool.ended:
            break
    return s, path, out, steps


@pytest.mark.parametrize("name", SETTAL_CASES)
def test_set_tal_xform_case(ref, name, tmp_path, headless_ui):
    b = _section(ref, "talairach")
    c = _section(ref, "settal")
    cc = _by_name(c.cases, name)
    assert not cc.error, cc.error
    s, path, out, steps = _settal_replay(b, cc, tmp_path, headless_ui)
    mat = os.path.splitext(path)[0] + ".mat"
    init = steps[0]
    for n in T.REF_POINTS:
        if n in init.state:
            # (MATLAB's points from a vol2tal are columns; the same numbers)
            assert np.allclose(T.vol2tal_to_points(cc.volBase.vol2tal)[n].ravel()
                               if name == "vol2tal" else _arr(init.state[n]).ravel(),
                               _arr(init.state[n]).ravel(), atol=1e-9)
    if name == "vol2tal":
        err = _text(cc.run.error)
        assert "dimension" in err or "agree" in err, err      # talPoints*pinv(points)
        assert not float(cc.matExists)
        assert os.path.isfile(mat)                            # the port: fixed
        assert np.allclose(s.vol_base.vol2tal, _arr(cc.volBase.vol2tal), atol=1e-9)
        return
    if name == "blank":
        assert _text(cc.run.error), "MATLAB's eval('save ...') with a blank in the path failed"
        assert not float(cc.matExists)
        assert os.path.isfile(mat)                            # the port: fixed
        assert np.allclose(s.vol_base.vol2tal, _arr(cc.volBaseAfter.vol2tal), atol=1e-9)
        return
    if name == "cancel":
        assert not float(cc.matExists) and not os.path.exists(mat) and out == [None]
        assert str(cc.exportEnable) == "off" and not s.gui.menu_enabled["exportTal2Session"]
        return
    assert not _text(cc.run.error), cc.run.error
    assert float(cc.matExists) and os.path.isfile(mat)
    saved = matfile.loadmat(mat)["base"]
    want = cc.saved
    assert np.allclose(saved.vol2tal, _arr(want.vol2tal), rtol=0, atol=1e-9)
    assert saved.data is None and saved.hdr is None and is_empty(want.data)
    for n in T.REF_POINTS:
        assert np.allclose(_arr(saved.talInfo[n]).ravel(), _arr(want.talInfo[n]).ravel())
    assert str(saved.talInfo.filename) == str(want.talInfo.filename).replace(
        str(cc.filename), path)
    assert saved.talInfo.fieldnames == list(want.talInfo.fieldnames)
    assert saved.fieldnames == list(want.fieldnames)
    assert str(cc.exportEnable) == "on" and s.gui.menu_enabled["exportTal2Session"]


# ==============================================================================================
# D. checkAlignmentGUI
# ==============================================================================================
def _image_axes(axes_list) -> list:
    """The axes that hold an image, left to right."""
    axes = [a for a in _cells(axes_list) if a.cdata is not None and not is_empty(a.cdata)]
    return sorted(axes, key=lambda a: _arr(a.position).ravel()[0])


def _colours_as_matlab(a, p, where):
    """The colours MATLAB draws in axes ``a`` -- its CData through its CLim (caxis' rule) into
    gray(256) -- against those the port's panel ``p`` draws (plot/figure.py image_rgb)."""
    cdata = _arr(a.cdata)
    clim = _arr(a.clim).ravel()
    want = image_rgb(Image(cdata, cmap=mlab.gray(256), clim=(float(clim[0]), float(clim[1]))))
    got = image_rgb(p.image)
    if np.array_equal(got, want):
        return
    fin = cdata[np.isfinite(cdata)]
    constant = fin.size > 0 and float(fin.max()) == float(fin.min())
    pytest.fail(f"{where}: the port's colours differ from MATLAB's (CLim {clim.tolist()}, "
                f"CLimMode {_text(a.get('climMode'))!r})"
                + (" -- a constant image: MATLAB's automatic colour limits for constant data "
                   "give another colour than plot/figure.py's rule for a constant image (the "
                   "first colour); checkfig's panels need MATLAB's limits as their clim, or "
                   "plot/figure.py MATLAB's rule" if constant else ""))


@pytest.mark.parametrize("name", CHECKFIG_CASES)
def test_check_alignment_figure(ref, name):
    """checkAlignmentGUI against MATLAB's figure: the title for the correction, the window's
    colour and size, the controls (a record of checkAlignmentGUI.fig: the port puts them in a
    dialog), the slider, the three axes and their images, the colours MATLAB's colour limits give
    (the 'constant' case's first slice is constant in each volume: imagesc's automatic CLim for
    constant data), the colormap, the images after the slider moved to 3.4.

    The axes positions are compared with checkfig's AXES_POSITIONS, a record of
    sliceSlider_Callback's subplot positions that the window does not use (a FigureSpec has no
    axes positions); what the window shows -- three equal cells side by side, vol1 to vol3 --
    is checked against MATLAB's axes. The 5-slice cases' SliderStep is 10/4, above 1: if R2025b
    refuses it, MATLAB's Show Mosaic fails for fewer than 11 slices (an xfail: the port shows
    them), and the 12-slice cases carry the comparison of the images."""
    d = _section(ref, "checkfig")
    cc = _by_name(d.cases, name)
    vols = [_arr(cc.vol1), _arr(cc.vol2), _arr(cc.vol3)]
    n = vols[0].shape[2]
    err = _text(cc.error)
    if err and n < 11 and "sliderstep" in err.lower():
        pytest.xfail(f"R2025b refuses checkAlignmentGUI's SliderStep [1/(n-1) 10/(n-1)] above 1: "
                     f"Show Mosaic fails in MATLAB for {n} slices, the port shows them -- record "
                     f"it in docs/differences_mralign_display.md: {err.splitlines()[0]}")
    assert not err and not _text(cc.timerError), (err, cc.timerError)
    out = cc.out
    correction = int(cc.correction)
    g = C.check_alignment_gui(new_state(), vols[0], vols[1], vols[2], correction)
    spec = g.handle.spec
    assert str(out.name) == C.TITLES[correction] == g.title == spec.name
    assert np.allclose(_arr(out.color).ravel(), C.FIGURE["Color"])
    assert np.allclose(spec.bgcolor, _arr(out.color).ravel())         # the window's colour
    # (the size in characters as the .fig has it: MATLAB converts through pixels)
    assert np.allclose(_arr(out.positionCharacters).ravel()[2:], C.FIGURE["Position"][2:],
                       atol=0.5)
    controls = {str(c.tag): c for c in _cells(out.controls)}
    for tag, style, string, pos, size, callback in C.CONTROLS:
        c = controls[tag]
        assert str(c.style) == style
        s = c.string if isinstance(c.string, str) else _cells(c.string)[0]
        assert str(s) == string
        assert np.allclose(_arr(c.position).ravel(), pos, atol=1e-6)
        assert abs(float(c.fontSize) - size) < 1e-9
        if callback:
            assert callback in _text(c.callback), (tag, c.callback)
    sl = controls["sliceSlider"]
    st = g.slider_settings()
    assert (float(sl.min), float(sl.max), float(sl.value)) == (st["Min"], st["Max"], 1.0)
    axes = _image_axes(out.axes)
    assert len(axes) == 3
    pos = np.array([_arr(a.position).ravel() for a in axes])
    assert np.allclose(pos, C.AXES_POSITIONS, atol=1e-6)               # (a record, see above)
    assert np.allclose(pos[:, 1:], pos[0, 1:]) and np.all(np.diff(pos[:, 0]) >= pos[0, 2])
    assert (spec.nrows, spec.ncols) == (1, 3)
    assert [(p.row, p.col, p.rowspan, p.colspan) for p in spec.panels] == [
        (0, 0, 1, 1), (0, 1, 1, 1), (0, 2, 1, 1)]
    for k, (a, v, p) in enumerate(zip(axes, vols, spec.panels)):
        cdata = _arr(a.cdata)
        assert np.array_equal(cdata, v[:, :, 0]) and np.array_equal(p.image.data, v[:, :, 0])
        assert str(a.cdataMapping) == "scaled" and p.equal and p.axis_off
        fin = cdata[np.isfinite(cdata)]
        if fin.max() > fin.min():
            assert np.allclose(_arr(a.clim).ravel(), [fin.min(), fin.max()])   # imagesc
        _colours_as_matlab(a, p, (name, "slice 1", f"vol{k + 1}"))
    assert np.allclose(_arr(out.colormap), mlab.gray(256))
    after = _image_axes(cc.afterSlider)
    assert len(after) == 3
    g.slice_slider(3.4)
    for k, (a, v, p) in enumerate(zip(after, vols, g.handle.spec.panels)):
        assert np.array_equal(_arr(a.cdata), v[:, :, 2]) and np.array_equal(p.image.data,
                                                                            v[:, :, 2])
        _colours_as_matlab(a, p, (name, "slice 3", f"vol{k + 1}"))
    assert "uiresume" in str(cc.okCallback) or "okButton_Callback" in str(cc.okCallback)
    # last: the SliderStep MATLAB holds (5 slices: 10/4, which the port keeps as computed)
    step = _arr(sl.sliderStep).ravel()
    if not np.allclose(step, st["SliderStep"]):
        assert n < 11, (step, st["SliderStep"])
        pytest.xfail(f"MATLAB holds the SliderStep {step.tolist()} where checkAlignmentGUI sets "
                     f"{list(st['SliderStep'])} (above 1; its warning: "
                     f"{_text(cc.lastWarning)!r}): the port's slider_settings keep the computed "
                     "one -- docs/differences_mralign_display.md, 'Not verified'")


# ==============================================================================================
# E, F
# ==============================================================================================
def test_set_tal_xform_arithmetic(ref):
    e = _section(ref, "pure")
    assert np.array_equal(_arr(e.talPoints), T.tal_points_matrix())
    pts = T.vol2tal_to_points(e.vol2tal)
    for k, n in enumerate(T.REF_POINTS):
        assert np.allclose(pts[n].ravel(), _arr(e.points)[:3, k], rtol=0, atol=1e-9)
    t = MatStruct({n: _arr(e.pointsIn)[k] for k, n in enumerate(T.REF_POINTS)})
    assert np.allclose(T.points_to_vol2tal(t), _arr(e.talTransform), rtol=0, atol=1e-9)
    # MATLAB's columns: [AC;PC;...]' is 1 x 24, and talPoints*pinv(points) fails
    assert list(_arr(e.columnShape).ravel()) == [3, 1]
    assert list(_arr(e.columnPointsSize).ravel()) == [4, 24]
    assert str(e.columnError)


def test_default_ticks(ref):
    f = _section(ref, "ticks")
    for c in _cells(f.cases):
        assert not c.error, c.error
        rows, cols = (int(v) for v in _arr(c.imageSize).ravel())
        assert list(_arr(c.xtick).ravel()) == T.auto_ticks(0.5, cols + 0.5), (rows, cols, c.xtick)
        assert list(_arr(c.ytick).ravel()) == T.auto_ticks(0.5, rows + 0.5), (rows, cols, c.ytick)
