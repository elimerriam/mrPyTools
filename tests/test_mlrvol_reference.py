"""Compare Edit > Scan > View in mlrVol with MATLAB: validation/mlrvol_check.m (suite 'mlrvol' of
tests/_reference.py; the tests skip while validation/reference_mlrvol.mat is missing). The script
ran mrTools' own mlrVol and harvested its state (the global gVol), its figures' images (the
CData subimage made) and fields, and the mlrImage functions it uses.

A. mlrVol(data, h) for eight kinds of header: the axis info, the coordinate, the extra spaces,
   each view's image, title and labels; coordinates typed (the images, the Value and extra
   fields); an X typed out of range (MATLAB's fields: ``matlab=True``).
B. mlrImageXform: data, header and xform of every command (``matlab=True``); which calls error
   in MATLAB (the port raises the same with ``matlab=True``, and works by default).
C. mlrImageOrient. D. mlrnum2str and mlrImageHeaderDisp's text.
E. View in mlrVol on the example session's Averages scan 1: the header, the state, the images of
   two voxels, the fields ('Canonical magnet': MATLAB's vol2mag with ``matlab=True``).
F. The Controls, through MATLAB's own dialog callbacks: clip, Swap XY pressed once (MATLAB: no
   change -- ``matlab=True``) and twice, Flip X, shiftY (MATLAB: nothing), shiftX, rotateXY,
   xMin -- sizes, headers, coordinates, labels, images.
G. Two volumes: the alignment, the interpolated slices, the overlays, both rows, the cache's
   behaviour, displayInterpolated, toggleOverlay, overlayAlpha, adjustAlignment, the
   correlation figure's title."""

import os

import numpy as np
import pytest

from _reference import SUITES, reference
from mrpytools import mlab
from mrpytools.core.viewget_analysis import MatlabError
from mrpytools.io import mlrimage as mi
from mrpytools.io.matfile import MatStruct
from mrpytools.plot import mlrvol as M
from mrpytools.plot.figure import image_rgb8

pytestmark = pytest.mark.matlab_reference("mlrvol")
if "mlrvol" not in SUITES:                # (until tests/_reference.py registers the suite)
    pytest.skip("MATLAB reference suite 'mlrvol' is not registered in tests/_reference.py yet",
                allow_module_level=True)


@pytest.fixture(scope="module")
def ref():
    return reference("mlrvol")


@pytest.fixture(autouse=True)
def _close_displays():
    M._ONE_TIME_WARNINGS.clear()
    yield
    for d in M.open_displays():
        d.close(save_prefs=False)


def _cells(x):
    return mlab.as_cell_items(x)


def _section(ref, name):
    s = ref[name]
    err = s.get("error", "") if isinstance(s, MatStruct) else ""
    if err:
        pytest.skip(f"MATLAB could not run section {name.upper()}: {str(err).splitlines()[0]}")
    return s


def _vec(x):
    return np.ravel(np.asarray(x, dtype=float))


def _mat(x):
    return None if x is None or np.size(x) == 0 else np.asarray(x, dtype=float)


def _header(dim, qform, sform, pixdim):
    h = MatStruct()
    h.dim = np.asarray(_vec(dim)).reshape(1, -1)
    h.qform, h.sform = _mat(qform), _mat(sform)
    h.pixdim = np.asarray(_vec(pixdim)).reshape(1, -1)
    return mi.is_header(h)[1]


def _strings(x):
    return [str(s) for s in _cells(x)]


def _rgb(panel):
    return image_rgb8(panel.image)


def _compare_views(disp, views, row=0, base=False, what=""):
    panels = disp._base_panels if base else disp.handle.spec.panels
    for iv, w in enumerate(_cells(views)):
        p = panels[3 * row + iv]
        cdata = [np.asarray(c) for c in _cells(w.cdata)]
        assert p.title == str(w.title), (what, iv)
        if not cdata:                      # (axis off: an empty slice)
            assert p.image is None, (what, iv)
            continue
        gray = [c for c in cdata if c.ndim == 3 and np.array_equal(c[..., 0], c[..., 2])]
        target = gray[-1] if gray else cdata[-1]
        np.testing.assert_array_equal(_rgb(p), target, err_msg=f"{what} view {iv + 1}")
        assert (p.xlabel, p.ylabel) == (str(w.xlabel), str(w.ylabel)), (what, iv)


def _compare_state(disp, st, *, alt=True):
    vol = disp.vol
    assert vol.axis_dir == [int(x) for x in _vec(st.axisDir)]
    assert vol.axis_mapping == [int(x) for x in _vec(st.axisMapping)]
    assert vol.view_dim == [int(x) for x in _vec(st.viewDim)]
    assert vol.x_dim == [int(x) for x in _vec(st.xDim)]
    assert vol.y_dim == [int(x) for x in _vec(st.yDim)]
    assert vol.transpose == [int(x) for x in _vec(st.transpose)]
    assert vol.disp_axis_labels == _strings(st.dispAxisLabels)
    assert vol.coord[:len(_vec(st.coord))] == list(_vec(st.coord))
    if alt:
        assert vol.alt.names == _strings(st.altNames)
        assert vol.alt.short_names == _strings(st.altShortNames)
        for a, b in zip(vol.alt.xforms, _cells(st.altXforms)):
            np.testing.assert_allclose(a, np.asarray(b, dtype=float), atol=1e-9)


def _compare_fields(disp, fields, *, coords=True):
    shown = disp._coord_shown
    if coords:
        for i, s in enumerate(_strings(fields.coord)):
            assert float(shown[M._coord_name(i)]) == float(s), (i, s)
    value = str(fields.value)
    if value:
        assert shown.get("Value", "") == value
    extra = _strings(fields.extra)
    titles = _strings(fields.extraTitles)
    for t, s in zip(titles, extra):
        if s:
            assert float(shown[t]) == float(s), (t, s)


# ==============================================================================================
# A
# ==============================================================================================
def test_a_views_and_fields(ref):
    for c in _cells(ref.a):
        if c.error:
            pytest.fail(f"MATLAB case {c.name}: {str(c.error).splitlines()[0]}")
        h = _header([9, 8, 6, 3], c.qform, None, [2, 2, 3, 1])
        for matlab in (True, False):
            disp = M.mlr_vol(np.asarray(c.data, dtype=float), h, verbose=0, matlab=matlab,
                             imageOrientation=int(c.imageOrientation))
            _compare_state(disp, c.state)
            _compare_views(disp, c.views, what=f"{c.name} start")
            disp._text_handler(list(_vec(c.typed.coord)))
            _compare_views(disp, c.typed.views, what=f"{c.name} typed")
            _compare_fields(disp, c.typed.fields)
            disp._text_handler(list(_vec(c.typed2.coord)))
            _compare_views(disp, c.typed2.views, what=f"{c.name} typed2")
            _compare_fields(disp, c.typed2.fields)
            boxes = [float(x) for x in disp.vol.coord[:4]]
            boxes[0] = 14.0
            disp._text_handler(boxes)
            if matlab:                    # MATLAB writes coord(nDim) into the X field
                _compare_fields(disp, c.outOfRange.fields)
            else:
                assert disp._coord_shown["X"] == disp.vol.coord[0]
            disp.close(save_prefs=False)


# ==============================================================================================
# B, C, D
# ==============================================================================================
def _kwargs(command):
    items = _cells(command)
    return {str(items[i]): float(np.ravel(items[i + 1])[0]) for i in range(0, len(items), 2)}


def test_b_image_xform(ref):
    b = _section(ref, "b")
    h = _header([9, 8, 6], b.qform, b.sform, b.pixdim)
    data = np.asarray(b.data, dtype=float)
    for o in _cells(b.out):
        kw = _kwargs(o.command)
        what = f"{o.interp} {kw}"
        if o.error:
            with pytest.raises((MatlabError, NotImplementedError)):
                mi.image_xform(data, h, matlab=True, interpMethod=str(o.interp), verbose=0, **kw)
            continue
        d, h2, xform = mi.image_xform(data, h, matlab=True, interpMethod=str(o.interp),
                                      verbose=0, **kw)
        want = np.asarray(o.d, dtype=float)
        assert d.shape == want.shape, what
        assert np.array_equal(np.isnan(d), np.isnan(want)), what
        np.testing.assert_allclose(d[~np.isnan(d)], want[~np.isnan(want)], atol=1e-9,
                                   err_msg=what)
        for f in ("qform", "sform"):
            np.testing.assert_allclose(h2[f], o[f], atol=1e-9, err_msg=f"{what} {f}")
        np.testing.assert_allclose(_vec(h2.dim), _vec(o.dim), err_msg=what)
        np.testing.assert_allclose(_vec(h2.pixdim), _vec(o.pixdim), atol=1e-12, err_msg=what)
        np.testing.assert_allclose(xform, o.xform, atol=1e-9, err_msg=what)
    h4 = _header([7, 6, 5, 3], _qform(ref, "axial"), None, [2, 2, 3, 1.5])
    d4, h4b, _ = mi.image_xform(np.asarray(b.d4, dtype=float), h4, swapXZ=1, flipY=1, zMin=2,
                                verbose=0, matlab=True)
    np.testing.assert_array_equal(d4, np.asarray(b.d4out, dtype=float))
    np.testing.assert_allclose(_vec(h4b.dim), _vec(b.d4dim))
    np.testing.assert_allclose(h4b.qform, b.d4qform, atol=1e-12)
    # which calls error in MATLAB: the port with matlab=True raises them, the default works
    calls = {"shift4d": (b.d4, h4, dict(shiftX=1)), "rotate4d": (b.d4, h4, dict(rotateXY=15)),
             "shiftOneSlice": (b.d1, _header([7, 6, 1], _qform(ref, "axial"), None, [2, 2, 3]),
                               dict(shiftX=1, interpMethod="nearest")),
             "shiftOneSliceLinear": (b.d1, _header([7, 6, 1], _qform(ref, "axial"), None,
                                                   [2, 2, 3]),
                                     dict(shiftX=1, interpMethod="linear")),
             "cropNoQform": (b.data, _header([9, 8, 6], None, None, [2, 2, 3]), dict(xMin=3)),
             "rotateNoData": (b.data, h, dict(rotateXY=10, applyToData=0))}
    for name, (d, hh, kw) in calls.items():
        r = b.errors[name]
        if r.error:
            with pytest.raises(MatlabError):
                mi.image_xform(np.asarray(d, dtype=float), hh, verbose=0, matlab=True, **kw)
        else:
            out, h2, _ = mi.image_xform(np.asarray(d, dtype=float), hh, verbose=0, matlab=True,
                                        **kw)
            assert list(out.shape) == [int(x) for x in _vec(r.outSize)], name
        mi.image_xform(np.asarray(d, dtype=float), hh, verbose=0, **kw)     # the fix works


def _qform(ref, kind):
    for c in _cells(ref.a):
        if c.name == kind:
            return np.asarray(c.qform, dtype=float)
    raise KeyError(kind)


def test_c_image_orient(ref):
    c3 = _section(ref, "c")
    d = np.asarray(c3.data, dtype=float)
    for o in _cells(c3.out):
        q = _qform(ref, str(o.kind))
        h = _header([7, 6, 5, 2], q, q, [2, 2.5, 3, 1.5])
        out, h2, xform = mi.image_orient(str(o.orient), d, h)
        np.testing.assert_array_equal(out, np.asarray(o.d, dtype=float), err_msg=str(o.kind))
        for f in ("qform", "sform"):
            np.testing.assert_allclose(h2[f], o[f], atol=1e-12)
        np.testing.assert_allclose(_vec(h2.pixdim), _vec(o.pixdim), atol=1e-12)
        np.testing.assert_allclose(xform, o.xform, atol=0)
        ops, h3, _ = mi.orient_plan(str(o.orient), h, [7, 6, 5, 2])
        frames = np.stack([mi.apply_frame_ops(d[..., t], ops) for t in range(2)], axis=3)
        np.testing.assert_array_equal(frames, np.asarray(o.d, dtype=float))


def test_d_mlrnum2str_and_header_text(ref):
    dd = _section(ref, "d")
    for probe, want in zip(_cells(dd.probes), _cells(dd.out)):
        items = _cells(probe)
        kw = {}
        for a in items[1:]:
            k, v = str(a).split("=")
            kw[k] = int(v) if k != "sigfigs" else int(v)
            if k in ("compact", "tabs"):
                kw[k] = bool(int(v))
        assert mi.mlrnum2str(np.asarray(items[0], dtype=float), **kw) == str(want), (items, kw)
    h = _header([168, 204, 54, 160], dd.header.qform, dd.header.sform,
                [0.94117647, 0.94117647, 0.98999995, 1.5])
    h.vol2mag = np.asarray(dd.header.vol2mag, dtype=float)
    h.filename, h.ext, h.type = "/x/y/tseries.img", "img", "nifti"
    assert mi.header_disp_text(h) == str(dd.headerText).rstrip("\n")


# ==============================================================================================
# E: View in mlrVol on the example session
# ==============================================================================================
@pytest.mark.session
def test_e_view_in_mlrvol(ref, session_dir):
    from mrpytools.core.mlr import open_session, close_session
    from mrpytools.core.view import new_view, view_set
    e = _section(ref, "e")
    open_session(session_dir)
    try:
        for matlab in (True, False):
            v = new_view()
            view_set(v, "curGroup", "Averages")
            view_set(v, "curScan", 1)
            disp = M.mlr_vol(v, matlab=matlab)
            h = disp.vol.h
            for f in ("dim", "pixdim"):
                np.testing.assert_allclose(_vec(h[f]), _vec(e.h[f]), rtol=1e-7)
            for f in ("qform", "sform", "vol2mag"):
                np.testing.assert_allclose(h[f], e.h[f], atol=1e-6)
            _compare_state(disp, e.state, alt=matlab)
            if not matlab:                 # 'Canonical magnet': the sform's (MATLAB: vol2mag's)
                assert disp.vol.alt.names == _strings(e.state.altNames)
                np.testing.assert_allclose(disp.vol.alt.xforms[0],
                                           np.asarray(h.sform) @ M.shift_origin_xform(),
                                           atol=1e-9)
            _compare_views(disp, e.views, what="E start")
            disp._text_handler(list(_vec(e.typed.coord)))
            _compare_views(disp, e.typed.views, what="E typed")
            if matlab:
                _compare_fields(disp, e.typed.fields)
            disp.close(save_prefs=False)
        # what MATLAB printed: the header lines (the file names differ)
        printed = str(e.printed).split("\n")
        port = mi.header_disp_text(h).split("\n")
        k = next(i for i, ln in enumerate(port) if ln.startswith("type: "))
        assert port[k] in printed, "MATLAB's printout has no 'type:' line like the port's"
        start = printed.index(port[k])
        assert printed[start:start + len(port) - k] == port[k:]
    finally:
        close_session()


# ==============================================================================================
# F: the Controls
# ==============================================================================================
def test_f_controls(ref):
    f = _section(ref, "f")
    q = np.asarray(f.qform, dtype=float)
    h = _header([10, 12, 6], q, q, [2, 2, 3])
    disp = M.mlr_vol(np.asarray(f.data, dtype=float), h, verbose=0, matlab=True)
    disp.display_controls()
    names = [r[0] for r in disp.controls_params_info() if r[0] != "applyToHeader"]
    assert names == _strings(f.controlNames)
    for st in _cells(f.steps):
        what = f"{st.action} {st.name}"
        if st.error:
            pytest.fail(f"MATLAB's {what}: {st.error}")
        if st.action == "press":
            disp.adjust_vol(str(st.name), dict(disp._controls_shown))
        else:
            values = dict(disp._controls_shown)
            values[str(st.name)] = float(np.ravel(st.value)[0])
            gen = disp._controls_generation
            disp._controls_callback(gen, values)
        assert disp.vol.data.shape == [int(x) for x in _vec(st.dataSize)], what
        _compare_state(disp, st.state)
        np.testing.assert_allclose(disp.vol.h.qform, st.state.qform, atol=1e-9, err_msg=what)
        _compare_views(disp, st.views, what=what)
        for k in ("shiftX", "shiftY", "shiftZ", "xMin"):
            want = float(np.ravel(st.controls[k])[0])
            assert float(disp._controls_shown.get(k, 0)) == want, (what, k)


# ==============================================================================================
# G: two volumes
# ==============================================================================================
def _two(g, matlab):
    h1 = _header([12, 11, 7], g.q1, g.q1, [2, 2, 3])
    h2 = _header([10, 9, 6], g.q2, g.q2, [2.2, 2.1, 3.2])
    return M.mlr_vol(np.asarray(g.d1, dtype=float), h1, np.asarray(g.d2, dtype=float), h2,
                     verbose=0, matlab=matlab)


def _second_row_drawn(r) -> bool:
    """Whether MATLAB's harvest holds the second volume's last redraw (dispVolume(2): the second
    row and the overlays it puts on the first row's views, mlrVol.m:536-603). In two alignment
    steps of the 2026-11-30 run -- displayInterpolated ticked, setToIdentity -- the first row had
    lost its overlays (its own redraw, :565-568, clears the axes), the overlay objects held the
    new slices (the port's overlays, compared) and the second row still showed the previous
    step's images and titles: the second volume's subplot/subimage calls had drawn into another
    figure's axes (presumably the modal Controls dialog the timer drives, current after
    refreshDisplay's drawnow -- R2025a+ settles figure focus asynchronously). mlrVol.m's own
    code redraws the second row then (displayInterpolated: the slice interpolated on the first
    volume's grid, titled with its size), as the port does, so such a step is compared without
    its second row."""
    overlays = [c for c in _cells(r.overlayCData) if c is not None and np.size(c)]
    if not overlays:
        return True
    return all(len(_cells(w.cdata)) != 1 for w in _cells(r.row1))


def _compare_two(disp, r, what, matlab=False):
    """The two-volume display against MATLAB's harvest ``r``; returns whether the second row was
    compared (:func:`_second_row_drawn`)."""
    v2 = disp.vols[1]
    np.testing.assert_allclose(v2.xform, r.xform, atol=1e-9, err_msg=what)
    assert disp.vols[0].coord[:3] == list(_vec(r.coord1)[:3]), what
    if matlab:                             # (setTetheredCoord's coordinate takeover on a hit)
        for mine, theirs in ((v2.coord, r.coord2), (v2.cur_coord, r.curCoord2)):
            a, b = np.asarray(mine, dtype=float), _vec(theirs)
            n = min(a.size, b.size)
            assert np.array_equal(a[:n], b[:n], equal_nan=True), f"{what} coord2 {a} {b}"
    for k, (a, b) in enumerate(zip(v2.disp_slice, _cells(r.dispSlice))):
        assert np.array_equal(np.asarray(a, dtype=float), np.asarray(b, dtype=float),
                              equal_nan=True), f"{what} slice {k + 1}"
    for k in range(3):
        cd, ad = _cells(r.overlayCData)[k], _cells(r.overlayAlpha)[k]
        if cd is None or np.size(cd) == 0:
            continue
        np.testing.assert_array_equal(M._cmap_rgb8(v2.overlay_index[k], mlab.hot(256)),
                                      np.asarray(cd), err_msg=f"{what} overlay {k + 1}")
        np.testing.assert_array_equal(v2.alpha_data[k], np.asarray(ad, dtype=float),
                                      err_msg=f"{what} alpha {k + 1}")
    _compare_views(disp, r.row1, row=0, base=True, what=f"{what} row 1")
    if not _second_row_drawn(r):
        return False
    _compare_views(disp, r.row2, row=1, what=f"{what} row 2")
    return True


def test_g_two_volumes(ref):
    g = _section(ref, "g")
    for matlab in (True, False):
        disp = _two(g, matlab)
        assert _compare_two(disp, g.first, "first", matlab)
        disp._text_handler([float(x) for x in _vec(g.r1.coord1)[:3]])
        assert _compare_two(disp, g.r1, "R1", matlab)
        disp._text_handler(list(_vec(g.m0)))
        if matlab:                         # MATLAB's cache: R1's slices for m0
            assert _compare_two(disp, g.backToM0, "back to m0", matlab)
        disp.close(save_prefs=False)
        disp = _two(g, matlab)
        disp._text_handler(list(_vec(g.m0)))
        if matlab:                         # MATLAB's 'already updated' test: R0's slices kept
            assert _compare_two(disp, g.straightToM0, "straight to m0", matlab)
        disp.close(save_prefs=False)


def test_g_alignment_controls_and_correlation(ref):
    """The alignment Controls step by step (MATLAB's alignment works from the first step:
    adjustAlignment's alignmentSteps(end+1).name on the {} loadVolume makes takes the struct),
    each state compared -- a step whose second-row redraw MATLAB's harvest does not hold
    without its second row (_second_row_drawn: displayInterpolated on and setToIdentity in the
    2026-11-30 run)."""
    g = _section(ref, "g")
    disp = _two(g, True)
    disp._text_handler(list(_vec(g.m0)))
    disp.display_controls()
    names = [r[0] for r in disp.controls_params_info() if r[0] != "dispAllSteps"]
    assert names == _strings(g.controlNames)
    fixed = _two(g, False)
    fixed._text_handler(list(_vec(g.m0)))
    compared, without_row2 = 0, []
    for st in _cells(g.steps):
        name = str(st.name)
        what = f"{st.action} {name}"
        for d in (disp, fixed):
            values = dict(d._controls_shown)
            if st.action == "press":
                call = {"toggleOverlay": d.toggle_overlay}.get(name)
                if call is not None:
                    call()
                elif st.error and d is disp:
                    with pytest.raises(MatlabError):
                        d.adjust_alignment(name, values)
                else:
                    d.adjust_alignment(name, values)
            else:
                values[name] = float(np.ravel(st.value)[0])
                if name == "displayInterpolated":
                    d.set_display_interpolated(values)
                elif name == "overlayAlpha":
                    d.set_overlay_alpha(values)
                elif st.error and d is disp:
                    with pytest.raises(MatlabError):
                        d.adjust_alignment(name, values)
                else:
                    d.adjust_alignment(name, values)
        if not st.error:
            if _compare_two(disp, st.two, what, True):
                compared += 1
            else:
                without_row2.append(what)
            assert disp.overlay_toggle_state == int(st.toggleState), what
            assert disp.overlay_alpha == float(st.overlayAlpha), what
    # (the second row compared in most steps: the rule cannot make the comparison vacuous)
    assert compared > len(without_row2), f"second row compared in {compared} steps only; " \
        f"not in {without_row2}"
    if "correlationTitle" in g:
        # Display correlation was MATLAB's last step: the state after the steps above (a fresh
        # display moved to m0 keeps the slices of its opening coordinate -- setTetheredCoord's
        # 'already updated' test, matlab=True -- where initFromHeader's redraw made them anew)
        for d in (disp, fixed):
            spec = d.disp_correlation()
            assert spec.matlab_title == str(g.correlationTitle)
            p = spec.panels[0]
            if "correlationXLabel" in g:
                assert p.xlabel == str(g.correlationXLabel)
            if "correlationColors" in g:       # (findobj's order: the last line drawn first)
                np.testing.assert_allclose([t.color for t in p.traces][::-1],
                                           [_vec(c) for c in _cells(g.correlationColors)],
                                           atol=1e-4)
