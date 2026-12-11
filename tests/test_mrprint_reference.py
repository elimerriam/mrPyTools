"""File > Print... against MATLAB (validation/mrprint_check.m -> validation/reference_mrprint.mat):
A. the Image Processing Toolbox pieces (strel's neighbourhoods and decompositions, imdilate,
imerode, imfill, bwperim) and mrTools' upSample / upBlur / blur -- upSample against whichever
upConv MATLAB ran (its M-file, on Apple Silicon: reflected edges; the MEX: 'zero'); B.
getROIPerimeterRGB -- mrPrint's subfunction, called by the script on synthetic ROIs, line widths
0 and 1.25 among them -- against plot/mrprint.py roi_perimeter_rgb, array for array; C. mrPrint's
figures in mrLoadRet's window (the left flat map, the volume base and a non-square flat made from
the flat map, the default options and options given through a stand-in dialog; the window's ROI
display, 'all perimeter') against the FigureSpecs mr_print builds with ``matlab=True``: the
image, the ROI lines, the labels, the title, the colour bar, the figure's colour, the dialog's
rows -- where MATLAB stops with an error (whichROIisMask cases) the port's MATLAB mode raises
too -- and, where the port fixes MATLAB, that the fix is the only difference."""

import os

import numpy as np
import pytest

import _example_data
from _reference import reference
from mrpytools.core import prefs
from mrpytools.core.mlr import close_session, mlr, open_session
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.io import flat as FL
from mrpytools.io import matfile
from mrpytools.io.anat import load_anat
from mrpytools.io.matfile import MatStruct, as_list, is_empty
from mrpytools.plot import mrprint as MP
from mrpytools.render import imgproc as I

pytestmark = [pytest.mark.matlab_reference("mrprint"),
              pytest.mark.filterwarnings(r"ignore:\(mrPrint\):UserWarning")]

#: the left Rad45 flat in the example session's Anatomy (found by the part of its name that is not
#: the subject's ID: tests/_example_data.py)
FLAT = "*_left_WM_Flat_77_44_114_Rad45.hdr"
VOL = "anat01_mr_0050.nii"


@pytest.fixture(scope="module")
def ref():
    return reference("mrprint")


def _part(ref, name):
    p = ref[name]
    err = p.get("error") if isinstance(p, MatStruct) else None
    if err:
        stack = [str(s) for s in _cells(p.get("errorStack"))]
        where = f" (at {stack[0]})" if stack else ""
        pytest.skip(f"mrprint_check part '{name}' failed in MATLAB: {err}{where}")
    return p


def _arr(x):
    return np.asarray(x, dtype=float)


def _cells(x):
    return [] if x is None or is_empty(x) else as_list(x)


def _text_rows(x):
    """A MATLAB text value as a list of strings: a char matrix -- which the MAT reader gives as a
    2-D array of characters, e.g. a colour bar's TickLabels, num2str's right-justified rows
    ('   0', '1.57', ...) -- row by row, a cell array cell by cell, a char row as itself."""
    if isinstance(x, str):
        return [x]
    a = x if isinstance(x, np.ndarray) else None
    if a is not None and a.dtype.kind == "U" and a.ndim == 2 and a.dtype.itemsize <= 4:
        return ["".join(row) for row in a]
    return [str(s) for s in _cells(x)]


# ==============================================================================================
# A. strel, imdilate, imerode, imfill, bwperim; upSample, upBlur, blur
# ==============================================================================================
def test_strel_neighbourhoods_and_decompositions(ref):
    m = _part(ref, "morph")
    for r, nh, seq in zip(np.ravel(m.diskRadii), _cells(m.disks), _cells(m.diskSequences)):
        assert np.array_equal(I.strel_disk(int(r)), _arr(nh) != 0), f"strel('disk',{r})"
        ours = [sorted(map(tuple, c)) for c in I.strel_disk_lines(int(r))]
        theirs = [sorted(map(tuple, I._offsets(np.atleast_2d(_arr(c)) != 0)))
                  for c in _cells(seq)]
        assert ours == theirs, f"getsequence(strel('disk',{r}))"
    for w, nh in zip(np.ravel(m.squareWidths), _cells(m.squares)):
        assert sorted(map(tuple, I.strel_square(int(w))[0])) == \
            sorted(map(tuple, I._offsets(_arr(nh) != 0))), f"strel('square',{w})"


def test_morphology(ref):
    m = _part(ref, "morph")
    bw = _arr(m.bw) != 0
    d5, d32 = I.strel_disk_lines(5), I.strel_disk_lines(32)
    checks = {"dilateDisk5": I.imdilate(bw, d5),
              "erodeDisk5": I.imerode(I.imdilate(bw, d5), d5),
              "dilateDisk32": I.imdilate(bw, d32),
              "closeDisk32": I.imerode(I.imdilate(bw, d32), d32),
              "dilateSquare2": I.imdilate(bw, I.strel_square(2)),
              "dilateSquare3": I.imdilate(bw, I.strel_square(3)),
              "erodeSquare2": I.imerode(bw, I.strel_square(2)),
              "fill": I.imfill_holes(_arr(m.fillIn) != 0),
              "perim": I.bwperim(_arr(m.perimIn) != 0)}
    bad = [name for name, ours in checks.items() if not np.array_equal(ours, _arr(m[name]) != 0)]
    assert not bad, f"differ from MATLAB: {bad}"
    np.testing.assert_array_equal(_arr(m.perimIn) != 0, I.imdilate(bw, I.strel_disk_lines(3)))


def test_upsample_upblur_blur(ref):
    """upBlur and blur against MATLAB's always -- the compiled upConv / corrDn and their M-files
    (which MATLAB without a MEX for its platform runs: Apple Silicon) give the same numbers --,
    upSample against whichever upConv MATLAB ran: its M-file reflects the edges whatever
    upSample asks (io/flat.py's default, 'reflect1'), the MEX keeps upSample's 'zero'."""
    m = _part(ref, "morph")
    mex = int(np.ravel(ref.exist.upConv)[0]) == 3
    edges = "zero" if mex else "reflect1"
    ran = f"{'MEX' if mex else 'M-file'} upConv ({ref.which.upConv})"
    im = _arr(m.upIn)
    for name, ours in (("upSample1", FL.up_sample(im, 1, edges=edges)),
                       ("upSample2", FL.up_sample(im, 2, edges=edges)),
                       ("upBlur1", FL.up_blur(im, 1)), ("upBlur2", FL.up_blur(im, 2))):
        np.testing.assert_allclose(ours, _arr(m[name]), atol=1e-13, err_msg=f"{name}, {ran}")
    blur = MP._blur_function(_blur_toolbox(ref))
    np.testing.assert_allclose(blur(_arr(m.blurIn), 2), _arr(m.blur2), atol=1e-13,
                               err_msg=f"blur ({ref.which.blur}), {ran}")


def _blur_toolbox(ref):
    return "matlabPyrTools" if "matlabPyrTools" in str(ref.which.blur) else "mrTools"


# ==============================================================================================
# B. getROIPerimeterRGB
# ==============================================================================================
def _perimeter_cases(ref):
    p = _part(ref, "perimeter")
    rois = [MatStruct(x=_arr(x).ravel(), y=_arr(y).ravel(), s=np.zeros(0),
                      color=_arr(c).ravel())
            for x, y, c in zip(_cells(p.roiX), _cells(p.roiY), _cells(p.roiColor))]
    return p, rois


def test_roi_perimeter_is_matlabs(ref):
    """Each case: the same three ROIs, image size, factor, width, filledPerimeter, mask ROI and
    colour; roiRGB, roiMask and dataMask equal MATLAB's on MATLAB's whole canvas (the port's
    MATLAB mode; the fixed mode too where the canvas and the outlines are the same -- square
    images, a line width neither 0 nor one whose double is not whole). Where MATLAB stopped
    (strel('square', 2*1.25)) the port's MATLAB mode stops too and its fixed mode draws; a line
    width of 0 draws nothing in the fixed mode."""
    p, rois = _perimeter_cases(ref)
    tb = _blur_toolbox(ref)
    failures = []
    for k, case in enumerate(_cells(p.cases)):
        size = [int(s) for s in np.ravel(case.imageSize)]
        pa = case.params
        args = dict(up_sample_factor=int(np.ravel(pa.upSampleFactor)[0]),
                    line_width=float(np.ravel(pa.roiLineWidth)[0]),
                    filled_perimeter=float(np.ravel(pa.filledPerimeter)[0]),
                    which_roi_is_mask=int(np.ravel(pa.whichROIisMask)[0]),
                    roi_color=str(pa.roiColor), blur_toolbox=tb)
        w = args["line_width"]
        if case.get("error"):
            try:
                MP.roi_perimeter_rgb(rois, size, matlab=True, crop=False, **args)
            except ValueError:
                pass
            else:
                failures.append(f"case {k + 1} {args}: MATLAB errored ({case.error}), the "
                                "port's MATLAB mode did not")
            MP.roi_perimeter_rgb(rois, size, **args)            # (the fixed mode draws)
            continue
        fixed_differs = w == 0 or 2 * w != round(2 * w)
        if w == 0 and MP.roi_perimeter_rgb(rois, size, **args)[1].any():
            failures.append(f"case {k + 1} {args}: the fixed mode drew a line of width 0")
        modes = [True] + ([False] if size[0] == size[1] and not fixed_differs else [])
        for matlab in modes:
            rgb, mask, dmask = MP.roi_perimeter_rgb(rois, size, matlab=matlab, crop=False,
                                                    **args)
            want_rgb, want_mask = _arr(case.roiRGB), _arr(case.roiMask) != 0
            label = f"case {k + 1} {args} ({'MATLAB' if matlab else 'fixed'} mode)"
            if rgb.shape != want_rgb.shape or not np.allclose(rgb, want_rgb, atol=1e-12):
                n = int(np.sum(np.any(np.abs(rgb - want_rgb) > 1e-12, axis=2))) \
                    if rgb.shape == want_rgb.shape else -1
                failures.append(f"{label}: roiRGB differs ({n} pixels; shapes {rgb.shape} "
                                f"{want_rgb.shape})")
            if mask.shape != want_mask.shape or not np.array_equal(mask, want_mask):
                failures.append(f"{label}: roiMask differs")
            if args["which_roi_is_mask"]:
                if dmask is None or not np.array_equal(dmask, _arr(case.dataMask)):
                    failures.append(f"{label}: dataMask differs")
            # the cropped canvas (the default) holds the same where it reaches
            r2, m2, _ = MP.roi_perimeter_rgb(rois, size, matlab=matlab, **args)
            if not np.array_equal(m2, mask[:m2.shape[0], :m2.shape[1]]):
                failures.append(f"{label}: the cropped canvas differs")
    assert not failures, "\n".join(failures)


# ==============================================================================================
# C. mrPrint's figures
# ==============================================================================================
@pytest.fixture
def pview(ref, session_dir, monkeypatch):
    """The example session's view as mrprint_check sets it up: Averages scan 1, the stored
    corAnal, overlay ph, lV1 (selected) and its half 'lV1half', the ROI display of mrLoadRet's
    window (mrOpenWindow.m:74-75: showROIs 'all perimeter', labelROIs 1 -- a new view's
    showROIs is 'all', whose lines and label places differ), the volume base at the script's
    slice, the left flat base and the non-square flat the script makes from it; MATLAB's
    preferences of the run. Yields ``(v, bases, pr)``: bases maps 'vol', 'flat', 'nonSquare'
    to base numbers."""
    pr = _part(ref, "print")
    from mrpytools.io.session import load_analysis_file
    for name, value in ref.prefs.items():
        if not is_empty(value):
            prefs.set_pref(name, value)
    path = os.path.join(session_dir, "Averages", "corAnal", "corAnal.mat")
    if os.path.getsize(path) != int(np.ravel(ref.corAnalFile.bytes)[0]):
        pytest.skip("Averages/corAnal/corAnal.mat is not the file mrprint_check read")
    flat_file = _example_data.find_name(os.path.join(session_dir, "Anatomy"), FLAT)
    open_session(session_dir)
    monkeypatch.chdir(session_dir)
    monkeypatch.setattr(mlr, "warn", lambda m: None)
    v = new_view()
    # (a reference file made before the script recorded them: mrOpenWindow's values)
    show = pr.get("showROIs")
    view_set(v, "showROIs", "all perimeter" if show is None or is_empty(show) else str(show))
    label = pr.get("labelROIs")
    view_set(v, "labelROIs", 1 if label is None or is_empty(label)
             else int(np.ravel(label)[0]))
    view_set(v, "curGroup", "Averages")
    view_set(v, "curScan", 1)
    view_set(v, "newAnalysis", load_analysis_file(path))
    view_set(v, "curOverlay", 3)
    lv = matfile.loadmat(os.path.join(session_dir, "mrLastView.mat"), variable_names=["view"])
    r1 = as_list(lv["view"].ROIs)[0]
    r2 = r1.copy()
    keep = r2.coords[0] < np.median(r2.coords[0])
    r2.coords = r2.coords[:, keep]
    r2.name, r2.color = "lV1half", "cyan"
    view_set(v, "newROI", r1)
    view_set(v, "newROI", r2)
    view_set(v, "currentROI", 1)
    anat = os.path.join(session_dir, "Anatomy")
    load_anat(v, VOL, anat)
    vol = int(view_get(v, "currentBase"))
    view_set(v, "sliceOrientation", int(np.ravel(pr.vol.sliceOrientation)[0]))
    view_set(v, "curSlice", int(np.ravel(pr.vol.curSlice)[0]))
    load_anat(v, flat_file, anat)
    flat = int(view_get(v, "currentBase"))
    bases = {"vol": vol, "flat": flat}
    ns = pr.get("nonSquare")
    if isinstance(ns, MatStruct):
        bases["nonSquare"] = _non_square_base(v, flat, ns)
        view_set(v, "curBase", flat)
    assert view_get(v, "overlayName") == pr.overlayName
    np.testing.assert_array_equal(np.ravel(view_get(v, "visibleROIs")), np.ravel(pr.visibleROIs))
    yield v, bases, pr
    close_session()


def _non_square_base(v, flat, ns):
    """mrprint_check's non-square flat base: the left flat's rows and columns ns.rows / ns.cols
    (1-based, inclusive) -- its data and coordinate maps --, named ns.name, not rotated."""
    src = view_get(v, "base", flat)
    r0, r1 = [int(x) for x in np.ravel(ns.rows)]
    c0, c1 = [int(x) for x in np.ravel(ns.cols)]
    rows, cols = slice(r0 - 1, r1), slice(c0 - 1, c1)
    b = src.copy(deep=False)
    b.data = np.array(np.asarray(src.data)[rows, cols])
    cm = src.coordMap.copy(deep=False)
    for f in ("coords", "innerCoords", "outerCoords"):
        if cm.get(f) is not None and np.size(cm[f]):
            cm[f] = np.array(np.asarray(cm[f])[rows, cols])
    b.coordMap = cm
    hdr = src.hdr.copy(deep=False)
    dim = np.array(hdr.dim, dtype=float)
    d = dim.ravel().copy()
    d[1:3] = b.data.shape
    hdr.dim = d.reshape(dim.shape)
    b.hdr = hdr
    b.name = str(ns.name)
    b.rotate = 0.0
    view_set(v, "newBase", b)
    return int(view_get(v, "currentBase"))


def _options(case):
    o = case.get("options")
    if o is None or is_empty(o) or not isinstance(o, MatStruct):
        return None
    out = {}
    for k in o.keys():
        val = o[k]
        out[k] = val if isinstance(val, str) else float(np.ravel(val)[0])
    return out


def _case_base(v, case, bases):
    """The base a case printed: by the name MATLAB recorded (older files: by its type -- the
    flat map or the volume)."""
    name = case.get("baseName")
    if isinstance(name, str) and name:
        num = view_get(v, "baseNum", name)
        if num is not None and not is_empty(num):
            return int(np.ravel(num)[0])
    return bases["flat"] if int(np.ravel(case.baseType)[0]) == 1 else bases["vol"]


def _case_spec(v, case, bases, *, matlab, toolbox="matlabPyrTools", mask_nan=None):
    view_set(v, "curBase", _case_base(v, case, bases))
    opts = _options(case)
    return MP.mr_print(v, use_default=opts is None, params=opts, show=False, matlab=matlab,
                       blur_toolbox=toolbox, mask_nan=mask_nan)


def _segments(spec):
    """The ROI lines of a figure as MATLAB's line objects: 2 x n XData / YData, colours, widths
    (each NaN-separated trace of the port is one ROI's segments)."""
    xs, ys, cs, ws = [], [], [], []
    for t in spec.panels[0].traces:
        x = np.asarray(t.x, float).reshape(-1, 3)[:, :2].T
        y = np.asarray(t.y, float).reshape(-1, 3)[:, :2].T
        xs.append(x)
        ys.append(y)
        cs += [t.color] * x.shape[1]
        ws += [t.width] * x.shape[1]
    if not xs:
        return np.zeros((2, 0)), np.zeros((2, 0)), np.zeros((3, 0)), np.zeros(0)
    return np.hstack(xs), np.hstack(ys), np.asarray(cs, float).T, np.asarray(ws, float)


def _compare_figure(label, spec, fig, failures, *, image_frac=1e-3):
    p = spec.panels[0]
    np.testing.assert_allclose(spec.bgcolor, _arr(fig.figColor).ravel(), err_msg=label)
    # the image: as phase2_check's tolerance for the display (rounding ties), NaN where NaN
    m = _arr(fig.cdata)
    q = np.asarray(p.image.data, float)
    if m.shape != q.shape:
        failures.append(f"{label}: image {q.shape} vs MATLAB {m.shape}")
    else:
        nan_bad = int(np.sum(np.isnan(m) != np.isnan(q)))
        both = ~np.isnan(m) & ~np.isnan(q)
        bad = int(np.sum((np.abs(m - q) > 1e-5) & both)) + nan_bad
        if bad > image_frac * m.size:
            failures.append(f"{label}: {bad}/{m.size} image values differ (NaN mismatches "
                            f"{nan_bad})")
    # ROI lines
    lx, ly, lc, lw = _segments(spec)
    mx, my = _arr(fig.lineX).reshape(2, -1), _arr(fig.lineY).reshape(2, -1)
    if lx.shape != mx.shape or not (np.allclose(lx, mx, equal_nan=True)
                                    and np.allclose(ly, my, equal_nan=True)):
        failures.append(f"{label}: lines {lx.shape} vs MATLAB {mx.shape}")
    elif lx.size:
        if not np.allclose(lc, _arr(fig.lineColor).reshape(3, -1)):
            failures.append(f"{label}: line colours differ")
        if not np.allclose(lw, _arr(fig.lineWidth).ravel()):
            failures.append(f"{label}: line widths differ")
    # labels
    texts = _cells(fig.texts)
    if len(texts) != len(p.texts):
        failures.append(f"{label}: {len(p.texts)} labels vs MATLAB {len(texts)}")
    for t, mt in zip(p.texts, texts):
        pos = _arr(mt.position).ravel()
        if (t.text != str(mt.string) or not np.allclose([t.x, t.y], pos[:2])
                or not np.allclose(t.color, _arr(mt.color).ravel())
                or not np.allclose(t.edgecolor, _arr(mt.edgeColor).ravel())
                or not np.allclose(t.backgroundcolor, _arr(mt.backgroundColor).ravel())
                or t.fontsize != float(np.ravel(mt.fontSize)[0])
                or str(mt.horizontalAlignment) != t.halign):
            failures.append(f"{label}: label {t.text!r} at ({t.x}, {t.y}) vs MATLAB "
                            f"{mt.string!r} at {pos[:2]}")
    # title
    title = fig.title
    if (p.title != str(title.string) or not np.allclose(p.title_color, _arr(title.color).ravel())
            or spec.font_size != float(np.ravel(title.fontSize)[0])):
        failures.append(f"{label}: title {p.title!r} vs MATLAB {title.string!r}")
    # colour bar
    n_cb = int(np.ravel(fig.nColorbars)[0])
    if (p.colorbar is None) != (n_cb == 0):
        failures.append(f"{label}: colorbar {p.colorbar} vs MATLAB {n_cb} colorbars")
    elif p.colorbar is not None:
        cb, mcb = p.colorbar, fig.colorbar
        want_ticks = _arr(mcb.Ticks).ravel() if not isinstance(mcb.Ticks, str) else mcb.Ticks
        checks = [("Location", cb.location == str(mcb.Location).lower()),
                  ("Limits", np.allclose(cb.limits, _arr(mcb.Limits).ravel())),
                  ("Ticks", not isinstance(want_ticks, str)
                   and np.allclose(cb.ticks, want_ticks)),
                  ("TickLabels", [s.strip() for s in cb.ticklabels]
                   == [s.strip() for s in _text_rows(mcb.TickLabels)]),
                  ("Color", np.allclose(cb.color, _arr(mcb.Color).ravel())),
                  ("Title", cb.title == str(mcb.titleString)),
                  ("colormap", np.allclose(np.asarray(cb.cmap, float), _arr(fig.colormap)))]
        for name, ok in checks:
            if not ok:
                failures.append(f"{label}: colorbar {name} differs: ours "
                                f"{getattr(cb, name.lower(), None)!r} vs MATLAB "
                                f"{mcb.get(name) if name in mcb else mcb.get('titleString')!r}")


def _case_label(k, case):
    name = case.get("baseName")
    kind = name if isinstance(name, str) and name else (
        "flat" if int(np.ravel(case.baseType)[0]) == 1 else "volume")
    return f"case {k + 1} ({kind}, {_options(case) or 'defaults'})"


def test_print_figures_are_matlabs(ref, pview):
    """Each case of section C: the port's figure with ``matlab=True`` against MATLAB's. Where
    MATLAB stopped with an error (whichROIisMask without roiSmooth, upsampled, past the last
    ROI, on a non-square image) the port's MATLAB mode raises too and its fixed mode makes the
    figure."""
    v, bases, pr = pview
    failures = []
    for k, case in enumerate(_cells(pr.cases)):
        label = _case_label(k, case)
        if case.get("error"):
            try:
                _case_spec(v, case, bases, matlab=True, toolbox=_blur_toolbox(ref))
            except (ValueError, NameError, TypeError):
                pass
            else:
                failures.append(f"{label}: MATLAB errored ({case.error}), the port's MATLAB "
                                "mode did not")
            _case_spec(v, case, bases, matlab=False, toolbox=_blur_toolbox(ref))
            continue
        spec = _case_spec(v, case, bases, matlab=True, toolbox=_blur_toolbox(ref))
        _compare_figure(label, spec, case.figure, failures)
    assert not failures, "\n".join(failures)


def test_dialog_rows_are_matlabs(ref, pview):
    v, bases, pr = pview
    for case in _cells(pr.cases):
        if case.get("dialogRows") is None or case.get("error"):
            continue
        view_set(v, "curBase", _case_base(v, case, bases))
        rows = MP.print_params_info(v, MP._display(v, None))
        assert [r[0] for r in rows] == [str(x) for x in _cells(case.dialogRows)]
        for r, want in zip(rows, _cells(case.dialogValues)):
            if isinstance(r[1], list):
                assert r[1] == [str(x) for x in _cells(want)], r[0]
            elif isinstance(r[1], str):
                assert r[1] == ("" if is_empty(want) else str(want)), r[0]
            else:
                assert float(r[1]) == pytest.approx(float(np.ravel(want)[0])), r[0]


def test_the_fixes_are_the_only_differences(ref, pview):
    """Where the port fixes MATLAB (docs/differences.md), its default figure differs from its
    MATLAB-mode one only there: the labels name their own ROIs, the colour bar's labels sit at
    the bar's ends and quarters, the upsampled image does not turn NaN, the smoothed outlines
    of a non-square flat map reach every row (MATLAB's transposed canvas drops the ROI pixels
    in the image rows past the number of columns, and outlines the ROI along that cut: the two
    differ only there and within the outlines' reach of it -- strel('disk',32)'s closing, the
    blur, the line). The masks' NaN (a flat's outside taken for black, the default since
    2026-11-30) is left out here (``mask_nan=False``); tests/test_mrprint.py checks it."""
    v, bases, pr = pview
    for k, case in enumerate(_cells(pr.cases)):
        if case.get("error"):
            continue
        fixed = _case_spec(v, case, bases, matlab=False, mask_nan=False,
                           toolbox=_blur_toolbox(ref)).panels[0]
        matlab = _case_spec(v, case, bases, matlab=True,
                            toolbox=_blur_toolbox(ref)).panels[0]
        a, b = np.asarray(fixed.image.data), np.asarray(matlab.image.data)
        smoothed = (int(np.ravel(case.baseType)[0]) == 1
                    and (_options(case) or {}).get("roiSmooth", 1) != 0)
        if a.shape[0] != a.shape[1] and smoothed:
            rows, cols = np.nonzero(np.any(a != b, axis=2))
            assert rows.size, _case_label(k, case)
            reach = MP.DISK_RADIUS + 8
            if a.shape[0] > a.shape[1]:
                assert rows.min() >= a.shape[1] - reach, _case_label(k, case)
            else:
                assert cols.min() >= a.shape[0] - reach, _case_label(k, case)
        elif not np.isnan(b).any():
            np.testing.assert_array_equal(a, b)
        else:
            assert not np.isnan(a).any()
        assert sorted(t.text for t in fixed.texts) == sorted(t.text for t in matlab.texts)
        assert [(t.x, t.y) for t in fixed.texts] == [(t.x, t.y) for t in matlab.texts]
        if fixed.colorbar is not None:
            assert fixed.colorbar.ticks == [0.0, 0.25, 0.5, 0.75, 1.0]
            assert fixed.colorbar.ticklabels == matlab.colorbar.ticklabels
