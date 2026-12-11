"""analysis/prf/stimulus.py: pRFGetStimImageFromStimfile (the saved pRFStimImage, the stimulus
drawn again from mglRetinotopy's masks, the flips, saveStimImage) and pRFFit's getStim /
checkStimForAverages -- on the 7T retinotopy session (read only: saveStimImage only on copies
in tmp_path) and on synthetic stimfiles."""

import functools
import os
import shutil
import types

import numpy as np
import pytest

from _example_data import linked_stimfile
from mrpytools.analysis.prf import stimulus as S
from mrpytools.io.matfile import MatStruct, loadmat

# Raw scans 1-8's stimfiles, by the part of their names after the date (<date>_stim04.mat: stim04)
RAW_STIMFILES = ["stim04", "stim05", "stim06", "stim07",
                 "stim09", "stim10", "stim11", "stim12"]


def _quiet(_msg):
    pass


@pytest.fixture(autouse=True)
def _fresh_cache():
    S.clear_stim_cache()
    yield
    S.clear_stim_cache()


# ----------------------------------------------------------------------------------------------
# the mgl screen
# ----------------------------------------------------------------------------------------------
def test_visual_angle_coordinates_mgl_defaults():
    """mglVisualAngleCoordinates with mgl's defaults (calibration proportion 0.5, square pixels)
    on the 7T display (66.5 cm, 33.6 x 18.9 cm) at 192 x 108 pixels: the mean of the two
    degrees per pixel."""
    w, h = S.visual_angle_coordinates(66.5, [33.6, 18.9], 192, 108)
    dw = 2 * np.degrees(np.arctan(0.5 * 33.6 / 66.5))
    dh = 2 * np.degrees(np.arctan(0.5 * 18.9 / 66.5))
    pix = (dw / 192 + dh / 108) / 2
    assert w == pytest.approx(pix * 192, rel=1e-15) and h == pytest.approx(pix * 108, rel=1e-15)
    # the display's own settings (stimfile myscreen.calibProportion 0.36, squarePixels 0) give
    # the stimfile's imageWidth / imageHeight
    w2, h2 = S.visual_angle_coordinates(66.5, [33.6, 18.9], 1920, 1080, calib_proportion=0.36,
                                        square_pixels=False)
    assert w2 == pytest.approx(28.63636758435977, abs=1e-12)
    assert h2 == pytest.approx(16.22759456479251, abs=1e-12)


def test_screen_fills_pixel_centres():
    """A square of 2 x 2 degrees on a screen of 0.5 degrees per pixel covers 4 x 4 pixels; a
    convex polygon draws the same as a fan (OpenGL) and as mgl 3's strip (Metal)."""
    for renderer in ("opengl", "metal"):
        scr = S.MglScreen(20, 20, renderer)
        scr.device_width = scr.device_height = 10.0
        scr.clear(0.5)
        scr.polygon([-1, 1, 1, -1], [-1, -1, 1, 1], 1.0)
        img = scr.frame_grab()
        assert img.dtype == np.float32
        assert (img == 1).sum() == 16, renderer
        rows, cols = np.nonzero(img == 1)
        assert rows.min() == 8 and rows.max() == 11 and cols.min() == 8 and cols.max() == 11


def test_wedge_mask_fan_and_strip():
    """The 270-degree pie of an old mglRetinotopy wedge mask (centre, arc, centre): as GL_POLYGON
    (a fan from the centre) it covers everything but the 90-degree gap; mgl 3's mglPolygon zips
    the vertices into a strip, which covers the arc's convex hull -- the gap's triangle too."""
    a = np.radians(np.arange(135, 406))
    x = np.r_[0, 9 * np.cos(a), 0]
    y = np.r_[0, 9 * np.sin(a), 0]
    counts = {}
    for renderer in ("opengl", "metal"):
        scr = S.MglScreen(100, 100, renderer)
        scr.device_width = scr.device_height = 20.0
        scr.clear(1.0)
        scr.polygon(x, y, 0.5)
        counts[renderer] = int((scr.frame_grab() == 1.0).sum())
    sector = np.pi * (9 / 0.2) ** 2 / 4                  # the gap within radius 9, in pixels
    outside = 100 * 100 - np.pi * (9 / 0.2) ** 2
    assert counts["opengl"] == pytest.approx(outside + sector, rel=0.02)
    assert counts["metal"] < counts["opengl"] - 0.5 * sector


def test_fill_oval_is_glu_disk():
    """mgl 2's mglFillOval is gluDisk's 60-sided polygon (vertices on the circle); mgl 3's an
    exact ellipse."""
    a = S.MglScreen(200, 200, "opengl")
    a.device_width = a.device_height = 20.0
    a.clear(0.5)
    a.fill_oval(0, 0, [16, 16], 1)
    b = S.MglScreen(200, 200, "metal")
    b.device_width = b.device_height = 20.0
    b.clear(0.5)
    b.fill_oval(0, 0, [16, 16], 1)
    na, nb = (a.frame_grab() == 1).sum(), (b.frame_grab() == 1).sum()
    poly = 0.5 * 60 * (80 ** 2) * np.sin(2 * np.pi / 60)
    assert na == pytest.approx(poly, rel=0.01)
    assert nb == pytest.approx(np.pi * 80 ** 2, rel=0.01)
    assert na < nb


# ----------------------------------------------------------------------------------------------
# the 7T session's stimfiles (read only)
# ----------------------------------------------------------------------------------------------
def _date_free(path):
    """The part of a stimfile's name after its date: ``<date>_stim04.mat`` -> ``'stim04'``."""
    return os.path.splitext(os.path.basename(path))[0].rsplit("_", 1)[-1]


@functools.lru_cache(maxsize=None)
def _linked_stimfiles(prf_session_dir):
    """{'stim04': path, ...}: the stimfiles Raw's scans are linked to in the session's
    mrSession.mat, under :func:`_date_free` of their names (the session's Etc also holds another
    date's stimfiles with the same numbers: a glob of ``*_stim04.mat`` would not say which)."""
    from mrpytools.io import matfile
    from mrpytools.io.matfile import as_list
    groups = as_list(matfile.loadmat(os.path.join(prf_session_dir, "mrSession.mat"))["groups"])
    raw = next(g for g in groups if str(g.name) == "Raw")
    out = {}
    for scan in range(1, len(as_list(raw.scanParams)) + 1):
        try:
            path = linked_stimfile(prf_session_dir, scan, "Raw")
        except pytest.skip.Exception:              # (a scan without a stimfile)
            continue
        assert _date_free(path) not in out, (path, out)
        out[_date_free(path)] = path
    return out


def _stimfile(prf_session_dir, name):
    """The stimfile a Raw scan is linked to whose name ends with ``_<name>.mat`` (``'stim04'``)."""
    files = _linked_stimfiles(prf_session_dir)
    if name not in files:
        pytest.skip(f"no Raw scan of the 7T retinotopy session is linked to a *_{name}.mat")
    return files[name]


@pytest.mark.parametrize("name", RAW_STIMFILES)
def test_drawn_images_match_saved(prf_session_dir, name):
    """The stimulus drawn again (recomputeStimImage, no flips: yFlip=1) against the
    pRFStimImage MATLAB saved in the stimfile: the times and degrees bit for bit (MATLAB's grid,
    pixel_centres=False; by default both at the pixels' centres, the same values), the images
    equal but for single lines of pixels whose centres lie within a few hundredths of a pixel
    of an edge -- at most SAVED_IMAGE_AGREEMENT[name] pixels (0.007-0.04 % of the run). The
    class as today's createMaskImage gives it: stim.im takes its first image's class -- single
    (mglFrameGrab's) for the wedges and rings, double for the bar runs, whose first trial is a
    blank (barAngle -1: zeros(size(maskImage)), a double image). (The saved bar images are single
    all the same: an earlier version of the code made them.)"""
    path = _stimfile(prf_session_dir, name)
    drawn = S.pRFGetStimImageFromStimfile(path, recomputeStimImage=1, yFlip=1, verbose=0,
                                          disp=_quiet, pixel_centres=False)
    saved = loadmat(path, variable_names=["pRFStimImage"])["pRFStimImage"]
    bars = name in RAW_STIMFILES[4:]
    assert drawn.im.dtype == (np.float64 if bars else np.float32)
    assert saved.im.dtype == np.float32 and drawn.im.shape == saved.im.shape
    assert np.array_equal(drawn.t, saved.t)
    assert np.array_equal(drawn.x, saved.x) and np.array_equal(drawn.y, saved.y)
    assert S.stim_coordinates(drawn) == S.MATLAB_GRID
    # (by default the drawn pixels' centres across the drawing screen's degrees -- mgl's
    # defaults: 0.148732 deg a pixel in x and y, where the display's own settings made the grid
    # MATLAB labels them with span imageWidth x imageHeight, 28.636 x 16.228 --, for the loaded
    # image as for a drawn one)
    myscreen = loadmat(path, variable_names=["myscreen"])["myscreen"]
    device = S.device_size(myscreen, *saved.im.shape[:2])
    loaded = S.pRFGetStimImageFromStimfile(path, yFlip=1, verbose=0, disp=_quiet)
    centres = S.to_pixel_centres(saved, device)
    assert S.stim_coordinates(loaded) == S.PIXEL_CENTRES
    assert np.array_equal(loaded.x, centres.x) and np.array_equal(loaded.y, centres.y)
    screen = S.MglScreen(*saved.im.shape[:2])
    screen.visual_angle_coordinates(float(myscreen.displayDistance), np.ravel(myscreen.displaySize))
    assert (screen.device_width, screen.device_height) == device
    assert np.allclose(np.diff(loaded.x[:, 0]), screen.xpix2deg, rtol=1e-12)
    diff = int((drawn.im != saved.im).sum())
    assert diff <= S.SAVED_IMAGE_AGREEMENT[name], diff
    assert diff / drawn.im.size < 4.1e-4
    assert set(np.unique(drawn.im)) <= {0.0, 1.0}


def test_saved_image_path_and_default_flip(prf_session_dir, headless_ui):
    """Without recomputeStimImage the stimfile's pRFStimImage is used ('Loaded stim image from
    stimfile.'), flipped in y by default (fliplr: MATLAB's default flip), in x with xFlip, and
    shifted in time with timeShift -- on copies: the saved arrays are not changed."""
    path = _stimfile(prf_session_dir, "stim09")
    saved = loadmat(path, variable_names=["pRFStimImage"])["pRFStimImage"]
    stim = S.pRFGetStimImageFromStimfile(path)
    assert "(pRFGetStimImageFromStimfile) Loaded stim image from stimfile." in headless_ui.messages
    assert np.array_equal(stim.im, saved.im[:, ::-1, :])
    stim = S.pRFGetStimImageFromStimfile(path, yFlip=1)
    assert np.array_equal(stim.im, saved.im)
    stim = S.pRFGetStimImageFromStimfile(path, xFlip=1, yFlip=1, timeShift=2)
    assert np.array_equal(stim.im, np.roll(saved.im[::-1, :, :], 2, axis=2))
    assert "(pRFGetStimImageFromStimfile) Time shifting stimulus image by 2" in \
        headless_ui.messages


def test_bar_stimfile_redraw_matlab_errors(prf_session_dir):
    """The 7T bar stimfiles come from an older mglRetinotopy without stimulus.backgroundType and
    myscreen.backgroundColor: MATLAB's redraw stops there (matlab=True); the port draws."""
    path = _stimfile(prf_session_dir, "stim10")
    with pytest.raises(S.StimError, match="backgroundType"):
        S.pRFGetStimImageFromStimfile(path, recomputeStimImage=1, verbose=0, matlab=True,
                                      disp=_quiet)


def test_metal_renderer_breaks_old_wedges(prf_session_dir):
    """mgl 3's mglPolygon (a triangle strip) fills the old 270-degree wedge mask's convex hull:
    the wedges drawn so show only a cap of the disk -- what MATLAB's redraw gives with today's
    mgl (validation/prf_check.m records it); the saved images show the whole wedge."""
    path = _stimfile(prf_session_dir, "stim04")
    gl = S.pRFGetStimImageFromStimfile(path, recomputeStimImage=1, yFlip=1, verbose=0,
                                       disp=_quiet, timePoints=[10.0])
    mt = S.pRFGetStimImageFromStimfile(path, recomputeStimImage=1, yFlip=1, verbose=0,
                                       disp=_quiet, timePoints=[10.0], renderer="metal")
    assert gl.im.sum() > 2000 and mt.im.sum() < 0.4 * gl.im.sum()


def test_missing_volumes_ask_then_blank(prf_session_dir, monkeypatch):
    """Times past the stimfile's end: MATLAB asks (more than 5 % from the end) whether to go
    on, then draws them blank; No gives None."""
    path = _stimfile(prf_session_dir, "stim06")
    msgs, asked = [], []
    t = [10.0, 5000.0, 5001.0]
    stim = S.pRFGetStimImageFromStimfile(path, timePoints=t, recomputeStimImage=1, yFlip=1,
                                         verbose=0, disp=msgs.append,
                                         ask=lambda q: asked.append(q) or True)
    assert len(asked) == 1 and "missing information for volume 2 of 3" in asked[0]
    assert stim.im.shape == (192, 108, 3) and stim.im[:, :, 1:].sum() == 0
    assert stim.im[:, :, 0].sum() > 0
    assert any("Missing stimulus info for volume 2 of 3" in m for m in msgs)
    assert S.pRFGetStimImageFromStimfile(path, timePoints=t, recomputeStimImage=1, verbose=0,
                                         disp=_quiet, ask=lambda q: False) is None


def test_check_stimfile_messages(prf_session_dir):
    """checkStimfile: an MT localizer run (not mglRetinotopy) and a stimfile without the
    maskPhase trace are refused with MATLAB's messages."""
    msgs = []
    s = S.getStimfile(_stimfile(prf_session_dir, "stim13"), disp=msgs.append)
    tf, _, task = S.checkStimfile(s, disp=msgs.append)
    assert not tf and task is None
    assert any("does not appear to have been created by mglRetinotopy" in m for m in msgs)
    s = S.getStimfile(_stimfile(prf_session_dir, "stim04"), disp=_quiet)
    s.rmfield("pRFStimImage")
    ms = s.myscreen.copy(deep=False)
    names = np.array(ms.traceNames, dtype=object, copy=True)
    names[names == "maskPhase"] = "other"
    ms.traceNames = names
    s.myscreen = ms
    msgs.clear()
    tf, _, task = S.checkStimfile(s, disp=msgs.append)
    assert not tf and any("field maskPhase" in m for m in msgs)
    assert S.getStimfile(os.path.join(prf_session_dir, "nosuch"), disp=msgs.append) is None
    assert msgs[-1].startswith("(pRFGetStimImageFromStimfile) Could not open stimfile:")


def test_save_stim_image_on_a_copy(prf_session_dir, tmp_path):
    """saveStimImage writes the drawn image into the stimfile as pRFStimImage -- here only on a
    copy -- keeping every other variable; refused read-only; a stimfile given by name (no
    'filename' field) is not saved, as MATLAB."""
    src = _stimfile(prf_session_dir, "stim13")             # (no pRFStimImage)
    copy = str(tmp_path / os.path.basename(src))
    shutil.copyfile(src, copy)
    before = loadmat(copy)
    stim = MatStruct(t=np.arange(3.0).reshape(1, -1), x=np.zeros((2, 2)), y=np.ones((2, 2)),
                     im=np.zeros((2, 2, 3), dtype=np.float32))
    msgs = []
    assert S.saveStimImageToStimfile(stim, copy, disp=msgs.append) == []
    assert "Missing filename" in msgs[-1]
    sf = MatStruct(filename=copy)
    assert S.saveStimImageToStimfile(stim, sf, disp=msgs.append, read_only=True) == []
    assert "Unable to save stim image" in msgs[-1] and "read-only" in msgs[-1]
    assert S.saveStimImageToStimfile(stim, sf, disp=msgs.append, read_only=False) == [copy]
    after = loadmat(copy)
    assert list(after) == list(before) + ["pRFStimImage"]
    from mrpytools.io.matfile import mat_diff
    for k in before:
        assert mat_diff(before[k], after[k], k) == []
    assert np.array_equal(after["pRFStimImage"].im, stim.im)
    assert after["pRFStimImage"].im.dtype == np.float32
    # saved again: replaced, not added twice
    stim2 = stim.copy(deep=False)
    stim2.im = np.ones((2, 2, 3), dtype=np.float32)
    S.write_stim_image(copy, stim2)
    again = loadmat(copy)
    assert list(again) == list(before) + ["pRFStimImage"]
    assert np.array_equal(again["pRFStimImage"].im, stim2.im)


def _tiny_stim(value=0.0):
    return MatStruct(t=np.arange(3.0).reshape(1, -1), x=np.zeros((2, 2)), y=np.ones((2, 2)),
                     im=np.full((2, 2, 3), value, dtype=np.float32))


def test_save_stim_image_through_a_symlink(prf_session_dir, tmp_path):
    """A stimfile reached through a symbolic link: the file it points to gets pRFStimImage and
    the link stays a link (MATLAB's save writes through the link; an os.replace onto the link
    would have replaced it with a copy)."""
    os.makedirs(tmp_path / "real")
    src = _stimfile(prf_session_dir, "stim13")
    real = str(tmp_path / "real" / os.path.basename(src))
    shutil.copyfile(src, real)
    link = str(tmp_path / "linked.mat")
    os.symlink(real, link)
    msgs = []
    assert S.saveStimImageToStimfile(_tiny_stim(1.0), MatStruct(filename=link), disp=msgs.append,
                                     read_only=False) == [link]
    assert os.path.islink(link) and os.path.realpath(link) == os.path.realpath(real)
    assert "pRFStimImage" in loadmat(real)
    assert np.array_equal(loadmat(link)["pRFStimImage"].im, _tiny_stim(1.0).im)
    assert sorted(os.listdir(tmp_path / "real")) == [os.path.basename(src)]   # (no temp file)


def test_save_stim_image_refuses_files_it_cannot_rewrite(tmp_path):
    """A v7.3 (HDF5) stimfile cannot be rewritten here (MATLAB would save it again as v7): MATLAB's
    'Unable to save' message with the reason, nothing written, no error -- the analysis goes on."""
    path = str(tmp_path / "v73.mat")
    header = b"MATLAB 7.3 MAT-file, Platform: MACA64, Created on: Mon Dec  1 12:00:00 2026 HDF5"
    data = header.ljust(116, b" ") + b"\x00" * 8 + b"\x00\x02IM" + b"\x89HDF\r\n\x1a\n" * 8
    with open(path, "wb") as f:
        f.write(data)
    msgs = []
    assert S.saveStimImageToStimfile(_tiny_stim(), MatStruct(filename=path), disp=msgs.append,
                                     read_only=False) == []
    assert "Unable to save stim image back to stimfile" in msgs[-1] and "7.3" in msgs[-1]
    with open(path, "rb") as f:
        assert f.read() == data
    assert os.listdir(tmp_path) == ["v73.mat"]


def test_read_only_refuses_the_save_before_drawing(prf_session_dir, tmp_path, headless_ui):
    """saveStimImage in a read-only session: refused -- said before anything is drawn --, the
    drawing goes on (it is only looked at) and the stimfile is not touched; by default the
    asking window says whether the session is read-only."""
    src = _stimfile(prf_session_dir, "stim04")
    copy = str(tmp_path / os.path.basename(src))
    shutil.copyfile(src, copy)
    with open(copy, "rb") as f:
        before = f.read()
    said = []
    stim = S.pRFGetStimImageFromStimfile(
        MatStruct(filename=copy, **_loaded_stimfile(copy)), timePoints=[10.0],
        recomputeStimImage=1, saveStimImage=1, yFlip=1, verbose=1,
        disp=lambda m: said.append(("disp", m)), warn=lambda m: said.append(("warn", m)),
        read_only=True)
    assert stim is not None and stim.im.shape == (192, 108, 1) and stim.im.sum() > 0
    assert said[0] == ("warn", S.READ_ONLY_SAVE_MESSAGE)
    assert ("disp", "(pRFGetStimImageFromStimfile) Computing stimulus images") in said[1:]
    assert not any("Saved stimImage" in m for _, m in said)
    with open(copy, "rb") as f:
        assert f.read() == before
    # read_only not given: the asking window's --read-only decides
    headless_ui.window = types.SimpleNamespace(read_only=True)
    assert S.window_read_only() and S.window_read_only(object())
    S.pRFGetStimImageFromStimfile(MatStruct(filename=copy, **_loaded_stimfile(copy)),
                                  timePoints=[10.0], recomputeStimImage=1, saveStimImage=1,
                                  verbose=0, disp=_quiet)
    assert headless_ui.warnings[-1] == S.READ_ONLY_SAVE_MESSAGE
    with open(copy, "rb") as f:
        assert f.read() == before
    headless_ui.window = types.SimpleNamespace(read_only=False)
    assert not S.window_read_only()


def _loaded_stimfile(path):
    """A stimfile as viewGet 'stimfile' gives it: its variables (and, by the caller, filename)."""
    d = loadmat(path)
    return {k: d[k] for k in ("myscreen", "task", "stimulus") if k in d}


def test_first_image_sets_the_class(prf_session_dir):
    """stim.im takes its first image's class (MATLAB's stim.im(:,:,1) = im' creates it): a first
    volume missing from the stimfile is zeros(screenWidth,screenHeight) -- double --, and the
    drawn images after it are double too; a drawn first image (mglFrameGrab's) makes it single."""
    path = _stimfile(prf_session_dir, "stim06")
    stim = S.pRFGetStimImageFromStimfile(path, timePoints=[5000.0, 10.0], recomputeStimImage=1,
                                         yFlip=1, verbose=0, disp=_quiet, ask=lambda q: True)
    assert stim.im.dtype == np.float64
    assert stim.im[:, :, 0].sum() == 0 and stim.im[:, :, 1].sum() > 0
    single = S.pRFGetStimImageFromStimfile(path, timePoints=[10.0, 5000.0], recomputeStimImage=1,
                                           yFlip=1, verbose=0, disp=_quiet, ask=lambda q: True)
    assert single.im.dtype == np.float32
    assert np.array_equal(single.im[:, :, 0], stim.im[:, :, 1])


def test_vol_trig_ratio_of_several_stimfiles(prf_session_dir):
    """A concatenation's stimfiles take volTrigRatio as a cell, one value per stimfile (MATLAB's
    volTrigRatio{i}): a number, or a cell with fewer values, stops MATLAB -- an error that says
    so here; a cell of empties draws as without one."""
    paths = [_stimfile(prf_session_dir, n) for n in ("stim04", "stim05")]
    with pytest.raises(S.StimError, match="must be a cell array"):
        S.pRFGetStimImageFromStimfile(paths, volTrigRatio=2.0, disp=_quiet)
    with pytest.raises(S.StimError, match="1 values for 2 stimfiles"):
        S.pRFGetStimImageFromStimfile(paths, volTrigRatio=[2.0], disp=_quiet)
    stims = S.pRFGetStimImageFromStimfile(paths, volTrigRatio=[None, None], disp=_quiet)
    assert len(stims) == 2 and stims[0].im.shape == (192, 108, 168)


def test_stim_cache_is_a_registered_memo_cache(prf_session_dir, headless_ui):
    """getStim's cache (MATLAB's global gpRFFitStimImage) is a registered memo cache -- closing
    the session empties it (tests/test_memo.py) -- holding one stim cell under a key with the
    session's folder and (since 2026-12-08) the linked stimfiles, each with its size and
    modification time."""
    from mrpytools.core import memo
    from mrpytools.core.mlr import close_session
    from mrpytools.analysis.prf.driver import first_fit_concat_info
    assert memo.registered()["analysis.prf.stimulus.stim_cache"] is S.stim_cache
    assert S.stim_cache.limit == 1
    try:
        v = _view(prf_session_dir, "Raw")
        fp = MatStruct(verbose=0, stimImageDiffTolerance=5)
        fp.concatInfo = first_fit_concat_info(v, 2, 1)
        stim = S.get_stim(v, 2, fp)
        (key, cached), = S.stim_cache.items()
        assert cached is stim and key[:2] == (2, 1)
        assert key[-2] == os.path.realpath(prf_session_dir)
        (path, size, mtime), = key[-1]
        assert os.path.basename(path) == os.path.basename(_stimfile(prf_session_dir, "stim05"))
        assert (size, mtime) == (os.stat(path).st_size, os.stat(path).st_mtime_ns)
    finally:
        close_session()
    assert not S.stim_cache


# ----------------------------------------------------------------------------------------------
# getStim and checkStimForAverages
# ----------------------------------------------------------------------------------------------
def _view(prf_session_dir, group):
    from mrpytools.core.mlr import open_session
    from mrpytools.core.view import new_view, view_set
    open_session(prf_session_dir)
    v = new_view()
    view_set(v, "curGroup", group)
    return v


def test_get_stim_raw_and_concatenation(prf_session_dir, headless_ui):
    """getStim: Raw scan 1 -> one stim (its stimfile's saved image, flipped in y), the
    Concatenation's scan 1 -> one stim per run (Raw 1-8), kept for the next call ('Using
    precomputed stim image') unless the flips change or recomputeStimImage."""
    from mrpytools.analysis.prf.driver import first_fit_concat_info
    from mrpytools.core.mlr import close_session
    try:
        v = _view(prf_session_dir, "Raw")
        fp = MatStruct(xFlipStimulus=0, yFlipStimulus=0, timeShiftStimulus=0, verbose=0,
                       saveStimImage=0, recomputeStimImage=0, stimImageDiffTolerance=5)
        fp.concatInfo = first_fit_concat_info(v, 1, 1)
        stim = S.get_stim(v, 1, fp)
        saved = loadmat(_stimfile(prf_session_dir, "stim04"),
                        variable_names=["pRFStimImage"])["pRFStimImage"]
        assert len(stim) == 1 and np.array_equal(stim[0].im, saved.im[:, ::-1, :])
        assert S.get_stim(v, 1, fp) is stim
        assert "(pRFFit) Using precomputed stim image" in headless_ui.messages
        fp.yFlipStimulus = 1
        assert np.array_equal(S.get_stim(v, 1, fp)[0].im, saved.im)
        from mrpytools.core.view import view_set
        view_set(v, "curGroup", "Concatenation")
        fp.concatInfo = first_fit_concat_info(v, 1, 2)
        assert fp.concatInfo.isConcat is True
        stims = S.get_stim(v, 1, fp)
        assert [s.im.shape[2] for s in stims] == [168] * 4 + [143] * 4
        assert np.array_equal(stims[4].im, loadmat(_stimfile(prf_session_dir, "stim09"),
                                                   variable_names=["pRFStimImage"])
                              ["pRFStimImage"].im)
        assert S.stim_image_bytes(stims) == 192 * 108 * 1244 * 4
    finally:
        close_session()


def test_check_stim_for_averages(monkeypatch):
    """checkStimForAverages on an average of two scans: equal images -> the first stim; images
    that differ in fewer than stimImageDiffTolerance percent of the volumes -> the first stim
    with MATLAB's message; more -> MATLAB's question (No: None); a shiftList stops."""
    import mrpytools.core.view as V
    answers = {"params": MatStruct(params=MatStruct(shiftList=np.zeros((1, 2)),
                                                    reverseList=np.zeros((1, 2)))),
               "originalScanNum": (np.array([[1.0, 2.0]]), np.array([[1.0, 1.0]])),
               "concatInfo": None, "groupName": "Raw"}

    def fake_view_get(v, name, *args):
        if name == "originalScanNum" and args[0] in (1, 2) and args[1] == 1:
            return (np.zeros((1, 0)), np.zeros((1, 0)))    # the averaged scans: originals
        return answers[name]

    monkeypatch.setattr(V, "view_get", fake_view_get)
    a = MatStruct(im=np.zeros((2, 2, 10), dtype=np.float32))
    b = MatStruct(im=np.zeros((2, 2, 10), dtype=np.float32))
    msgs = []
    out, _ = S.check_stim_for_averages(None, 3, 2, [a, b], None, 5, disp=msgs.append)
    assert out is a and not msgs
    b2 = MatStruct(im=a.im.copy())
    b2.im[0, 0, 4] = 1
    out, _ = S.check_stim_for_averages(None, 3, 2, [a, b2], None, 15, disp=msgs.append)
    assert out is a
    assert any("different at 1 of 10 vols (10.0%): 5" in m for m in msgs)
    assert any("minor timing inconsistencies" in m for m in msgs)
    out, ignore = S.check_stim_for_averages(None, 3, 2, [a, b2], None, 5, disp=_quiet,
                                            ask=lambda q: 0)
    assert out is None and ignore == 0
    answers["params"] = MatStruct(params=MatStruct(shiftList=np.array([[0.0, 2.0]])))
    with pytest.raises(S.StimError, match="shiftList that is non-zero"):
        S.check_stim_for_averages(None, 3, 2, [a, b], None, 5, disp=_quiet)
    # a single stim struct is returned as it is
    assert S.check_stim_for_averages(None, 3, 2, a, None, 5)[0] is a
