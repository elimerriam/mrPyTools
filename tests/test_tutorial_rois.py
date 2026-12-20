"""Tutorial 8 (docs/tutorials/08_rois.md: drawing ROIs, and where their coordinates live) against
the code it describes.

* Its script runs unchanged on a stand-in session -- tutorials 1-3's synthetic head
  (tests/_tutorial_data.py) with the sforms tutorial 3 leaves: the canonical volume (2 mm), the
  session anatomy (2.5 mm) and one scan (3 mm), each taken to the volume's frame -- and prints
  what the tutorial shows; the counts it prints are the ones that keep the ROI's volume, the
  transform it prints is the one the session was made with, the scan's voxels are distinct and
  inside the scan, and nothing in the session folder was written.
* The distances and sizes the text states are the code's, and so are the arrow keys' step, the
  brush's keys, the closed outline's words in the status bar, and what the Convert dialogs
  propose (the boxes that are not ticked).
* The numbers it quotes from the film are the film's (docs/tutorials/08_rois_video), and the
  film's scenes are the ones its composition mounts.

(The menu items the tutorial names, its shell commands and the index are checked with every
tutorial's: tests/test_tutorials.py.)
"""

import os
import re

import numpy as np
import pytest

import _tutorial_data as TD
import test_tutorials as T
from mrpytools.core.mlr import mlr
from mrpytools.core.mrinit import mr_init
from mrpytools.io import nifti
from mrpytools.io.matfile import MatStruct
from mrpytools.roi import tools as RT

ROIS = os.path.join(T.TUTORIALS, "08_rois.md")
VIDEO = os.path.join(T.TUTORIALS, "08_rois_video")
HOME = "~/data/s012320261204"
VOLUME = "~/data/freesurfer/s0123/surfRelax/s0123_mprage_pp.img"

#: (the fixture of tests/test_tutorials.py: a scratch HOME, '~' in the tutorial)
scratch_home = T.scratch_home


@pytest.fixture(autouse=True)
def _mlr_reset_afterwards():
    """The session and views a test left open -- also when it failed half-way -- go with it."""
    yield
    mlr.reset()


def _write(path, data, qform, sform, tr=None):
    """A NIfTI file whose qform is the scanner's and whose sform is the alignment's (code 1)."""
    pd = np.ones((8, 1))
    pd[1:4, 0] = np.sqrt((np.asarray(qform)[:3, :3] ** 2).sum(axis=0))
    if tr:
        pd[4, 0] = tr
    h = MatStruct(pixdim=pd, xyzt_units=10.0, qform44=np.asarray(qform, float), qform_code=1.0,
                  sform44=np.asarray(sform, float), sform_code=1.0)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    nifti.write_nifti(path, np.asarray(data, dtype=np.float32), h, "float32")


def _session():
    """The stand-in: the subject of tutorials 1-3, aligned (the sforms tutorial 3's export
    writes are written here directly). Returns the subject."""
    subject = TD.Subject()
    home = os.path.expanduser(HOME)
    subject.write_volume(os.path.expanduser(VOLUME))
    _write(os.path.join(home, "Anatomy", "anat_t1.nii"), subject.anatomy, subject.qB_anat,
           subject.T @ subject.qB_anat)
    _write(os.path.join(home, "Raw", "TSeries", "run01.nii"), subject.runs[0], subject.qE,
           subject.T @ subject.qE, tr=TD.TR)
    warn, mlr.warn = mlr.warn, lambda m: None
    try:
        sp, gp = mr_init(home_dir=home, just_get_params=True, default_params=True)
        mr_init(sp, gp, home_dir=home)
    finally:
        mlr.warn = warn
    mlr.reset()
    return subject


def _snapshot(root):
    return {os.path.relpath(os.path.join(d, f), root): (os.path.getsize(os.path.join(d, f)),
                                                         os.path.getmtime(os.path.join(d, f)))
            for d, _, files in os.walk(root) for f in files}


def test_rois_script_on_synthetic_data(scratch_home, capsys):
    subject = _session()
    home = os.path.expanduser("~")                          # the scratch HOME: the session, the volume
    before = _snapshot(home)
    prefs_file = os.environ["MRPY_MRDEFAULTS"]
    had_prefs = os.path.exists(prefs_file)
    capsys.readouterr()
    names = T._exec_block(ROIS, T._python_block(ROIS, "get_roi_base_coords"))
    printed = [l.rstrip() for l in capsys.readouterr().out.splitlines() if l.strip()]
    # what the tutorial shows is what the script printed
    shown = T._text_blocks(T._read(ROIS), "ROI block:")
    assert len(shown) == 1
    assert printed == [l for l in shown[0] if l.strip()]
    # ... and it is right: the block, the counts that keep its volume, the transform, the scan's voxels
    coords = np.asarray(names["roi"].coords)
    assert coords.shape == (4, 12 * 10 * 8) and len({tuple(c) for c in coords[:3].T}) == 960
    n = {float(m.group(1)): int(m.group(2))
         for m in (re.search(r", ([\d.]+) mm: (\d+) voxels", l) for l in printed) if m}
    assert n == {2.0: 960, 2.5: round(960 * 8 / 2.5 ** 3), 3.0: round(960 * 8 / 27)}
    S = np.eye(4)
    S[:3, 3] = -1                                           # indices counted from 1 -> from 0
    anat2roi = np.linalg.inv(subject.qA @ S) @ (subject.T @ subject.qB_anat) @ S
    assert np.allclose(names["view_get"](names["v"], "base2roi", names["r"], 2), anat2roi)
    assert np.allclose(names["scan2roi"], np.linalg.inv(subject.qA @ S) @ (subject.T @ subject.qE) @ S)
    scan = np.asarray(names["scan"])
    assert scan.shape == (3, n[3.0]) and len({tuple(c) for c in scan.T}) == n[3.0]
    assert np.all(scan >= 1) and np.all(scan <= np.array(TD.EPI_SHAPE)[:, None])
    # the scan's voxels lie where the block is: their centres, taken to the ROI's grid
    centre = (np.linalg.inv(subject.qA @ S) @ (subject.T @ subject.qE) @ S
              @ np.vstack([scan, np.ones(scan.shape[1])]))[:3].mean(axis=1)
    assert np.allclose(centre, coords[:3].mean(axis=1), atol=0.6)
    # the session was opened read-only: nothing was written, there or beside it
    assert _snapshot(home) == before and os.path.exists(prefs_file) == had_prefs
    # what the text says of the output is the output
    flat = T._flat_prose(T._read(ROIS))
    assert f"holds {n[2.0]} voxels of the volume's 2 mm grid, {n[2.0] * 8} mm3" in flat
    assert f"it is {n[2.5]} voxels, in the 3 mm scan {n[3.0]}" in flat and f"3 x {n[3.0]}" in flat
    assert "has the length 2.5 / 2" in flat
    assert np.allclose(np.linalg.norm(anat2roi[:3, :3], axis=0), 2.5 / 2)
    assert "the diagonal is a little less (1.245)" in flat and round(float(anat2roi[0, 0]), 3) == 1.245
    x, y, z = (scan - 1).astype(int)                        # the line the text gives for numpy's indices
    assert subject.runs[0][x, y, z].shape == (n[3.0], TD.N_FRAMES)
    assert (f"a canonical volume of {TD.VOLUME_VOXEL:g} mm, a session anatomy of {TD.ANATOMY_VOXEL:g} mm and "
            f"scans of {TD.EPI_VOXEL:g} mm") in flat


def test_rois_tutorial_states_the_codes_numbers():
    flat = T._flat_prose(T._read(ROIS))
    assert f"within {RT.PICK_PX:g} screen pixels of a corner" in flat
    assert f"Only a drag, {RT.CLICK_PX:g} screen pixels or more, edits" in flat
    assert f"within {RT.SIMPLIFY_PX:g} screen pixels of what you traced" in flat
    assert f"from {RT.BRUSH_RADII[0]:g} to {RT.BRUSH_RADII[-1]:g} image pixels" in flat
    assert "by one screen pixel, and by ten with Shift" in flat
    t = RoiToolAt(4.0)
    t.key("right")
    assert np.allclose(t.points[0], (10.25, 10.0))          # one screen pixel: a quarter of an image pixel here
    t.key("shift+right")
    assert np.allclose(t.points[0], (12.75, 10.0))          # ten
    from mrpytools.core import prefs
    assert "roiCorticalDepthDisplayRatio preference, 0.5" in flat
    assert float(prefs.get_pref("roiCorticalDepthDisplayRatio")) == 0.5
    # the status bar's words the text quotes: a click on the first corner closes the outline
    t = RoiToolAt(4.0)
    t.move(10, 10, down=False)
    t.press(10, 10, 1, False, False)
    t.release(10, 10)
    assert 'reads "Outline closed"' in flat and t.closed and t.hint.startswith("Outline closed")
    # the brush's keys, the surface's
    b = RT.RoiTool("brush", 1)
    r0 = b.radius
    b.key("]")
    assert b.radius > r0
    b.key("[")
    assert b.radius == r0 and "[ and ]" in RT.HINTS["brush"] and "M picks up" in RT.HINTS["surface polygon"]
    # the dialogs the text says to answer: the first choice, the boxes that are not ticked
    from mrpytools.roi import convert as CV
    assert CV.CONVERSION_TYPES[0] == "Project through depth" and "keep Project through depth" in flat
    assert CV.COORDINATE_CONVERSIONS[1] == "Only adopt xform" and "Only adopt xform" in flat
    assert CV._roi_checkboxes(["V1"], "%i %s")[0][1] == 0 and "its box is not ticked" in flat
    assert '"Non unique ROI name, please change"' in flat
    assert any("Non unique ROI name, please change" in c for c in T._string_constants())
    source = T._read(os.path.join(T.SRC, "gui", "mainwindow.py"))
    assert re.search(r"^    _keep_out = False", source, re.M) and "it is off when the window opens" in flat


def RoiToolAt(scale):
    """A polygon of three corners drawn at ``scale`` screen pixels an image pixel, the pointer
    away from its corners."""
    t = RT.RoiTool("polygon", 1)
    t.scale = (scale, scale)
    t.bounds = (0.5, 0.5, 200.5, 200.5)
    for x, y in ((10, 10), (60, 10), (60, 60)):
        t.press(x, y, 1, False, False)
        t.release(x, y)
    t.move(120, 120, down=False)
    return t


def _words_of(scene):
    """A scene file's text, its tags taken out, as one line."""
    import html
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", T._read(scene))).split())


def test_rois_film_is_what_the_tutorial_says():
    """The film's project: every scene its index mounts is there with its timeline's key, and the
    numbers the tutorial quotes from it are in its words."""
    index = T._read(os.path.join(VIDEO, "index.html"))
    hosts = re.findall(r'data-composition-id="(\w+)"\s+data-composition-src="(compositions/[\w.]+)"\s+'
                       r'data-start="([\d.]+)"\s+data-duration="([\d.]+)"', index)
    assert len(hosts) == 16
    end = 0.0
    for sid, src, start, duration in hosts:
        assert abs(float(start) - end) < 1e-6               # one after the other, no gap
        end = float(start) + float(duration)
        scene = T._read(os.path.join(VIDEO, src))
        assert f'data-composition-id="{sid}"' in scene and f'window.__timelines["{sid}"] = tl;' in scene
        assert f'src="assets/plates/{os.path.basename(src)[:-5]}.mp4" muted playsinline' in scene
        assert re.search(rf'data-start="0" data-duration="{re.escape(duration)}"', scene)
    assert re.search(rf'data-composition-id="main"\s+data-start="0"\s+data-duration="{end:g}"', index)
    flat = T._flat_prose(T._read(ROIS))
    assert "seven minutes, without sound" in flat and 6.5 * 60 <= end <= 7.5 * 60
    readme = T._read(os.path.join(VIDEO, "README.md"))
    for _, src, _, _ in hosts:                               # every scene is in the README's table
        assert f"`{os.path.basename(src)[:-5]}`" in readme, src
    # two facts the film shares with the text, in the film's own words
    assert "by one screen pixel; with Shift, by ten" in _words_of(os.path.join(VIDEO, "compositions", "s03_move.html"))
    assert "at least half of the depths shown" in _words_of(os.path.join(VIDEO, "compositions", "s10_depth.html"))
    m = re.search(r"V1 as drawn has (\d+) voxels of 1 mm and would get (\d+) voxels of the 3 mm scan; "
                  r"projected through the cortex it has (\d+) and gets (\d+)", flat)
    assert m, "the film's numbers are not quoted as the test expects"
    thin, thin_scan, deep, deep_scan = m.groups()
    data = _words_of(os.path.join(VIDEO, "compositions", "s12_data.html"))
    assert f"V1 would get {thin_scan} scan voxels, not {deep_scan}" in data
    assert f"V1's {thin} voxels become {deep}" in _words_of(os.path.join(VIDEO, "compositions", "s10_depth.html"))
    assert int(thin_scan) == round(int(thin) / 27) and int(deep_scan) == round(int(deep) / 27)
