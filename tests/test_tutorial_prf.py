"""docs/tutorials/07_prf.md (population receptive fields, pRF Analysis (v2)) against the code it
describes -- its core path, steps 1 to 8, and the "Going further" section that reads step 4's
analysis, "The fitted parameters" (tests/test_tutorial_prf_further.py: the rest of "Going
further").

* The session: tutorial 6's, built as tutorial 6's test builds it (tests/_tutorial_prf.py
  ``built_session``: tutorials 1-3 on tests/_tutorial_data.py RetinotopySubject, then tutorial
  6's commands and scripts), once for the module (:func:`run`).
* Then tutorial 7 as a reader runs it: `mrpytools set-stimfile` answered as step 1 shows, step 1's
  script (read-only), the concatenation with its dialog's defaults and `mrpytools info`, the ROI
  drawn on slice 9 through the window's Qt-free code (newROI's dialog, the polygons' corners into
  roi/draw.py draw_roi, the ROI saved as File > ROI > Save selected ROI(s) saves it), Analysis >
  pRF Analysis (v2) through pRF's own dialog code answered as step 4 says ("Set pRF parameters"
  with numWorkers 2 -- any number gives the same fits --, Display stimulus pressed in it, "Choose
  scans"), Display HDR, the overlays with step 5's threshold, pRFPlot and its ROI window for the
  voxel step 6 quotes, a click outside the ROI, the scripts of steps 7 and 8 (read-only) and their
  output, step 4 run again with the same saveName.
* Against the truth: the concatenation is concatTSeries' processing of the MotionComp runs
  (transcribed, to float32 rounding); the noise-free runs -- the raw ones, and the MotionComp ones
  rebuilt with motion compensation's saved transforms -- processed so and fitted with the
  analysis' own fit (tests/_tutorial_prf.py AnalysisFit, which gives the driver's fits bit for
  bit) give the subject's pRFs (the raw runs to 1e-3 deg; the MotionComp ones within what the
  resampling's mixing of neighbours moves them); the noisy fits lie within bounds derived from
  the noise (the linearized parameter SDs for white noise at the concatenation's noise level,
  Bonferroni over the voxels and parameters); the r2 of voxels without a response against a
  simulation of the same fit on noise processed the same way (white, and AR(1) 0.3; the ROI's own
  such voxels by a rank test); corAnal's eccentricity bias on the runs without noise against the
  ring's geometry; step 8's line against the truth's by an exact identity; every number the
  tutorial quotes is recomputed.
* What it names: the dialogs' titles and rows (pRFGUI's code, in order), the plugin's menu item,
  the overlays' colormaps and ranges, the messages it quotes, mlrVol's view of the stimulus (as
  presented: the clockwise run's wedge turns clockwise; MATLAB's upside down) and pRFPlot's pRF
  (y up, numbered upwards); its MATLAB notes (the junk frames MATLAB's pRF_gaussian keeps: NaN;
  the stimulus grid's N/(N-1); MATLAB's Display stimulus upside down, its pRFPlot's y axis
  numbered upside down) and troubleshooting claims (prefitOnly's r2 and MATLAB's on a
  concatenation, a run whose frames do not pair with its stimfile -- its model NaN --, a stimfile
  of another experiment, an average with a reversed run, an empty restriction and none, a missing
  analysis).
"""

import builtins
import io
import math
import os
import re
from contextlib import redirect_stdout

import numpy as np
import pytest

import _tutorial_prf as P
import test_tutorial_retinotopy as R
import test_tutorials as T
from _tutorial_data import RET_EPI_SHAPE, RET_JUNK, RET_NOISE, RetinotopySubject
from mrpytools import cli
from mrpytools.core.mlr import close_session, mlr, open_session
from mrpytools.core.ui import HeadlessUI, use_ui
from mrpytools.core.view import new_view, view_get, view_set

#: step 4's answer in "Set pRF parameters": the defaults with 2 processes (any number gives the
#: same fits; the tutorial's block comes from a computer with 4 cores and the default, 4)
WORKERS = 2


@pytest.fixture(autouse=True)
def _mlr_reset_afterwards():
    yield
    mlr.reset()


# ----------------------------------------------------------------------------------------------
# the session and the core path, once for the module
# ----------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """Tutorial 6's session, then tutorial 7's steps 1 to 4 as a reader runs them (the module
    docstring). Returns what the checks read: the outputs, the dialogs seen, the messages."""
    from mrpytools.analysis.concat import concat_tseries
    from mrpytools.analysis.prf import gui as G
    from mrpytools.analysis.prf.driver import pRF
    from mrpytools.edit.baseanatomy import use_current_scan
    from mrpytools.edit.filesave import load_analysis
    from mrpytools.gui import logic as L
    from mrpytools.io.matfile import MatStruct
    from mrpytools.roi import commands as RC

    mh = P.ModuleHome(tmp_path_factory.mktemp("prf7"))
    ui = HeadlessUI()
    out = {}
    try:
        with use_ui(ui), P.registry_kept():
            P.register_prf_plugin()
            subject, folder = P.built_session(mh.home)
            out.update(subject=subject, folder=folder, home=mh.home)

            # ---- step 1: mrpytools set-stimfile, answered y; then step 1's script (read-only)
            typed = []

            def answer(prompt=""):
                print(prompt)
                typed.append("y")
                return "y"
            saved_input, builtins.input = builtins.input, answer
            try:
                buf = io.StringIO()
                with redirect_stdout(buf):
                    assert cli.main(["set-stimfile", folder]) == 0
            finally:
                builtins.input = saved_input
            assert typed == ["y"]
            out["set_stimfile"] = [l.rstrip() for l in buf.getvalue().splitlines()]
            buf = io.StringIO()
            with redirect_stdout(buf):
                P.exec_read_only("kinds = {1:", folder)
            out["check"] = [l for l in buf.getvalue().splitlines() if l.strip()]

            # ---- step 2: Concatenate Time Series with its dialog's defaults; mrpytools info
            open_session(folder)
            v = new_view()
            view_set(v, "curGroup", "MotionComp")
            params = concat_tseries(v, just_get_params=True, default_params=True)
            out["concat_params"] = params
            n_messages = len(ui.messages)
            concat_tseries(v, params)
            out["concat_messages"] = [m.strip("\n") for m in ui.messages[n_messages:]]
            close_session()
            buf = io.StringIO()
            with redirect_stdout(buf):
                assert cli.main(["info", folder]) == 0
            out["info"] = [l for l in buf.getvalue().splitlines() if l.strip()]

            # ---- step 3: the mean of MotionComp scan 1 as base, co of the averages with Min
            # 0.3, ROI > Create > Polygon ('visual') and ROI > Add > Polygon on slice 9, saved
            open_session(folder)
            v = new_view()
            view_set(v, "curGroup", "MotionComp")
            view_set(v, "curScan", 1)
            assert use_current_scan(v) is not None
            view_set(v, "curGroup", "Averages")
            load_analysis(v, "corAnal/corAnal.mat")
            names = list(view_get(v, "overlayNames"))
            L.on_overlay_selection(v, [names.index("co") + 1])
            L.on_overlay_min(v, 0.3, (0.0, 1.0), True)
            out["co_min"] = view_get(v, "overlayMin", "co")
            out["co"] = np.asarray(view_get(v, "overlayData", 1, names.index("co") + 1), float)
            asked = []

            def ask(title, info, defaults=None, *a, **k):
                asked.append((title, info))
                return dict(defaults or {}, name="visual")
            mlr.ask = ask
            try:
                assert RC.cmd_new_roi(v) == 1
            finally:
                mlr.reset_hooks()
            out["roi_dialog"] = asked
            P.draw_regions(v, P.SLICE, P.REGIONS)
            out["roi_coords"] = np.asarray(view_get(v, "roiCoords", 1), float)
            RC.cmd_save_rois(v, "selected")

            # ---- step 4: the Concatenation group, Analysis > pRF Analysis (v2): its dialogs,
            # Display stimulus pressed in the main one (the button's callback: the dialog's
            # values, passParams), then OK and "Choose scans"
            view_set(v, "curGroup", "Concatenation")
            out["prf_analyses_before"] = G.prf_analyses(v)
            pressed = {}

            def display_stimulus(values):
                n0 = len(ui.messages)
                pressed["volume"] = G.stimulus_volume(v, MatStruct(**values))
                pressed["messages"] = [m.strip("\n") for m in ui.messages[n0:]]
            dialogs = P.Dialogs(ui, [(G.DIALOG_TITLE, {"numWorkers": float(WORKERS)})],
                                [("Choose scans", [1])],
                                pressed={G.DIALOG_TITLE: display_stimulus})
            n_messages = len(ui.messages)
            pRF(v)
            dialogs.done()
            out["dialogs"] = dialogs
            out["messages"] = [m.strip("\n") for m in ui.messages[n_messages:]]
            out["stimulus_volume"] = pressed["volume"]
            out["display_messages"] = pressed["messages"]
            # Display HDR, with the dialog's values
            values = {row[0]: row[1] for row in dialogs.seen[0][1]}
            fp = view_get(v, "analysisParams").pRFFit.copy(deep=False)
            fp.dispStimScan = float(values["dispStimScan"])
            out["hdr"] = G.hdr_figure(fp)
            out["analysis"] = view_get(v, "analysis")
            out["clip_across"] = view_get(v, "clipAcrossOverlays")
            close_session()
        yield out
    finally:
        mh.close()


@pytest.fixture(scope="module")
def nf_subject():
    return RetinotopySubject(noise=0.0)


def _open_analysis(folder):
    """The session open, a view on the Concatenation group with step 4's analysis and the ROI."""
    from mrpytools.edit.filesave import load_analysis
    from mrpytools.roi.ops import load_roi
    open_session(folder)
    v = new_view()
    view_set(v, "curGroup", "Concatenation")
    load_roi(v, ["visual"])
    load_analysis(v, "pRFAnal/pRF.mat")
    return v


def _overlays(v):
    return {n: np.asarray(view_get(v, "overlayData", 1, view_get(v, "overlayNum", n)), float)
            for n in view_get(v, "overlayNames")}


def _roi_mask():
    m = np.zeros(RET_EPI_SHAPE, bool)
    for t in P.region_voxels([P.SLICE], P.REGIONS):
        m[t] = True
    return m


def _analysis(run):
    """(analysis, d, overlays) of step 4's analysis, read from its file."""
    v = _open_analysis(run["folder"])
    try:
        return view_get(v, "analysis"), view_get(v, "d", 1), _overlays(v)
    finally:
        close_session()


def _concatenation(run, vox):
    """The concatenation's time series (double) at ``vox`` (0-based (x, y, z) arrays)."""
    open_session(run["folder"])
    try:
        v = new_view()
        return R._series(v, 1, view_get(v, "groupNum", "Concatenation"))[vox]
    finally:
        close_session()


def _stimulus_edges(run, d):
    """(the stimulus' outer radius, one stimulus pixel) in degrees."""
    from mrpytools.io.matfile import loadmat
    stimulus = loadmat(os.path.join(run["folder"], "Etc", "261204_stim01.mat"))["stimulus"]
    return float(stimulus.maxRadius), float(np.diff(np.asarray(d.stimX, float)[:2, 0])[0])


# ----------------------------------------------------------------------------------------------
# step 1
# ----------------------------------------------------------------------------------------------
def test_step1_links_and_their_check(run):
    """set-stimfile's listing holds the stimfiles' lines the tutorial shows and the question it
    quotes (the guess by order; y saves it); every run of group Raw is then linked to its
    stimfile; step 1's script (read-only) prints what the tutorial shows, and the stimfiles'
    record of what was shown matches the runs -- a run without a link prints that line --; the
    images the analysis draws are a tenth of the display's width and height, one per volume."""
    from _tutorial_data import RET_RUNS
    from mrpytools.edit.setstimfile import set_stimfile
    from mrpytools.io.matfile import as_list, loadmat
    text, flat = P.text(), P.flat()
    (shown,) = T._text_blocks(text, "261204_stim01.mat->1 ")
    listing = run["set_stimfile"]
    k = listing.index(shown[0])
    assert listing[k:k + len(shown)] == shown and len(shown) == 4
    prompt = "Enter association array or (y to accept current, q to quit):"
    p = listing.index(prompt)
    assert p > k and listing[p + 1] == "(setStimfile) Saving stimfile association"
    assert f'asks "{prompt}"' in flat and '"(setStimfile) Saving stimfile association"' in flat
    assert sum("Volumes=168" in l for l in listing) == 4
    session = loadmat(os.path.join(run["folder"], "mrSession.mat"))
    raw = as_list(session["groups"])[0]
    assert [a.stimFileName for a in as_list(raw.auxParams)] == \
        [f"261204_stim0{k}.mat" for k in range(1, 5)]
    (printed,) = T._text_blocks(text, "scan 1 (wedges CW)")
    assert run["check"] == printed
    for line, (kind, direction, description) in zip(printed, RET_RUNS):
        assert f"({description}): " in line and f"{kind}, direction {direction:+d}," in line
    assert "−1 for clockwise wedges and contracting rings, +1 for counter-clockwise wedges and " \
           "expanding rings" in flat
    # a run without a link: its own line (scan 2 unlinked for the check, then linked again)
    quiet = lambda *_a, **_k: None              # noqa: E731
    assert set_stimfile(run["folder"], association=[1, 0, 3, 4], out=quiet) is not None
    try:
        buf = io.StringIO()
        with redirect_stdout(buf):
            P.exec_read_only("kinds = {1:", run["folder"])
        unlinked = [l for l in buf.getvalue().splitlines() if l.strip()]
    finally:
        assert set_stimfile(run["folder"], association=[1, 2, 3, 4], out=quiet) is not None
    assert unlinked == [printed[0], "scan 2 (wedges CCW): no stimfile linked"] + printed[2:]
    open_session(run["folder"])
    try:
        v = new_view()
        stims = [view_get(v, "stimfile", s, "Raw")[0] for s in range(1, 5)]
        assert [os.path.basename(p) for p in view_get(v, "stimFileName", 1, "Concatenation")] == \
            [f"261204_stim0{k}.mat" for k in range(1, 5)]
    finally:
        close_session()
    assert [(float(s.myscreen.screenWidth), float(s.myscreen.screenHeight)) for s in stims] == \
        [(800.0, 600.0)] * 4
    v = _open_analysis(run["folder"])
    try:
        d = view_get(v, "d", 1)
    finally:
        close_session()
    images = list(np.ravel(d.stim)) if isinstance(d.stim, np.ndarray) else list(d.stim)
    assert [np.asarray(s.im).shape for s in images] == [(80, 60, 168)] * 4
    assert "a tenth of the display's width and height (80 × 60 pixels for the example's " \
           "800 × 600), 168 images per run" in flat


# ----------------------------------------------------------------------------------------------
# step 2
# ----------------------------------------------------------------------------------------------
def test_step2_concatenation(run):
    """The dialog's defaults the tutorial names; the harmless header line it quotes; `mrpytools
    info`'s lines (the example's dims); 640 frames, 8 junk frames dropped from each run; the file
    of 32-bit numbers (2 GB at the example's size); the concatenation's data are concatTSeries'
    processing of the MotionComp runs (transcribed); the stimulus' frequency against the
    cutoff."""
    from mrpytools.io.tseries import load_tseries
    flat = P.flat()
    p = run["concat_params"]
    assert (p.filterType, float(p.filterCutoff), int(p.percentSignal)) == \
        ("Detrend and highpass", 0.01, 1)
    assert "filterType Detrend and highpass, filterCutoff 0.01, percentSignal ticked" in flat
    assert np.ravel(p.scanList).tolist() == [1, 2, 3, 4]
    assert any(m.startswith("(mlrImageHeaderLoad) Ignoring associated mat file ") and
               m.endswith(" because is not a MLR header") for m in run["concat_messages"])
    assert '"(mlrImageHeaderLoad) Ignoring associated mat file ... because is not a MLR header"' \
        in flat
    (shown,) = T._text_blocks(P.text(), "  group 'Concatenation'")
    info = run["info"]
    k = [i for i, l in enumerate(info) if "group 'Concatenation'" in l][0]

    def dims(lines):
        return [re.sub(r"\d+x\d+x\d+, ", "DIMS, ", " ".join(l.split())) for l in lines]
    assert dims(info[k:k + 2]) == dims(shown)
    assert "104x104x72" in shown[1] and "(the example's scans have 104 × 104 × 72 voxels)" in flat
    assert "4 × 160 = 640 frames" in flat
    open_session(run["folder"])
    try:
        v = new_view()
        gc, gm = (view_get(v, "groupNum", g) for g in ("Concatenation", "MotionComp"))
        assert view_get(v, "nFrames", 1, gc) == 640
        assert np.ravel(view_get(v, "totalJunkedFrames", 1, gc)).tolist() == [RET_JUNK] * 4
        path = view_get(v, "tseriesPath", 1, gc)
        x, y, z = np.nonzero(np.ones(RET_EPI_SHAPE, bool))
        vox = (x[::37], y[::37], z[::37])               # (every 37th voxel of the slab)
        mc = [R._series(v, s, gm) for s in range(1, 5)]
        cat = np.asarray(load_tseries(v, 1, None, None, None, None, "double", gc), float)
    finally:
        close_session()
    # one file of 32-bit numbers: the slab's voxels x 640 frames x 4 bytes, and a header
    n_bytes = int(np.prod(RET_EPI_SHAPE)) * 640 * 4
    assert n_bytes <= os.path.getsize(path) <= n_bytes + 4096
    assert round(104 * 104 * 72 * 640 * 4 / 1e9) == 2
    assert "about 2 GB for the example's 104 × 104 × 72 voxels and 640 frames" in flat
    want = P.processed(mc, vox)
    got = cat[vox]
    ok = np.isfinite(want).all(axis=1)
    assert ok.sum() > 200                               # (the edges: no data in some frames)
    assert np.abs(got[ok] - want[ok]).max() < 4 * 2.0 ** -24 * np.abs(want[ok]).max()
    # the stimulus repeats every 24 s (10 cycles in a run's 160 frames): the filter keeps it
    assert "(0.042 Hz)" in flat and round(1 / (16 * 1.5), 3) == 0.042
    assert P.FILTERS[0][10] > 0.999


# ----------------------------------------------------------------------------------------------
# step 3
# ----------------------------------------------------------------------------------------------
def test_step3_roi(run):
    """newROI's dialog; the ROI holds the voxels of the two polygons on slice 9 -- 128, 72 of them
    responding --, each polygon a voxel outside a coloured region (co >= 0.3 in the wedges'
    average: the responding block's voxels of that slice) all round; saved in ROIs/visual.mat."""
    flat = P.flat()
    subject = run["subject"]
    title, info = run["roi_dialog"][0]
    assert title == "Create a new ROI" and f'"{title}"' in flat
    assert [row[0] for row in info] == ["name", "color", "notes"]
    got = {(int(a) - 1, int(b) - 1, int(c) - 1) for a, b, c in run["roi_coords"][:3].T}
    assert got == P.region_voxels([P.SLICE], P.REGIONS) and len(got) == 128
    responding = {tuple(t) for t in subject.voxels.tolist()}
    assert len(got & responding) == 72
    assert "The example's ROI is the two polygons on slice 9: 128 voxels, 72 of them responding" \
        in flat
    assert run["co_min"] == 0.3
    co = run["co"]
    on_slice = {t for t in responding if t[2] == P.SLICE - 1}
    assert all(co[t] >= 0.3 for t in on_slice)
    for (x0, x1, y0, y1) in P.REGIONS:
        inside = [t for t in on_slice if x0 <= t[0] + 1 <= x1 and y0 <= t[1] + 1 <= y1]
        xs, ys = [t[0] + 1 for t in inside], [t[1] + 1 for t in inside]
        assert (min(xs) - 1, max(xs) + 1, min(ys) - 1, max(ys) + 1) == (x0, x1, y0, y1)
    assert os.path.isfile(os.path.join(run["folder"], "ROIs", "visual.mat"))
    assert "`ROIs/visual.mat`" in flat and "slice 9 of the stand-in's 18" in flat
    assert RET_EPI_SHAPE[2] == 18


# ----------------------------------------------------------------------------------------------
# step 4
# ----------------------------------------------------------------------------------------------
def _table_rows(heading):
    """The first column of the table under ``heading``, its cells split at ', '."""
    part = P.text().split(heading, 1)[1].split("\n## ", 1)[0].split("\n### ", 1)[0]
    rows = re.findall(r"(?m)^\| ([^|]+?) \|", part)
    return [c.strip() for r in rows[1:] if not r.startswith("---") for c in r.split(",")]


def _said(messages, shown):
    """Whether the tutorial's block of messages ``shown`` is said in that order: lines as they
    are, but the computer's line (its cores and processes), the processes of the scan's line,
    the elapsed times and the saved file's folder. Returns the first line not found, or None."""
    k = 0
    for line in shown:
        if line.startswith("(pRF) This computer has"):
            pattern = r"\(pRF\) This computer has \d+ cores.*; fitting with up to \d+ processes"
        elif line.startswith("Saving "):
            pattern = r"Saving .*/Concatenation/pRFAnal/pRF\.mat\.\.\.done"
        elif " took " in line:
            pattern = re.escape(line.split(" took ")[0]) + r" took .*"
        else:
            pattern = re.sub(r"running\\ on\\ \d+\\ processor", r"running on \\d+ processor",
                             re.escape(line))
        while k < len(messages) and not re.fullmatch(pattern, messages[k]):
            k += 1
        if k == len(messages):
            return line
        k += 1
    return None


def test_step4_dialogs_and_the_run(run):
    """The dialogs as pRF's own code shows them: no 'Continue existing analysis?' on a group
    without an analysis, then 'Set pRF parameters' with the rows of the tutorial's table in their
    order and the defaults it names, restrict None where no ROI is loaded, then 'Choose scans' with
    none selected and the concatenation's entry; Display stimulus pressed in the dialog draws the
    images, which the fit then takes again; the run's messages (the tutorial's shortened block line
    by line, the lines it says it leaves out there); the analysis' four overlays and its file;
    Display HDR (0 to 25 s, its peak 4 s after the stimulus); the prefit's grid."""
    from mrpytools.analysis.prf import gui as G
    from mrpytools.analysis.prf.fit import prefit_grid
    from mrpytools.plugins import pRFv2
    text, flat = P.text(), P.flat()
    assert run["prf_analyses_before"] == []
    dialogs = run["dialogs"]
    title, info = dialogs.seen[0]
    assert title == G.DIALOG_TITLE and f'"{title}"' in flat
    rows = [row[0] for row in info]
    assert _table_rows('### The dialog: "Set pRF parameters"') == rows
    values = {row[0]: row[1] for row in info}
    assert info[rows.index("restrict")][1][0] == "ROI: visual" and "`ROI: visual`" in flat
    assert values["rfType"][0] == "gaussian" and values["algorithm"][0] == "nelder-mead"
    assert (values["timelag"], values["tau"], values["exponent"]) == (1, 0.6, 6)
    assert "| timelag, tau, exponent | the gamma HRF: 1 s, 0.6 s, 6 by default |" in text
    assert values["nestedStart"][0] == "auto" and values["hrfType"][0] == "canonical"
    assert int(values["applyFiltering"]) == 1 and int(values["verbose"]) == 1
    assert int(values["defaultConstraints"]) == 1 and float(values["stimImageDiffTolerance"]) == 5
    assert values["saveName"] == "pRF" and values["groupName"][0] == "Concatenation"
    for button in ("Display stimulus", "Display HDR"):
        assert any(f"buttonString={button}" in row for row in info) and f"**{button}**" in flat
    assert pRFv2.MENU_LABEL == "pRF Analysis (v2)" and "**pRF Analysis (v2)**" in flat
    ((list_title, items, preselected),) = dialogs.list_seen
    assert list_title == "Choose scans" and f'"{list_title}"' in flat and preselected == []
    assert items[0].startswith("1:Concatenation of MotionComp: [1-4] (")
    assert "`1:Concatenation of MotionComp: [1-4] (...)`" in flat
    assert G.CONTINUE_TITLE == "Continue existing analysis?" and f'"{G.CONTINUE_TITLE}"' in flat
    # restrict where the window has loaded no ROI: None, every voxel of the scan
    open_session(run["folder"])
    try:
        v = new_view()
        view_set(v, "curGroup", "Concatenation")
        assert G.restrict_choices(v) == ["None"]
    finally:
        close_session()
    assert "with none it reads None, which fits every voxel of the scan" in flat
    # Display stimulus, pressed in the dialog: it draws the images; the fit takes them again
    pressed = run["display_messages"]
    assert pressed[0] == "(pRFFit) Computing stim image"
    # (as the fit uses them, as presented: no flip, nor MATLAB's message claiming one)
    assert pressed[-1] == G.DISPLAY_STIMULUS_NOTE
    assert not any("Flipping" in m for m in pressed)
    messages = run["messages"]
    start = messages.index("(pRF) Running on scans Concatenation:1 (restrict ROI: visual)")
    assert "(pRFFit) Using precomputed stim image" in messages[start:]
    assert "(pRFFit) Computing stim image" not in messages[start:]
    assert '(without it: "(pRFFit) Computing stim image")' in flat
    # the run's messages: the block, shortened as the tutorial says
    (shown,) = T._text_blocks(text, "(pRF) Running on scans")
    assert _said(messages, shown) is None, _said(messages, shown)
    voxel_line = [l for l in shown if l.startswith("Voxel ")][0]
    assert voxel_line in messages and "[%2d %2d %2d]" % P.VOXEL in voxel_line
    assert sum(1 for m in messages if re.match(r"Voxel +\d+/128: \[", m)) == 128
    assert sum(1 for m in messages if re.match(r"\(pRFFit\) Computing prefit model response "
                                               r"\d+/7623:", m)) == 7623
    assert shown[3].startswith("(pRFFit) Computing 7623 prefit model responses")
    assert shown[6].startswith("(pRF) Computing gaussian fits")
    first = {s: next(i for i, m in enumerate(messages) if m.startswith(s)) for s in
             ("(pRFFit) Computing 7623 prefit", "(pRFFit) Computing prefit model response 1/",
              "(pRF) This computer has", "(pRF) Computing gaussian fits", "Voxel   1/128")}
    order = list(first.values())
    assert order == sorted(order)
    left_out = [m for m in messages[start:] if m.strip() and re.fullmatch(r"=+", m.strip())]
    canonical = [m.strip() for m in messages[start:] if "canonical" in m or "valid voxel" in m]
    assert len(left_out) >= 3 and len(canonical) == 2
    assert canonical[0].startswith("(pRF) Attempting to obtain canonical from voxel")
    assert "shortened: without the separator lines of = signs, the line of each of the 7623 " \
           "prefit pRFs (after the fourth line), the lines of the voxels (after the seventh; " \
           "one is shown) and two lines, near the end, about the voxel the analysis' record of " \
           "the HRF is taken from" in flat
    computer = [l for l in shown if l.startswith("(pRF) This computer has")][0]
    assert computer == "(pRF) This computer has 4 cores; fitting with up to 4 processes"
    assert "running on 4 processor(s)" in " ".join(shown)
    assert "Here it is on a computer with 4 cores" in flat
    a = run["analysis"]
    assert a.name == "pRF" and [o.name for o in a.overlays] == \
        ["r2", "polarAngle", "eccentricity", "rfHalfWidth"]
    assert os.path.isfile(os.path.join(run["folder"], "Concatenation", "pRFAnal", "pRF.mat"))
    assert "`Concatenation/pRFAnal/pRF.mat`" in flat
    trace = run["hdr"].panels[0].traces[0]
    assert float(trace.x[0]) == 0 and abs(float(trace.x[-1]) - 25) < 1e-9
    assert abs(float(trace.x[np.argmax(trace.y)]) - 4.0) < 0.05
    assert "a gamma function that peaks 4 s after a brief stimulus" in flat
    assert "**Display HDR** draws the HRF from 0 to 25 s" in flat
    grid = prefit_grid(False)
    assert int(grid.n) == 7623 and int(prefit_grid(True).n) == 196
    xs = np.unique(np.ravel(grid.x))
    assert len(xs) == 33 == len(np.unique(np.ravel(grid.y)))
    assert (xs.min(), xs.max()) == (-0.4, 0.4)                 # (fractions of width, height)
    assert len(np.unique(np.ravel(grid.rfHalfWidth))) == 7
    assert "7623 pRFs, centres on a grid of 33 × 33 positions over the central 80 % of the " \
           "stimulus' width and height with 7 sizes for each" in flat


def test_step4_display_stimulus_in_mlrvol(run, monkeypatch):
    """Display stimulus: 672 images of 80 x 60 in mlrVol (imageOrientation 1); its view titled
    Axial shows one image (X to the right, Y up), the Z field's buttons step and animate -- and
    the images are drawn as they were presented (the user's request of 2026-12-09): on the
    clockwise run's first frames analysed the wedge the model sees at 45, 22.5, 0, -22.5 degrees
    (polar angle in the stimulus' coordinates, turning clockwise) is drawn at the same angles on
    the screen, turning clockwise; the tutorial's runs as it describes them. MATLAB's Display
    stimulus (``matlab=True``: its second flip in y) draws the wedge at -45, -22.5, 0, 22.5
    degrees, turning counter-clockwise -- the tutorial's MATLAB note."""
    from mrpytools.analysis.prf import gui as G
    from mrpytools.analysis.prf import stimulus as S
    from mrpytools.io.matfile import MatStruct
    from mrpytools.plot.figure import panel_ydir
    from mrpytools.plot.mlrvol import mlr_vol
    flat = P.flat()
    im = run["stimulus_volume"]
    assert im.shape == (80, 60, 672) and set(np.unique(im)) <= {0.0, 1.0}
    assert "672 images (4 × 168) of 80 × 60 pixels in the example" in flat
    _a, d, _ov = _analysis(run)
    stim = list(np.ravel(d.stim)) if isinstance(d.stim, np.ndarray) else list(d.stim)
    X, Y = (np.asarray(q, float) for q in (stim[0].x, stim[0].y))
    volumes = (9, 10, 11, 12)                           # (run 1, the first frames analysed)
    model = []
    for volume in volumes:
        a = np.asarray(stim[0].im, float)[:, :, volume - 1]
        model.append(math.degrees(math.atan2((a * Y).sum(), (a * X).sum())))
    assert np.allclose(model, [45, 22.5, 0, -22.5], atol=0.5)

    def screen_angles(volume_images):
        """The wedge's polar angle on mlrVol's view Axial (x to the right, y up on the screen)
        in each of ``volumes``."""
        with use_ui(HeadlessUI()):
            vol = mlr_vol(volume_images, imageOrientation=1)
            rows = vol.coord_params_info()
            assert any("buttonString=Animate Z" in row for row in rows)
            assert [r[0] for r in rows][:3] == ["X", "Y", "Z"]
            out = []
            for volume in volumes:
                vol.set_coordinate(3, volume)
                (axial,) = [p for p in vol.spec().panels
                            if p.image is not None and "Axial" in p.title]
                assert (axial.xlabel, axial.ylabel) == ("X", "Y")
                assert panel_ydir(axial) == "reverse"        # (row 1 at the top: y up is -row)
                img = np.nan_to_num(np.asarray(axial.image.data, float))
                r, c = np.nonzero(img > img.max() / 2)
                r0, c0 = (img.shape[0] - 1) / 2, (img.shape[1] - 1) / 2
                out.append(math.degrees(math.atan2(-(r.mean() - r0), c.mean() - c0)))
            vol.close()
        return out
    assert np.allclose(screen_angles(im), model, atol=0.5)
    # MATLAB's Display stimulus (matlab=True), with the analysis' own images
    values = {row[0]: row[1] for row in run["dialogs"].seen[0][1]}
    v = _open_analysis(run["folder"])
    try:
        monkeypatch.setattr(S, "get_stim", lambda *a, **k: stim)
        im_matlab = G.stimulus_volume(v, MatStruct(**values), matlab=True)
    finally:
        close_session()
    assert np.array_equal(im_matlab, im[:, ::-1, :])
    assert np.allclose(screen_angles(im_matlab), [-m for m in model], atol=0.5)
    assert "Its view titled Axial shows one image as it was presented, X to the right and Y " \
           "up" in flat and "**Animate Z** plays them" in flat
    assert "in the example the first run's wedge turns clockwise and the second's " \
           "counter-clockwise, the third run's rings expand and the fourth's contract" in flat
    assert "tick yFlipStimulus (mirrored up-down) or xFlipStimulus (left-right), and the model " \
           "gets, and Display stimulus shows, what the subject saw" in flat
    assert "MATLAB's **Display stimulus** shows the images upside down" in flat
    assert "so a clockwise wedge turns counter-clockwise there (`matlab=True` keeps MATLAB's)" \
        in flat
    assert "mlrVol shows the images upside down" not in flat
    assert "turns counter-clockwise there. Check" not in flat


# ----------------------------------------------------------------------------------------------
# step 5
# ----------------------------------------------------------------------------------------------
def test_step5_overlays_and_the_threshold(run):
    """The overlays' colormaps and ranges as the tutorial describes them (hsv over [-pi, pi]: the
    colours it names); Clip across overlays on; the ROI's r2 (the responding voxels' range, the
    others' largest); r2's Min 0.1 draws polarAngle on slice 9 exactly where r2 >= 0.1: the
    responding voxels; the stimulus' outer radius; the sizes against rfHalfWidth's range; Edit
    Overlay's range row."""
    from mrpytools.core.prefs import get_pref
    from mrpytools.edit.baseanatomy import use_current_scan
    from mrpytools.edit.filesave import load_analysis
    from mrpytools.gui import logic as L
    from mrpytools.mlab import copper, hot, hsv, pink
    from mrpytools.render.display import refresh_display
    flat = P.flat()
    o = {x.name: x for x in run["analysis"].overlays}
    assert np.allclose(np.asarray(o["polarAngle"].colormap, float), hsv(256))
    assert np.allclose(np.ravel(o["polarAngle"].range), [-np.pi, np.pi])
    assert np.allclose(np.asarray(o["eccentricity"].colormap, float), copper(256))
    assert np.allclose(np.asarray(o["rfHalfWidth"].colormap, float), pink(256))
    assert np.ravel(o["eccentricity"].range).tolist() == [0, 15] == \
        np.ravel(o["rfHalfWidth"].range).tolist()
    assert np.allclose(np.asarray(o["r2"].colormap, float), hot(312)[-256:])
    assert o["r2"].colormapType == "setRangeToMax"
    assert all(str(x.interrogator) == "pRFPlot" for x in o.values())
    assert run["clip_across"] == 1
    cmap = hsv(256)

    def colour(angle):
        return cmap[min(255, int((angle + np.pi) / (2 * np.pi) * 256))]
    assert np.allclose(colour(-np.pi), [1, 0, 0]) and np.allclose(colour(0), [0, 1, 1])
    yg, bv = colour(-np.pi / 2), colour(np.pi / 2)
    assert yg[1] == 1 and yg[2] == 0 and 0.4 < yg[0] < 0.6       # yellow-green
    assert bv[2] == 1 and bv[1] == 0 and 0.4 < bv[0] < 0.6       # blue-violet
    assert "red to the left (±π), yellow-green down (−π/2), cyan to the right (0), " \
           "blue-violet up (π/2)" in flat
    subject = run["subject"]
    _a, d, ov = _analysis(run)
    r2 = ov["r2"]
    roi = _roi_mask()
    # (every voxel of the ROI has a finite r2 on every computer: a fit that ends where the
    # prediction is flat reports 0, fit._constant_scaled -- (5, 9, 8)'s, NaN on the user's Mac
    # before 2026-12-11, which r2's threshold then let through)
    assert np.isnan(r2[~roi]).all() and np.isfinite(r2[roi]).all()
    resp = subject.responding
    vals_resp, vals_null = r2[roi & resp], r2[roi & ~resp]
    assert vals_resp.size == 72 and vals_null.size == 56
    q = re.search(r"the ROI's 72 responding voxels have r2 from (\d+\.\d+) to (\d+\.\d+), its 56 "
                  r"voxels without a response at most (\d+\.\d+)", flat)
    assert q
    lo, hi, top = (float(x) for x in q.groups())
    assert round(vals_resp.min(), 2) == lo and round(vals_resp.max(), 2) == hi
    assert np.nanmax(vals_null) <= top < np.nanmax(vals_null) + 0.01
    # the stimulus' outer radius, and the sizes against rfHalfWidth's colour range
    edge, _pixel = _stimulus_edges(run, d)
    assert edge == 11.25 and "11.25° in the example (the stimfile's `stimulus.maxRadius`)" in flat
    sigma = subject.truth[:, 2]
    assert (round(sigma.min(), 1), round(sigma.max(), 1)) == (0.8, 2.1)
    assert sigma.max() / 15 < 1 / 7
    assert "the stand-in's sizes, 0.8° to 2.1°, take only the darkest seventh of the colours" \
        in flat
    assert get_pref("overlayRangeBehaviour") == "Classic"
    assert "type `[0 3]` into overlayRange" in flat
    # the threshold, in the window: r2's Min 0.1, then polarAngle shown
    open_session(run["folder"])
    try:
        v = new_view()
        view_set(v, "curGroup", "MotionComp")
        view_set(v, "curScan", 1)
        assert use_current_scan(v) is not None
        view_set(v, "curGroup", "Concatenation")
        load_analysis(v, "pRFAnal/pRF.mat")
        names = list(view_get(v, "overlayNames"))
        L.on_overlay_selection(v, [names.index("rfHalfWidth") + 1])
        from mrpytools.edit.overlay import edit_overlay
        with use_ui(HeadlessUI()) as hui:
            edit_overlay(v)
            ((call,),) = [hui.calls_to("params_dialog")]
            assert call.args[0] == "Edit overlay parameters"
            assert np.ravel(call.kwargs["defaults"]["overlayRange"]).tolist() == [0, 15]
        L.on_overlay_selection(v, [names.index("r2") + 1])
        L.on_overlay_min(v, P.CUTOFF, (0.0, 1.0), True)
        L.on_overlay_selection(v, [names.index("polarAngle") + 1])
        view_set(v, "sliceOrientation", "axial")
        view_set(v, "curSlice", P.SLICE)
        out = refresh_display(v)
    finally:
        close_session()
    drawn = np.asarray(out.overlays.alphaMaps, float)[:, :, 0, 0] > 0
    coords = np.rint(np.asarray(out.overlays.coords, float)).astype(int)
    shown = {tuple(c - 1) for c in coords[drawn].reshape(-1, coords.shape[-1])[:, :3]}
    z0 = P.SLICE - 1
    want = {(i, j, z0) for i, j in zip(*np.nonzero(np.nan_to_num(r2[:, :, z0]) >= P.CUTOFF))}
    assert shown == want == {t for t in map(tuple, subject.voxels.tolist()) if t[2] == z0}
    assert "below **Clipping overlays** choose r2, type 0.1 into the **Min** field and press " \
           "Return" in flat
    assert "0.1 suits the example's ROI, far above what its noise reached" in flat


def test_step5_noise_r2(run):
    """What r2 a voxel without a response reaches. The helper that fits series of one's own with
    the analysis' fit gives the driver's own fits, bit for bit (a subset of the ROI's voxels).
    Then 200 series of noise processed as the concatenation processes the data -- white, and
    AR(1) with 0.3 between neighbouring frames (fixed seeds) --: a fit whose r2 is 0 is one that
    ended where its prediction is flat (it explains nothing; never NaN: fit._constant_scaled,
    MATLAB's computation is 0/0 there up to rounding); the numbers quoted
    (step 5's summary, "About the numbers"); the ROI's own voxels without a response (white noise
    after motion compensation's resampling, which r2 does not see) against the white null by a
    two-sided rank test (Mann-Whitney, P = 1e-4)."""
    flat = P.flat()
    a, d, ov = _analysis(run)
    fit = P.AnalysisFit(a, d)
    vox_all = P.analysis_voxels(d)
    sub = np.arange(0, 128, 8)
    vox = tuple(c[sub] for c in vox_all)
    p, r2 = fit.fit(_concatenation(run, vox))
    assert np.array_equal(p, np.asarray(d.params, float)[:, sub].T)
    assert np.array_equal(r2, ov["r2"][vox])
    edge, pixel = _stimulus_edges(run, d)
    sims = {}
    for name, rho, seed in (("white", 0.0, 7), ("ar", 0.3, 8)):
        params, r2s = P.null_r2(fit, rho, seed=seed)
        assert r2s.size == 200
        assert not np.isnan(r2s).any()
        for i in np.flatnonzero(~(r2s > 0)):
            assert P.flat_prediction(params[i], edge, pixel), params[i]
        sims[name] = r2s
    white, ar = sims["white"], sims["ar"]
    assert round(white.mean(), 2) == round(ar.mean(), 2) == 0.01 and max(white.max(),
                                                                        ar.max()) < 0.05
    assert "simulated noise reached r2 of about 0.01 on average, a few hundredths at most" in flat
    q = re.search(r"reached r2 of ([\d.]+) on average; 9 in 10 stayed below ([\d.]+), the highest "
                  r"reached ([\d.]+)\. With a correlation of 0\.3 between neighbouring frames, "
                  r"the average rose to ([\d.]+), 9 in 10 stayed below ([\d.]+) and the highest "
                  r"reached ([\d.]+)\.", flat)
    assert q, "About the numbers quotes no null simulation"
    quoted = [float(x) for x in q.groups()]
    for sim, (mean_q, q90_q, top_q) in ((white, quoted[:3]), (ar, quoted[3:])):
        assert round(sim.mean(), 3) == mean_q
        assert np.quantile(sim, 0.9) <= q90_q < np.quantile(sim, 0.9) + 0.001
        assert round(sim.max(), 3) == top_q
    assert ar.mean() > white.mean()
    assert "200 series of noise, independent from frame to frame and processed as the " \
           "concatenation processes the data" in flat
    null = ov["r2"][_roi_mask() & ~run["subject"].responding]
    null = null[np.isfinite(null)]
    z = P.mann_whitney_z(null, white)
    assert abs(z) < T._two_sided_z(1e-4), z
    print("\nprf null: white mean %.4f q90 %.4f max %.4f; AR0.3 mean %.4f q90 %.4f max %.4f; "
          "the ROI's null: n %d mean %.4f max %.4f (rank z %.2f)"
          % (white.mean(), np.quantile(white, 0.9), white.max(), ar.mean(), np.quantile(ar, 0.9),
             ar.max(), null.size, null.mean(), null.max(), z))


def test_step5_fits_against_the_truth(run, nf_subject):
    """The noise-free runs through the same processing and the analysis' own fit: the raw runs
    give the truth to 1e-3 deg (the model is the one that made them); the MotionComp runs rebuilt
    with motion compensation's saved transforms within 0.1 deg (the resampling mixes in a little
    of the neighbours); the analysis' noisy fits within z linearized SDs of the noise-free
    MotionComp fits (white noise of SD RET_NOISE before the processing -- at most that after the
    resampling --; Bonferroni over the voxels and parameters, P(any) = 1e-6); the accuracy the
    tutorial quotes."""
    subject = run["subject"]
    v = _open_analysis(run["folder"])
    try:
        a, d = view_get(v, "analysis"), view_get(v, "d", 1)
        mc_nf = R._noise_free_motion_comp(v, nf_subject, view_get(v, "groupNum", "MotionComp"))
    finally:
        close_session()
    vox_all = P.analysis_voxels(d)
    truth, has = P.truth_of(subject, vox_all)
    assert has.sum() == 72
    vox = tuple(c[has] for c in vox_all)
    truth = truth[has]
    noisy = np.asarray(d.params, float)[:3, has].T
    fit = P.AnalysisFit(a, d)
    p_raw, r2_raw = fit.fit(P.processed(nf_subject.runs, vox))
    mc_series = P.processed(mc_nf, vox)
    p_mc, r2_mc = fit.fit(mc_series)
    assert np.abs(p_raw[:, :3] - truth).max() < 1e-3 and r2_raw.min() > 1 - 1e-6
    assert np.abs(p_mc[:, :3] - truth).max() < 0.1 and r2_mc.min() > 0.99
    sigma = RET_NOISE / P.processed_means(mc_nf, vox).min(axis=1)
    sd = np.array([P.parameter_sd(fit, p_mc[i], mc_series[i], sigma[i])
                   for i in range(sigma.size)])
    z = T._two_sided_z(1e-6 / sd.size)
    ratio = np.abs(noisy - p_mc[:, :3]) / sd
    assert ratio.max() < z, (ratio.max(), z)
    centre = np.hypot(noisy[:, 0] - truth[:, 0], noisy[:, 1] - truth[:, 1])
    size = np.abs(noisy[:, 2] - truth[:, 2])
    centre_nf = np.hypot(p_mc[:, 0] - truth[:, 0], p_mc[:, 1] - truth[:, 1])
    size_nf = np.abs(p_mc[:, 2] - truth[:, 2])
    q = re.search(r"the responding voxels' fitted centres come within ([\d.]+)° of the true ones "
                  r"and their sizes within ([\d.]+)°; on the same runs without the noise they "
                  r"would come within ([\d.]+)° and ([\d.]+)°", P.flat())
    assert q
    lim = [float(x) for x in q.groups()]
    for value, limit, step in ((centre.max(), lim[0], 0.1), (size.max(), lim[1], 0.1),
                               (centre_nf.max(), lim[2], 0.01), (size_nf.max(), lim[3], 0.01)):
        assert limit - step < value <= limit, (value, limit)
    print("\nprf truth: centre %.3f size %.3f; noise-free %.4f %.4f; raw noise-free %.1e; worst "
          "ratio %.2f (z %.2f)" % (centre.max(), size.max(), centre_nf.max(), size_nf.max(),
                                   np.abs(p_raw[:, :3] - truth).max(), ratio.max(), z))


# ----------------------------------------------------------------------------------------------
# step 6
# ----------------------------------------------------------------------------------------------
def _roi_line(r2, eccentricity, width, minimum, roi):
    """pRFPlotROI's line, computed here: the ROI's voxels whose r2 passes ``minimum`` and whose
    eccentricity is at most 6 deg, a straight line through (eccentricity, width) by least squares
    weighted by r2. Returns (intercept, slope)."""
    m = roi & (np.nan_to_num(r2) > minimum) & (np.nan_to_num(eccentricity, nan=np.inf) <= 6)
    slope, intercept = np.polyfit(eccentricity[m], width[m], 1, w=np.sqrt(r2[m]))
    return intercept, slope


def test_step6_prfplot_and_the_roi_window(run):
    """pRFPlot of step 6's voxel: its title as quoted, the panels (the HRF's title), the voxel's
    truth quoted ("About the numbers"); the ROI window with r2's Min 0.1: its panels, its line
    of rfHalfWidth against eccentricity -- recomputed here from the overlays (within 6 deg,
    weighted by r2) -- as quoted; a click on a voxel outside the ROI fits it there and then (the
    prefit's lines, pRFFit's window, no pRFPlot figure), its values in the maps shown and not in
    the file."""
    from _tutorial_data import RET_SIGMA0, RET_SIGMA_SLOPE
    from mrpytools.plot.prfplot import ROI_WINDOW, prf_plot, prf_plot_roi_spec
    flat = P.flat()
    subject = run["subject"]
    v = _open_analysis(run["folder"])
    try:
        spec = prf_plot(v, 1, 1, *P.VOXEL, show=False)
        a, d, ov = view_get(v, "analysis"), view_get(v, "d", 1), _overlays(v)
        roi_spec = prf_plot_roi_spec(v, [view_get(v, "roi", 1)], d, a, ov["r2"],
                                     ov["eccentricity"], ov["polarAngle"], ov["rfHalfWidth"],
                                     P.CUTOFF, scan=1)
    finally:
        close_session()
    first, second = spec.panels[0].title.split("\n")
    q = re.search(r'"(\[\d+ \d+ \d+\] r\^2=[\d.]+ polarAngle=-?[\d.]+ eccentricity=[\d.]+ '
                  r'rfHalfWidth=[\d.]+ gaussian \[x=-?[\d.]+ y=-?[\d.]+\])" and "([\d. ]+)"', flat)
    assert q, "step 6 quotes no pRFPlot title"
    assert q.group(1) == first and q.group(2) == second.strip()
    assert first.startswith("[%d %d %d] " % P.VOXEL)
    assert spec.panels[1].tag == "rf" and spec.panels[2].title == "lag: 1.00 tau: 0.60"
    assert '("lag: 1.00 tau: 0.60")' in flat
    assert [p.tag for p in spec.panels[3:]] == [f"stim{i}" for i in range(1, 6)]
    # the pRF right side up and numbered upwards (2026-12-09): the voxel's centre, below the
    # horizontal meridian (the title's y), drawn in the lower half of the panel at the y axis'
    # value of its y (within a stimulus pixel); the stimulus panels drawn the same way
    from test_prf_gui_logic import _where_drawn
    top, y_drawn = _where_drawn(spec.panels[1])
    y_title = float(re.search(r" y=(-?[\d.]+)\]", first).group(1))
    sy = np.asarray(d.stimY, float)
    assert spec.panels[1].ydir == "normal" and y_title < 0 and top > 0.5
    assert abs(y_drawn - y_title) <= abs(sy[0, 1] - sy[0, 0])
    assert all(p.ydir == "normal" for p in spec.panels[3:])
    assert "the pRF on the stimulus' degrees, x to the right and y up as in the visual field " \
           "(the axes' numbers are the pRF's x and y)" in flat
    assert "MATLAB's pRFPlot draws the pRF and the stimulus images right side up but numbers " \
           "their y axis upside down, from −h/2 at the top to +h/2 at the bottom" in flat
    # the mouse over the time series: the rectangle and the five images follow it
    ts_panel = spec.panels[0]
    y_mid = sum(ts_panel.ylim) / 2
    moved = spec.on_move(0, 200.2, y_mid)
    assert moved is not None and [p.title for p in moved.panels[3:]] == \
        [f"t={t}" for t in range(196, 201)]
    rect = moved.panels[0].traces[0]
    assert (float(min(rect.x)), float(max(rect.x))) == (196.0, 200.0)
    truth, has = P.truth_of(subject, tuple(np.array([c - 1]) for c in P.VOXEL))
    assert has[0]
    tx, ty, ts = truth[0]
    q = re.search(r"\[10 12 9\] has the true pRF polar angle (−?[\d.]+)°, eccentricity ([\d.]+)°, "
                  r"size ([\d.]+)°", flat)
    assert q
    angle, ecc, size = (float(x.replace("−", "-")) for x in q.groups())
    assert angle == round(math.degrees(math.atan2(ty, tx)))
    assert ecc == round(math.hypot(tx, ty), 2) and size == round(ts, 2)
    assert ROI_WINDOW == "pRFPlotROI" and "pRFPlotROI" in flat
    assert [p.title for p in roi_spec.panels][:2] == ["visual rf (r2 cutoff: 0.10)",
                                                       "visual centers"]
    line = [t for t in roi_spec.panels[2].traces if t.style == "line"][0]
    intercept = float(line.y[0])
    slope = float((line.y[1] - line.y[0]) / (line.x[1] - line.x[0]))
    mine = _roi_line(ov["r2"], ov["eccentricity"], ov["rfHalfWidth"], P.CUTOFF, _roi_mask())
    assert np.allclose(mine, (intercept, slope), atol=1e-9)
    q = re.search(r"in the example it goes from ([\d.]+)° at the fixation point with a slope of "
                  r"([\d.]+)\.", flat)
    assert q and float(q.group(1)) == round(intercept, 2) and float(q.group(2)) == round(slope, 2)
    assert "The line is fitted to the voxels within 6° only, each weighted by its r2, and the " \
           "window gives no numbers for it" in flat
    assert (RET_SIGMA0, RET_SIGMA_SLOPE) == (0.5, 0.2)
    assert "estimate the truth, 0.5 + 0.2 × eccentricity" in flat
    # a click outside the ROI (a responding voxel of slice 10): fitted there and then
    from mrpytools.edit.filesave import load_analysis
    outside = (P.VOXEL[0], P.VOXEL[1], P.SLICE_ADDED)
    analysis_dir = os.path.join(run["folder"], "Concatenation", "pRFAnal")
    before = R._folder_snapshot(analysis_dir)
    with use_ui(HeadlessUI()) as hui, P.registry_kept():
        P.register_prf_plugin()
        v = _open_analysis(run["folder"])
        try:
            n = len(hui.messages)
            assert prf_plot(v, 1, 1, *outside, show=False) is None
            said = hui.messages[n:]
            r2_view = _overlays(v)["r2"][tuple(c - 1 for c in outside)]
            load_analysis(v, "pRFAnal/pRF.mat")
            r2_file = _overlays(v)["r2"][tuple(c - 1 for c in outside)]
        finally:
            close_session()
        assert any(getattr(f, "name", None) == "pRFFit_getModelResidual" for f in hui.figures)
    assert sum(m.startswith("(pRFFit) Computing prefit model response ") for m in said) == 7623
    assert np.isfinite(r2_view) and r2_view > P.CUTOFF and np.isnan(r2_file)
    assert R._folder_snapshot(analysis_dir) == before
    assert "the terminal shows its prefit lines, pRFFit's own window shows the fit (not " \
           "pRFPlot's), and the voxel's values are added to the maps shown, not to the " \
           "analysis' file" in flat


# ----------------------------------------------------------------------------------------------
# steps 7 and 8
# ----------------------------------------------------------------------------------------------
def test_step7_compare_with_coranal(run, nf_subject, capsys):
    """Step 7's script (read-only) and its output; the truth's verdict the tutorial quotes (the
    pRF eccentricities right on average, corAnal's too large by the quoted amount); corAnal's
    eccentricity bias on the runs without noise -- positive and about sigma^2 / (2 eccentricity)
    within the display, negative at its edge -- as quoted (test_tutorial_retinotopy's check), and
    the formula's example."""
    capsys.readouterr()
    ns = P.exec_read_only("retinotopy/retinotopy.mat", run["folder"])
    printed = [l for l in capsys.readouterr().out.splitlines() if l.strip()]
    assert printed == T._text_blocks(P.text(), "72 voxels in both maps")[0]
    flat = P.flat()
    subject = run["subject"]
    both = ns["both"]
    assert both.sum() == 72 and (both & subject.responding).sum() == 72
    te = subject.truth_map("eccentricity")
    prf_err = np.median(ns["prf_eccentricity"][both] - te[both])
    cor_err = np.median(ns["cor_eccentricity"][both] - te[both])
    q = re.search(r"its pRF eccentricities are right on average \(median error ([\d.]+)°\), "
                  r"corAnal's too large \(median ([\d.]+)°\)", flat)
    assert q
    assert abs(prf_err) <= float(q.group(1)) and round(cor_err, 2) == float(q.group(2))
    diff = np.median(ns["eccentricity"][both])
    assert round(-diff, 1) == 0.2 and "corAnal's eccentricities are larger, by about 0.2°" in flat
    step7 = flat.split("## Step 7", 1)[1].split("## Step 8", 1)[0]
    R._check_eccentricity_bias(nf_subject, step7)
    assert 2 ** 2 / (2 * 4) == 0.5 and "σ = 2° at 4° say, the formula gives 0.5°" in step7
    assert "The reason is geometric, not the hemodynamic delay" in step7


def test_step8_results_in_a_script(run, capsys):
    """Step 8's script (read-only: the overlays only) and its output; the voxels it keeps are the
    responding ones; the line it fits against the truth's: with X the fitted eccentricities'
    design [e, 1], the coefficients' errors are pinv(X) (dw - s0 de) exactly (dw, de the widths'
    and eccentricities' errors, s0 the true slope: the true widths are X0 b0, X - X0 = [de, 0]);
    the two lines the tutorial compares."""
    capsys.readouterr()
    ns = P.exec_read_only("np.polyfit(eccentricity[good]", run["folder"])
    printed = [l for l in capsys.readouterr().out.splitlines() if l.strip()]
    assert printed == T._text_blocks(P.text(), "128 voxels fitted")[0]
    flat = P.flat()
    subject = run["subject"]
    good = ns["good"]
    assert np.array_equal(good, subject.responding & _roi_mask())
    t_ecc, t_w = subject.truth_map("eccentricity")[good], subject.truth_map("sigma")[good]
    t_slope, t_intercept = np.polyfit(t_ecc, t_w, 1)
    assert abs(t_slope - 0.2) < 1e-9 and abs(t_intercept - 0.5) < 1e-9
    ecc, width = ns["eccentricity"][good], ns["width"][good]
    W = np.linalg.pinv(np.column_stack([ecc, np.ones(ecc.size)]))
    err = W @ ((width - t_w) - t_slope * (ecc - t_ecc))
    assert np.allclose([ns["slope"] - t_slope, ns["intercept"] - t_intercept], err, atol=1e-9)
    assert "estimate the truth, 0.5 + 0.2 × eccentricity" in flat
    # its line against pRFPlotROI's (step 6)
    intercept, slope = _roi_line(ns["r2"], ns["eccentricity"], ns["width"], P.CUTOFF, _roi_mask())
    q = re.search(r"so the two differ: ([\d.]+) \+ ([\d.]+) against ([\d.]+) \+ ([\d.]+) here",
                  flat)
    assert q and [float(x) for x in q.groups()] == [round(ns["intercept"], 2),
                                                     round(ns["slope"], 2), round(intercept, 2),
                                                     round(slope, 2)]
    assert "`np.argwhere(good)` lists the voxels where `good` is true" in flat


def test_fitted_parameters_script(run, capsys):
    """"The fitted parameters" (Going further): the script (read-only) and its output, each value
    the analysis' d holds -- the first three of its voxels with r2 >= 0.1, their x, y, width and
    run correlations --; the layout of d the tutorial describes."""
    capsys.readouterr()
    ns = P.exec_read_only("np.unravel_index(np.ravel(d.linearCoords)", run["folder"])
    printed = [l for l in capsys.readouterr().out.splitlines() if l.strip()]
    assert printed == T._text_blocks(P.text(), "parameters: x, y, rfWidth")[0]
    _a, d, ov = _analysis(run)
    vox = P.analysis_voxels(d)
    params, r = np.asarray(d.params, float), np.asarray(d.r, float)
    assert params.shape == (3, 128) and r.shape == (128, 4)
    chosen = np.flatnonzero(ov["r2"][vox] >= 0.1)[:3]
    for line, n in zip(printed[1:], chosen):
        i, j, k = (int(c[n]) + 1 for c in vox)
        assert line == ("voxel [%d %d %d]: x %.2f y %.2f width %.2f deg, runs %s"
                        % (i, j, k, *params[:, n], " ".join("%.2f" % c for c in r[n])))
    assert list(np.ravel(d.paramsInfo.paramNames)) == ["x", "y", "rfWidth"]
    assert np.array_equal(ns["x"], params[0]) and np.array_equal(ns["r"], r)
    flat = P.flat()
    assert "`d.r`, the correlation of each run with the prediction, one row per voxel" in flat
    assert "`np.flatnonzero` is `find`" in flat


# ----------------------------------------------------------------------------------------------
# the MATLAB notes and the troubleshooting claims
# ----------------------------------------------------------------------------------------------
def test_matlab_notes(run):
    """With MATLAB's rules for the junk frames (matlab=True: pRF_gaussian.m drops none) the
    gaussian's model of this concatenation is NaN in every frame -- at the voxel's own fitted
    parameters --, so its fit fails (r2 NaN), where the default's model is finite; MATLAB's
    stimulus grid (edge to edge, ``pixel_centres=False``) against the drawn pixels' centres:
    N/(N-1), the percentages quoted, the 7T figures those of docs/differences.md. (The stimulus as
    the reader draws it by default: MATLAB's own redraw of today's mglRetinotopy wedge masks, two
    semicircles, stops -- the reader's matlab=True too.)"""
    from mrpytools.analysis.prf import stimulus as S
    from mrpytools.analysis.prf.fit import pRFFit
    flat = P.flat()
    quiet = lambda *_a, **_k: None              # noqa: E731
    a, d, ov = _analysis(run)
    fit = P.AnalysisFit(a, d)
    vox = tuple(np.array([c - 1]) for c in P.VOXEL)
    open_session(run["folder"])
    try:
        v = new_view()
        series = R._series(v, 1, view_get(v, "groupNum", "Concatenation"))[vox][0]
        fp = fit.fp.copy(deep=False)
        stim_m = S.get_stim(v, 1, fp, pixel_centres=False,
                            group_num=view_get(v, "groupNum", "Concatenation"))
        stim_c = S.get_stim(v, 1, fp, pixel_centres=True,
                            group_num=view_get(v, "groupNum", "Concatenation"))
        with pytest.raises(S.StimError) as e:
            S.get_stim(v, 1, fp, matlab=True,
                       group_num=view_get(v, "groupNum", "Concatenation"))
    finally:
        close_session()
    assert str(e.value) == "Operator '+' is not supported for operands of type 'cell'."
    assert "also today's wedge masks, on which MATLAB's redraw stops" in flat
    k = [i for i, t in enumerate(zip(*(c.tolist() for c in P.analysis_voxels(d))))
         if t == tuple(int(c[0]) for c in vox)][0]
    params = np.asarray(d.params, float)[:, k]
    models = {}
    for matlab in (False, True):
        first = pRFFit(None, 1, [], [], [], stim=fit.op, concatInfo=d.concatInfo,
                       concatInfoIsOwn=True, fitTypeParams=fit.fp, returnPrefit=True,
                       framePeriod=1.5, junkFrames=0.0, matlab=matlab, disp=quiet, warn=quiet)
        m = pRFFit(None, 1, 1.0, 1.0, 1.0, stim=fit.op, concatInfo=first.concatInfo,
                   fitTypeParams=fit.fp, getModelResponse=1, params=params.reshape(1, -1),
                   tSeries=series, framePeriod=1.5, junkFrames=0.0, paramsInfo=first.paramsInfo,
                   matlab=matlab, disp=quiet, warn=quiet)
        models[matlab] = np.ravel(m.modelResponse)
    assert np.isnan(models[True]).all() and np.isfinite(models[False]).all()
    assert "on this concatenation its prediction is NaN and every fit fails (r2 NaN)" in flat
    for sm, sc in zip(stim_m, stim_c):
        X, Y, Xc, Yc = (np.asarray(q, float) for q in (sm.x, sm.y, sc.x, sc.y))
        assert np.ptp(X) / np.ptp(Xc) == pytest.approx(80 / 79, rel=1e-9)
        assert np.ptp(Y) / np.ptp(Yc) == pytest.approx(60 / 59, rel=1e-9)
    assert "80/79 (1.3 %) in x and 60/59 (1.7 %) in y" in flat
    assert round(100 * (80 / 79 - 1), 1) == 1.3 and round(100 * (60 / 59 - 1), 1) == 1.7
    diffs = T._read(os.path.join(T.REPO, "docs", "differences.md"))
    assert "= 1.0080 in x" in diffs and "= 1.0197 in y" in diffs
    assert "0.8 % in x and 2.0 % in y" in flat


def test_troubleshooting_claims(run, headless_ui):
    """prefitOnly's r2 (by default the fit's at the prefit's point: on the responding voxels close
    to the full fit's, never above it, the ranges quoted; the voxels without a response at most
    the value quoted) and MATLAB's (``matlab=True``: the prefit's correlation times
    sum((t - mean)^2) / sum(t^2), some ten thousand times smaller, the range quoted); a run whose
    frames do not pair with its stimfile: the warning quoted and its model NaN in every frame; a
    stimfile of another experiment, a missing analysis, one of tutorial 6's averages (a reversed
    run), an empty restriction and none (every voxel of the scan): the messages quoted; the
    read-only refusal's text."""
    from mrpytools.analysis.prf import driver as D
    from mrpytools.analysis.prf import stimulus as S
    from mrpytools.analysis.prf.fit import pRFFit
    from mrpytools.analysis.prf.stimulus import StimError
    from mrpytools.edit.filesave import load_analysis
    from mrpytools.roi.ops import new_roi
    flat = P.flat()
    quiet = lambda *_a, **_k: None              # noqa: E731
    a, d, ov = _analysis(run)
    vox_all = P.analysis_voxels(d)
    _truth, has = P.truth_of(run["subject"], vox_all)
    series = _concatenation(run, vox_all)
    full = ov["r2"][vox_all]
    _p, pre = P.AnalysisFit(a, d, settings={"prefitOnly": 1.0}).fit(series)
    assert np.all(pre <= full + 1e-9)                      # (nelder-mead starts there)
    assert 1 < np.median(full[has] / pre[has]) < 1.02
    q = re.search(r"Its r2 is the fit's r2 at the prefit's pRF, close to the full fit's and never "
                  r"above it: ([\d.]+) to ([\d.]+) on the example's responding voxels, against "
                  r"([\d.]+) to ([\d.]+), and at most ([\d.]+) for those without a response", flat)
    assert q
    lo, hi, flo, fhi, top = (float(x) for x in q.groups())
    assert (lo, hi) == (round(pre[has].min(), 3), round(pre[has].max(), 3))
    assert (flo, fhi) == (round(full[has].min(), 3), round(full[has].max(), 3))
    assert np.nanmax(pre[~has]) <= top < np.nanmax(pre[~has]) + 0.001
    _p, mat = P.AnalysisFit(a, d, settings={"prefitOnly": 1.0}, matlab=True).fit(series[has])
    s = series[has]
    factor = np.sum((s - s.mean(axis=1, keepdims=True)) ** 2, axis=1) / np.sum(s ** 2, axis=1)
    assert np.allclose(mat, pre[has] * factor, rtol=1e-5)
    assert 3e3 < np.median(full[has] / mat) < 3e4
    q = re.search(r"MATLAB's prefitOnly r2 on a concatenation is some ten thousand times smaller "
                  r"\(([\d.]+)e-5 to ([\d.]+)e-5 on the example's responding voxels", flat)
    assert q and (float(q.group(1)), float(q.group(2))) == (round(mat.min() * 1e5, 1),
                                                           round(mat.max() * 1e5, 1))
    # a run whose frames do not pair with its stimfile (frames left out at each run's end): the
    # warning quoted, as pRFFit's first call gives it, and the model NaN in every frame
    ci = d.concatInfo.copy(deep=False)
    n = 150
    ci.runTransition = np.array([[1.0 + k * n, (k + 1.0) * n] for k in range(4)])
    ci.whichScan = np.repeat(np.arange(1.0, 5.0), n).reshape(1, -1)
    ci.whichVolume = np.tile(np.arange(1.0, n + 1), 4).reshape(1, -1)
    ci.hipassfilter = np.array([[T._hipass(n, 1.5, 0.01) for _ in range(4)]], dtype=object)
    warned = []
    fit = P.AnalysisFit(a, d)
    fp = fit.fp.copy(deep=False)
    fp.quickPrefit = 1.0
    first = pRFFit(None, 1, [], [], [], stim=fit.op, concatInfo=ci, concatInfoIsOwn=True,
                   fitTypeParams=fp, returnPrefit=True, framePeriod=1.5, junkFrames=0.0,
                   disp=quiet, warn=warned.append)
    assert first is not None and warned[0] == ("(pRFFit) Data length of 150 for scan 1 "
                                               "(concatNum:1) does not match stimfile length 168 "
                                               "less its 8 junk frames")
    assert warned[1].startswith("(pRFFit) Data length of 300 for scan 1 (concatNum:2)")
    assert np.isnan(np.asarray(first.prefit.modelResponse, float)).all()
    m = pRFFit(None, 1, 1.0, 1.0, 1.0, stim=fit.op, concatInfo=first.concatInfo,
               fitTypeParams=fp, getModelResponse=1, params=np.asarray(d.params)[:, :1].T,
               tSeries=np.ones((4 * n, 1)), framePeriod=1.5, junkFrames=0.0,
               paramsInfo=first.paramsInfo, disp=quiet, warn=quiet)
    assert np.isnan(np.ravel(m.modelResponse)).all()
    images = list(np.ravel(d.stim)) if isinstance(d.stim, np.ndarray) else list(d.stim)
    assert float(np.ravel(images[0].t)[0]) > 0          # (the first image comes after t = 0)
    assert "That run's model is then resampled from the time 0, before the stimulus' first " \
           "image, so it is NaN, and the filtering spreads the NaN over the run: every voxel's " \
           "r2 is NaN" in flat
    assert 'the "data length" printed is where the run ends in the concatenation' in flat
    # a stimfile of another experiment
    stimfile = os.path.join(run["folder"], "Etc", "261204_stim01.mat")
    s_other = S.getStimfile(stimfile, disp=quiet)
    S._task_phase(s_other.task, 2)["taskFilename"] = "localizer.m"
    said = []
    tf, _s, _task = S.checkStimfile(s_other, disp=said.append)
    assert not tf and said[-1] == ("(pRFGetStimImageFromStimfile:checkStimfile) The stimfile "
                                   "does not appear to have been created by mglRetinotopy")
    open_session(run["folder"])
    try:
        v = new_view()
        # a script loading an analysis the group does not hold
        view_set(v, "curGroup", "Averages")
        load_analysis(v, "pRFAnal/pRF.mat")
        assert re.fullmatch(r"Analysis .*/Averages/pRFAnal/pRF\.mat not found\.",
                            headless_ui.warnings[-1])
        p = D.pRF(v, justGetParams=1, defaultParams=1, scanList=[1])
        p.pRFFit.verbose = 0
        with pytest.raises(StimError) as e:
            D.prepare_prf(v, p, save=False)
        assert str(e.value) == ("(pRFFit) Component scan Averages:1 has a shiftList that is "
                                "non-zero (0 -4). pRFFit does not handle non-zero shifts in "
                                "averages.")
        view_set(v, "curGroup", "Concatenation")
        assert new_roi(v, name="empty", xform=view_get(v, "scanSform", 1),
                       voxel_size=view_get(v, "scanVoxelSize", 1)) is not None
        p = D.pRF(v, justGetParams=1, defaultParams=1, scanList=[1])
        p.pRFFit.verbose = 0
        p.restrict = "ROI: empty"
        said = []
        assert D.prepare_prf(v, p, save=False, disp=said.append) is None
        assert said[-1] == "(pRF) No voxels to analyze with current restriction"
        # restrict None: every voxel of the scan
        p.restrict = "None"
        job = D.prepare_prf(v, p, save=False, disp=quiet)
        assert sum(sj.x.size for sj in job.scans) == int(np.prod(RET_EPI_SHAPE))
    finally:
        close_session()
    assert 104 * 104 * 72 == 778752 and "all 778752 of the example's 104 × 104 × 72" in flat
    assert '**"(pRF) No voxels to analyze with current restriction"**' in P.text()
    assert D.READ_ONLY_MESSAGE.startswith("pRF analysis (v2): not run -- the session is open "
                                          "read-only")
    # a concatenation whose runs are not one each linked: the message's start as quoted
    from mrpytools.analysis.stimvol import stimfile_runs_message
    text = stimfile_runs_message(["261204_stim01.mat"], 4, prefix="(pRFFit)", kind="images")
    assert text.startswith("(pRFFit) This scan is a concatenation of 4 runs, but ")
    assert 'a message beginning "(pRFFit) This scan is a concatenation of 4 runs, but ..."' in flat


def test_what_the_tutorial_names(tmp_path, monkeypatch, headless_ui):
    """Titles, labels and figures the generic test (tests/test_tutorials.py) cannot see: the
    plugin dialog's title and the plugin's name -- ticked there, it is saved in the preference and
    loaded at the window's start (Analysis > pRF Analysis (v2), after Correlation Analysis) --;
    the concatenation's dialog and list titles; the stand-in's figures "About the numbers"
    quotes; the half width at half maximum; the agreement of the drawn images with MATLAB's saved
    ones; the number of Python blocks."""
    from _tutorial_data import (RET_BLOCKS, RET_ECCENTRICITIES, RET_FRAMES, RET_SIGMA0,
                                RET_SIGMA_SLOPE, RET_TR)
    from mrpytools.analysis import concat
    from mrpytools.analysis.prf.stimulus import SAVED_IMAGE_AGREEMENT
    from mrpytools.core import prefs
    from mrpytools.edit import plugins as EP
    from mrpytools.plugins import registry
    from mrpytools.plugins.registry import available_plugins
    flat = P.flat()
    assert EP.DIALOG_TITLE == "Choose plugins you wish to install" and \
        f'"{EP.DIALOG_TITLE}"' in flat
    assert "pRFv2" in available_plugins() and "tick **pRFv2**" in flat
    # ticking it: saved in the preferences file (the test's own), a restart asked for; at the next
    # start the plugin's menu item is there, after Correlation Analysis
    monkeypatch.setenv("MRPY_MRDEFAULTS", str(tmp_path / "mrDefaults.mat"))
    prefs.reload_prefs()
    dialogs = P.Dialogs(headless_ui, [(EP.DIALOG_TITLE, {"pRFv2": 1})])
    assert "pRFv2" in EP.select_plugins()
    dialogs.done()
    assert headless_ui.warnings[-1] == EP.RESTART_MESSAGE
    prefs.reload_prefs()
    assert "pRFv2" in EP.selected_plugins() and "pRFv2" in EP.plugins_to_load()
    P.register_prf_plugin()
    entry = registry.entry_by_label("pRF Analysis (v2)")
    assert entry is not None and entry.after == "/Analysis/Correlation Analysis"
    assert "**pRF Analysis (v2)** after Correlation Analysis" in flat
    # the concatenation's dialog and list (tutorial 4 describes them)
    assert concat.DIALOG_TITLE == "Set parameters" and 'Its dialog, "Set parameters", is' in flat
    assert '"Select Scans"' in flat and any("Select Scans" in c for c in T._string_constants())
    # the stand-in "About the numbers" describes
    assert RET_EPI_SHAPE == (28, 24, 18) and "28 × 24 × 18 voxels of 3 mm" in flat
    sizes = {tuple(s.stop - s.start for s in b) for b in RET_BLOCKS.values()}
    assert sizes == {(6, 6, 4)} and "two blocks of 6 × 6 × 4 voxels" in flat
    assert round(min(RET_ECCENTRICITIES), 1) == 1.5 and round(max(RET_ECCENTRICITIES), 1) == 8.1
    assert "between 1.5° and 8.1° from the fixation point, of size 0.5° + 0.2 × eccentricity" \
        in flat and (RET_SIGMA0, RET_SIGMA_SLOPE) == (0.5, 0.2)
    assert (RET_FRAMES, RET_TR, RET_JUNK) == (168, 1.5, 8)
    assert "Each run has 168 frames of 1.5 s, the first 8 of them junk frames" in flat
    # the half width at half maximum of a Gaussian of SD sigma
    assert round(math.sqrt(2 * math.log(2)), 2) == 1.18 and "half maximum is 1.18 σ" in flat
    # the drawn images against MATLAB's saved ones (the 7T stimfiles)
    pixels = {name: 192 * 108 * (168 if int(name[-2:]) <= 7 else 143)
              for name in SAVED_IMAGE_AGREEMENT}
    agree = [100 * (1 - n / pixels[name]) for name, n in SAVED_IMAGE_AGREEMENT.items()]
    assert round(min(agree), 2) == 99.96 and round(max(agree), 2) == 99.99
    assert "99.96 to 99.99 % of the pixels equal the 7T images MATLAB saved" in flat
    assert len([b for b in T._blocks(P.text()) if b[0] == "python"]) == 6


# ----------------------------------------------------------------------------------------------
# step 4 again (last: it saves the analysis again, merged)
# ----------------------------------------------------------------------------------------------
def test_step4_running_again(run, headless_ui):
    """Step 4 run again with the same saveName, the analysis shown: 'Continue existing
    analysis?' (left unticked), 'Set pRF parameters', 'Choose scans', the fit, then the save's
    question 'pRF.mat already exists' -- Merge preselected, Rename, Overwrite --, answered Merge:
    the new fits of the same voxels and settings take the old ones' place (the same numbers)."""
    from mrpytools.analysis.prf import gui as G
    from mrpytools.analysis.prf.driver import pRF
    from mrpytools.edit.filesave import SAVE_METHODS
    flat = P.flat()
    _a0, d0, _ov0 = _analysis(run)
    with P.registry_kept():
        P.register_prf_plugin()
        v = _open_analysis(run["folder"])
        try:
            dialogs = P.Dialogs(headless_ui, [(G.CONTINUE_TITLE, {}),
                                              (G.DIALOG_TITLE, {"numWorkers": float(WORKERS),
                                                                "verbose": 0.0}),
                                              ("pRF.mat already exists", {"saveMethod": "Merge"})],
                                [("Choose scans", [1])])
            n = len(headless_ui.messages)
            assert pRF(v) is not None
            dialogs.done()
        finally:
            close_session()
    titles = [t for t, _ in dialogs.seen]
    assert titles == [G.CONTINUE_TITLE, G.DIALOG_TITLE, "pRF.mat already exists"]
    (row,) = dialogs.seen[2][1]
    assert row[0] == "saveMethod" and list(row[1]) == list(SAVE_METHODS) == \
        ["Merge", "Rename", "Overwrite"]
    said = [m.strip("\n") for m in headless_ui.messages[n:]]
    assert "(saveAnalysis) Merging with old analysis" in said
    _a, d, _ov = _analysis(run)
    assert np.array_equal(np.asarray(d.params, float), np.asarray(d0.params, float))
    assert np.array_equal(np.ravel(d.linearCoords), np.ravel(d0.linearCoords))
    assert 'a dialog "pRF.mat already exists" offers Merge (preselected), Rename or Overwrite' \
        in flat
    assert "Whenever the group shows an analysis (any analysis, not only a pRF one: MATLAB's " \
           "rule)" in flat
