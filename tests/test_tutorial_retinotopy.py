"""docs/tutorials/06_retinotopy.md (retinotopy with corAnal) against the code it describes.

* The session of tutorials 1-3 with retinotopic responses (tests/_tutorial_data.py
  RetinotopySubject: tutorials 1-3's head and session position, four runs of mglDoRetinotopy's
  defaults on a slab through the back of the head, mglRetinotopy's stimfiles, two blocks of voxels
  with known population receptive fields), reached the fastest faithful way: the files as
  dcm2niix and tutorial 1's copies leave them (the first run's stimfile in Etc), tutorial 1's
  script (mr_init), tutorial 2's script (motion compensation), tutorial 3's two scripts (the
  alignment and its export) with the canonical volume where tutorial 3 says. tests/test_tutorials.py
  runs tutorials 1-3's commands themselves on the subject's motion runs.
* Then tutorial 6 as a reader runs it: its shell lines (the other stimfiles copied), the stimfiles'
  check with its output, the script of steps 1, 3 and 4, step 2's script (read-only: it writes
  nothing) with its output, the window's steps through their Qt-free code (the overlays co, amp, ph;
  the threshold on co clipping ph with Clip across overlays; corAnalPlot for the voxel it quotes),
  step 7's script, its output and the analysis it saves.
* Each stage exactly against transcriptions of the MATLAB sources applied to the stored inputs:
  averageTSeries (junk frames dropped, circshift, flipdim, mean) and computeCoranal
  (percentTSeries with removeBaseline, the FFT, co, amp, ph). Against the truth: motion
  compensation's resampling is linear, so its series are the noise-free runs resampled with its
  saved transforms plus the resampled noise -- the noise-free series are rebuilt so, averaged and
  analysed by the transcriptions; the noisy amplitudes and phases lie within bounds derived from
  the noise (white, SD RET_NOISE, never more after the resampling); voxels without a response
  against corAnal's null distribution for white noise, simulated with the transcription (and, where
  their noise-free signal is negligible, a Poisson bound on how many pass the threshold); the polar
  angles and eccentricities of step 7 against the pRF truth (noise-free: exact transcription;
  noisy: the phase bounds carried through).
* Step 2's claims for every shift from -8 to 7: the noise-free amp largest at the tutorial's shift
  in every responding voxel, co not; the amplitude law cos(pi D / 8) and step 7's angles unbiased
  for the assumed delay, on the plain DFT of the noise-free series (which a circular shift and a
  reversal transform exactly), within bounds derived from the two runs' difference; the MATLAB
  note's shifts of every scan (+2, -2) as the circular shifts they are.
* What it names: corAnal's table and Average Time Series' controls (titles, rows, labels, defaults)
  tied to the code, and the dialogs' settings as the tutorial gives them equal the script's; the
  stimfiles parse with the port's pRF reader, which draws mglRetinotopy's stimulus from them; every
  number the tutorial quotes is recomputed, the HRF models' delays and corAnal's null probabilities
  (white and AR(1) noise) by computation or simulation.
* The stimulus timing the tutorial derives everything from: with the user's real 7T
  mglRetinotopy stimfiles at hand (conftest's prf_session_dir), the stimulus the port's pRF reader
  draws from them, and MATLAB's own drawing saved in them, is volume by volume the one it draws
  from the stand-in's stimfiles (skipped without that session; nothing is written there).
"""

import io
import math
import os
import re
import shutil
from contextlib import redirect_stdout

import numpy as np
import pytest

import test_tutorials as T
from _tutorial_data import (RET_BLOCKS, RET_CYCLES, RET_EPI_SHAPE, RET_FRAMES, RET_JUNK, RET_NOISE,
                            RET_RUNS, RET_STEPS, RET_STIMFILES, RET_TR, RET_UNIFORM,
                            RetinotopySubject, retinotopy_image_size, retinotopy_mask_sequence,
                            retinotopy_stimulus, write_retinotopy_stimfile)
from mrpytools import cli
from mrpytools.core import mlr as mlr_module
from mrpytools.core.mlr import close_session, mlr, open_session
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.io import matfile

RETINOTOPY = os.path.join(T.TUTORIALS, "06_retinotopy.md")
HOME = "~/data/s012320261204"
SRC = T.SRC
N_KEPT = RET_FRAMES - RET_JUNK                        # 160 frames analysed
SHIFT = -4                                            # the tutorial's shift of the reversed runs
#: the voxel step 6 clicks (MATLAB's 1-based scan coordinates): left block, 4th column, 3rd row
VOXEL = (10, 12, 9)
#: the shifts step 2's checks run through
SHIFTS = list(range(-8, 8))
#: the volume at which mglRetinotopy's whole cycles begin (its second trial), and the lead
FIRST_CYCLE_VOLUME = 8
LEAD = RET_JUNK + 1 - FIRST_CYCLE_VOLUME

#: (the fixture of tests/test_tutorials.py: a scratch HOME, '~' in the tutorial)
scratch_home = T.scratch_home


@pytest.fixture(autouse=True)
def _mlr_reset_afterwards():
    """The session and views a test left open -- also when it failed half-way -- go with it."""
    yield
    mlr.reset()


def _text():
    return T._read(RETINOTOPY)


def _block(marker):
    return T._python_block(RETINOTOPY, marker)


def _numbers(text):
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", text.replace("−", "-"))]


def _section(flat, start, end):
    return flat.split(start, 1)[1].split(end, 1)[0]


# ----------------------------------------------------------------------------------------------
# transcriptions of the MATLAB sources (independent of the port)
# ----------------------------------------------------------------------------------------------
def _remove_baseline(x, period):
    """removeBaseline.m for time x series (time first): the baseline is the series padded with
    the mean of its first / last ``period`` frames, convolved twice ('full') with a boxcar of
    ``period``, cut back (start = floor(addPts/2) + 1); the series minus it."""
    x = np.asarray(x, float)
    n = x.shape[0]
    pad = np.concatenate([np.repeat(x[:period].mean(axis=0, keepdims=True), period, axis=0), x,
                          np.repeat(x[n - period:].mean(axis=0, keepdims=True), period, axis=0)])
    kernel = np.ones(period) / period
    b = pad
    for _ in range(2):
        b = np.apply_along_axis(lambda c: np.convolve(c, kernel), 0, b)
    add = 2 * (period - 1)
    start = add // 2                                  # (0-based: floor(addPts/2) + 1 - 1)
    b = b[start:start + pad.shape[0]]
    return x - b[period:period + n]


def _coranal(x, ncycles):
    """computeCoranal.m with corAnal's defaults (detrend 'Highpass', spatialnorm 'Divide by
    mean', 'Sine') for time x voxels: percentTSeries (divide by the mean, removeBaseline with
    round(n/ncycles), subtract the mean, x100), the FFT's first 1+fix(n/2) rows, ampFT = 2|ft|/n,
    co = ampFT(ncycles+1) / sqrt(sum ampFT^2), ph = -pi/2 - angle(ft(ncycles+1)) wrapped to
    [0, 2 pi). Returns co, amp, ph."""
    x = np.asarray(x, float)
    n = x.shape[0]
    pt = x / x.mean(axis=0)
    pt = _remove_baseline(pt, int(math.floor(n / ncycles + 0.5)))
    pt = 100 * (pt - pt.mean(axis=0))
    ft = np.fft.fft(pt, axis=0)[:1 + n // 2]
    amp_ft = 2 * np.abs(ft) / n
    amp = amp_ft[ncycles]
    co = amp / np.sqrt((amp_ft ** 2).sum(axis=0))
    ph = -np.pi / 2 - np.angle(ft[ncycles])
    return co, amp, np.where(ph < 0, ph + 2 * np.pi, ph)


def _average(series, shifts, reverses, junk):
    """averageTSeries.m's arithmetic for series of (..., frames): each run's junk frames
    dropped, circshift by its shift, flipdim if reversed, then the mean (no resampling: the
    MotionComp runs share the base scan's position). Where some runs have no data (NaN, at the
    edges motion compensation resampled from outside the volume) the mean of the others, NaN where
    none has: the port's documented fix (docs/differences.md, "Fixed on purpose": MATLAB's nansum
    divided by all the runs); where every run has data, MATLAB's arithmetic."""
    total, count = 0, 0
    for x, s, r in zip(series, shifts, reverses):
        x = np.roll(np.asarray(x, float)[..., junk:], int(s), axis=-1)
        x = x[..., ::-1] if r else x
        total = total + np.where(np.isnan(x), 0, x)
        count = count + ~np.isnan(x)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, total / count, np.nan)


def _wrap(a):
    """Angles (radians) into (-pi, pi]."""
    return np.angle(np.exp(1j * np.asarray(a, float)))


def _two_sided_z(p):
    return T._two_sided_z(p)


def _fundamental(x):
    """The component of 10 cycles per run of series x (..., frames) in percent of each series'
    mean, as corAnal's amp and (sine) ph would give it without its detrending: the plain DFT,
    which a circular shift and a reversal of whole cycles transform exactly (removeBaseline's
    padding of the runs' ends does not). Returns (amplitude, phase in [0, 2 pi), complex)."""
    x = np.asarray(x, float)
    n = x.shape[-1]
    c = 2 * np.fft.fft(100 * x / x.mean(axis=-1, keepdims=True), axis=-1)[..., RET_CYCLES] / n
    return np.abs(c), (-np.pi / 2 - np.angle(c)) % (2 * np.pi), c


def _poisson_upper(lam, p):
    """The smallest k with P(X > k) < p for X ~ Poisson(lam)."""
    k, term = 0, math.exp(-lam)
    cdf = term
    while 1 - cdf >= p:
        k += 1
        term *= lam / k
        cdf += term
    return k


def _folder_snapshot(root):
    """Every file and folder under ``root``: path -> (size, mtime_ns)."""
    out = {}
    for dirpath, dirnames, filenames in os.walk(root):
        for name in dirnames + filenames:
            st = os.lstat(os.path.join(dirpath, name))
            out[os.path.join(dirpath, name)] = (st.st_size, st.st_mtime_ns)
    return out


# ----------------------------------------------------------------------------------------------
# the session: tutorials 1-3's end state, then tutorial 6's steps
# ----------------------------------------------------------------------------------------------
def _session(scratch_home):
    """Tutorials 1-3 on the retinotopy subject (the module docstring). Returns (subject, home)."""
    subject = RetinotopySubject()
    home = os.path.expanduser(HOME)
    subject.write_stimfiles(os.path.expanduser("~/stimfiles"))
    # tutorial 1: the folders and the copies of its step 1 (dcm2niix's output renamed, the first
    # run's stimfile), then its script
    for sub in ("Raw/TSeries", "Anatomy", "Etc"):
        os.makedirs(os.path.join(home, sub))
    subject.write_scans(os.path.join(home, "Raw", "TSeries"),
                        [f"run0{k}.nii" for k in range(1, 5)], os.path.join("..", "..", "Anatomy",
                                                                             "anat_t1.nii"))
    shutil.copyfile(os.path.expanduser("~/stimfiles/261204_stim01.mat"),
                    os.path.join(home, "Etc", "261204_stim01.mat"))
    T._exec_block(T.NEW_SESSION, T._python_block(T.NEW_SESSION, "mr_init"))
    # tutorial 2's script, then tutorial 3's two with the canonical volume where it says
    T._exec_block(T.MOTION, T._python_block(T.MOTION, "motion_comp"))
    subject.write_volume(os.path.expanduser("~/data/freesurfer/s0123/surfRelax/s0123_mprage_pp.img"))
    T._exec_block(T.ALIGNMENT, T._python_block(T.ALIGNMENT, "compute_alignment"))
    T._exec_block(T.ALIGNMENT, T._python_block(T.ALIGNMENT, "export_mrloadret4"))
    return subject, home


def _series(v, scan, group):
    """A scan's whole time series (x, y, z, frames), double."""
    from mrpytools.io.tseries import load_tseries
    return np.asarray(load_tseries(v, scan, None, None, None, None, "double", group), float)


def _noise_free_motion_comp(v, subject_nf, group):
    """The MotionComp runs without noise: each noise-free raw frame resampled as motionComp
    resampled it -- warp_affine3(frame, transform, NaN, 0, 'linear') with the transform saved
    beside the run (motionComp.m: warpAffine3 of every frame with its estimate)."""
    from mrpytools.analysis.registration import warp_affine3
    out = []
    for s in range(1, 5):
        side = matfile.loadmat(os.path.join(view_get(v, "tseriesdir", group), os.path.splitext(
            view_get(v, "tseriesFile", s, group))[0] + ".mat"))
        W = [np.asarray(x, float) for x in np.ravel(side["transforms"])]
        raw = np.asarray(subject_nf.runs[s - 1], float)
        out.append(np.stack([warp_affine3(raw[..., f], W[f], np.nan, 0, "linear")
                             for f in range(raw.shape[3])], axis=3))
    return out


def _null_far(subject):
    """Voxels without a response whose neighbours (3 x 3 x 3) have none either, inside the
    uniform region (baseline 120 around them): their series are the baseline plus the resampled
    noise, whatever motion compensation's sub-voxel moves."""
    return _uniform_inside() & ~_near(subject.responding)


def _near(mask):
    """``mask`` and its neighbours (3 x 3 x 3)."""
    near = np.zeros(mask.shape, bool)
    i, j, k = np.nonzero(mask)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            for dk in (-1, 0, 1):
                near[np.clip(i + di, 0, near.shape[0] - 1), np.clip(j + dj, 0, near.shape[1] - 1),
                     np.clip(k + dk, 0, near.shape[2] - 1)] = True
    return near


def _uniform_inside():
    """The uniform region (intensity 120) without its border voxels."""
    uniform = np.zeros(RET_EPI_SHAPE, bool)
    uniform[tuple(slice(s.start + 1, s.stop - 1) for s in RET_UNIFORM)] = True
    return uniform


def _white_noise_co(n_voxels, seed):
    """corAnal's co (the transcription) of white-noise series around a baseline of 120."""
    rng = np.random.default_rng(seed)
    return _coranal(120 + rng.normal(size=(N_KEPT, n_voxels)), RET_CYCLES)[0]


def _ar1_co(rho, n_voxels, seed):
    """corAnal's co (the transcription) of AR(1) noise -- each frame rho times the one before
    plus white noise, started in its stationary state -- around a baseline of 120."""
    rng = np.random.default_rng(seed)
    e = rng.normal(size=(N_KEPT, n_voxels))
    x = np.empty_like(e)
    x[0] = e[0] / math.sqrt(1 - rho ** 2)
    for t in range(1, N_KEPT):
        x[t] = rho * x[t - 1] + e[t]
    return _coranal(120 + x, RET_CYCLES)[0]


def _eccentricity_bias(subject):
    """Step 7's eccentricities of ``subject``'s runs as they are (RetinotopySubject(noise=0):
    without noise and without motion) against the truth: the rings' runs averaged as step 3
    averages them (the contracting run reversed and shifted by SHIFT: the transcription of
    averageTSeries), corAnal's phase (the transcription of computeCoranal) and step 7's
    conversion into eccentricity. Returns (eccentricity - truth, true eccentricity, true sigma)
    at the subject's voxels."""
    vox = tuple(subject.voxels.T)
    avg = _average([subject.runs[2], subject.runs[3]], [0, SHIFT], [0, 1], RET_JUNK)
    ph = _coranal(avg[vox].T, RET_CYCLES)[2]
    stim = retinotopy_stimulus("rings", 1, *retinotopy_image_size())
    centre = np.ravel(stim.ringRadiusMax) - stim.ringSize / 2
    frames = np.arange(15)
    frame = ((ph + np.pi / 2) / (np.pi / 8) - (2 - SHIFT) / 2) % 16
    ecc = np.interp(frame, frames, centre[frames + 1], right=np.nan)
    truth = subject.truth_map("eccentricity")[vox]
    return ecc - truth, truth, subject.truth_map("sigma")[vox]


def _check_eccentricity_bias(subject, flat):
    """The ring's geometric bias the tutorials quote (06 step 7, 07 step 7), on ``subject``'s
    runs without noise: corAnal's eccentricities too large by about sigma^2 / (2 eccentricity)
    -- a thin ring's response peaks where sqrt(r) exp(-(r - e)^2 / (2 sigma^2)) does (its
    circumference r times the 1/sqrt(r) of a Gaussian's angular extent), r - e = sigma^2 / (2 r)
    --, here 0.8 to 1 times it at 1.5 to 5.8 degrees (a ring 4.3 degrees wide, the phase of the
    response's fundamental); too small at 8.1 degrees, where the pRF reaches beyond the display's
    stimulated disc. The quoted range and median."""
    bias, ecc, sigma = _eccentricity_bias(subject)
    rows = sorted(set(np.round(ecc, 6).tolist()))
    medians = {e: float(np.median(bias[np.isclose(ecc, e)])) for e in rows}
    inner = [e for e in rows if e <= 5.8]
    assert len(inner) == 5 and all(medians[e] > 0 for e in inner)
    for e in inner:
        s = float(np.median(sigma[np.isclose(ecc, e)]))
        assert 0.8 <= medians[e] / (s ** 2 / (2 * e)) <= 1.0, (e, medians[e])
    stim = retinotopy_stimulus("rings", 1, *retinotopy_image_size())
    outer = max(rows)
    s_outer = float(np.median(sigma[np.isclose(ecc, outer)]))
    assert medians[outer] < 0 and outer + 2 * s_outer > float(stim.maxRadius)
    q = re.search(r"eccentricities (?:are|come out) ([\d.]+)° to ([\d.]+)° too large from "
                  r"([\d.]+)° to ([\d.]+)° \(the median over the (?:288 )?responding voxels: "
                  r"([\d.]+)°\), and too small near the edge of the display", flat)
    assert q, "no eccentricity bias quoted"
    lo, hi, e_lo, e_hi, med = (float(x) for x in q.groups())
    assert lo == round(min(medians[e] for e in inner), 2)
    assert hi == round(max(medians[e] for e in inner), 2)
    assert (e_lo, e_hi) == (round(min(inner), 1), round(max(inner), 1))
    assert med == round(float(np.median(bias)), 2) and bias.size == 288
    assert "by about σ²/(2 × eccentricity)" in flat
    return medians


# ----------------------------------------------------------------------------------------------
# the end-to-end test
# ----------------------------------------------------------------------------------------------
def test_retinotopy_end_to_end_on_synthetic_data(scratch_home, capsys, caplog, headless_ui):
    """Tutorial 6 on the session of tutorials 1-3 with known pRFs (the module docstring)."""
    import logging

    from mrpytools.edit.baseanatomy import use_current_scan
    from mrpytools.edit.filesave import load_analysis
    from mrpytools.gui import logic as L
    from mrpytools.plot.interrogators import cor_anal_plot
    from mrpytools.render.display import refresh_display

    text = _text()
    flat = T._flat_prose(text)
    assert len([b for b in T._blocks(text) if b[0] == "python"]) == 4
    subject, home = _session(scratch_home)
    nf = RetinotopySubject(noise=0.0)
    vox = tuple(subject.voxels.T)
    n_resp = subject.voxels.shape[0]
    step = np.pi / 8
    capsys.readouterr()
    caplog.set_level(logging.INFO, logger="mrpytools")

    # ---- before you start: the copies of the other stimfiles (the mrpytools lines need Qt)
    ran = T._run_shell(text, scratch_home, None)
    assert [l.split()[0] for l in ran] == ["cp"] * 3
    assert sorted(os.listdir(os.path.join(home, "Etc"))) == [s[0] for s in RET_STIMFILES]

    # ---- the stimfiles' check and its output (the runs, their volumes, the cycles' start)
    capsys.readouterr()
    T._exec_block(RETINOTOPY, _block("get_task_parameters"))
    printed = [l for l in capsys.readouterr().out.splitlines() if l.strip()]
    assert printed == T._text_blocks(text, "261204_stim01.mat:")[0]
    assert printed == [f"{name}: {kind}, direction {d:+d}, {RET_FRAMES} volumes, cycles from "
                       f"volume {FIRST_CYCLE_VOLUME}"
                       for (name, _, _), (kind, d, _) in zip(RET_STIMFILES, RET_RUNS)]
    assert LEAD == 1 and "the lead is J + 1 - c steps: 1 here" in flat

    # ---- steps 1, 3 and 4 by the script (the dialogs give the same settings: the test below)
    caplog.clear()
    T._exec_block(RETINOTOPY, _block("average_tseries"))
    for group in ("MotionComp", "Averages"):
        assert f"Saving {os.path.join(home, group, 'corAnal', 'corAnal.mat')}...done" in caplog.text
    assert f"`{'MotionComp/corAnal/corAnal.mat'}`" in text
    assert "`Averages/corAnal/corAnal.mat`" in text

    # mrpytools info: what the tutorial shows of the Averages group (the example's dims)
    buf = io.StringIO()
    with redirect_stdout(buf):
        assert cli.main(["info", home]) == 0
    info = [l for l in buf.getvalue().splitlines() if l.strip()]
    start = [i for i, l in enumerate(info) if "group 'Averages'" in l][0]
    shown = [" ".join(w) for w in T._text_block(text, "group 'Averages'")]

    def shape(lines):
        return [re.sub(r"\d+x\d+x\d+, ", "DIMS, ", " ".join(l.split())) for l in lines]
    assert shape(info[start:start + 3]) == shape(shown)

    # ---- step 2's script (it opens the session read-only and closes it) and its output; it
    # writes nothing into the session. (Each script runs in a Python of its own: the folder this
    # one closed read-only is not remembered by the next ones.)
    before = _folder_snapshot(home)
    capsys.readouterr()
    T._exec_block(RETINOTOPY, _block("for name, forward, backward"))
    printed = [l for l in capsys.readouterr().out.splitlines() if l.strip()]
    assert _folder_snapshot(home) == before
    assert mlr_module.read_only_folders() == [os.path.realpath(home)]
    mlr_module._read_only_folders.clear()
    shown = T._text_blocks(text, "wedges: shift")[0]
    assert len(printed) == len(shown) == 2
    for a, b in zip(printed, shown):
        assert re.sub(r"-?\d+(?:\.\d+)?", "#", a) == re.sub(r"-?\d+(?:\.\d+)?", "#", b)
        assert np.allclose(_numbers(a), _numbers(b), atol=0.051)
        assert round(_numbers(a)[0]) == SHIFT and _numbers(a)[1] == n_resp
        assert -12 <= _numbers(a)[0] < 4

    open_session(home)
    try:
        v = new_view()
        gm, ga = (view_get(v, "groupNum", g) for g in ("MotionComp", "Averages"))
        assert view_get(v, "nScans", ga) == 2
        descriptions = [view_get(v, "description", s, ga) for s in (1, 2)]
        assert descriptions == ["Average from MotionComp of scans: 1  2",
                                "Average from MotionComp of scans: 3  4"]
        assert all(f"`{d}`" in text for d in descriptions)
        assert [(view_get(v, "nFrames", s, ga), view_get(v, "junkFrames", s, ga))
                for s in (1, 2)] == [(N_KEPT, 0)] * 2
        mc = [_series(v, s, gm) for s in range(1, 5)]
        avg = [_series(v, s, ga) for s in (1, 2)]

        # -- the averages are averageTSeries' arithmetic of the MotionComp runs (float32 files:
        # within half a unit in the last place)
        for k, (a, b) in enumerate(((0, 1), (2, 3))):
            want = _average([mc[a], mc[b]], [0, SHIFT], [0, 1], RET_JUNK)
            ok = np.isfinite(want)
            assert np.array_equal(ok, np.isfinite(avg[k]))
            assert np.all(np.abs(avg[k][ok] - want[ok]) <= 2.0 ** -24 * np.abs(want[ok]) + 1e-9)

        # -- the corAnals are computeCoranal of the stored series (co single, as MATLAB's)
        stored = {}
        for group, series, scans in ((gm, mc, (1, 2, 3, 4)), (ga, avg, (1, 2))):
            view_set(v, "curGroup", group)
            load_analysis(v, "corAnal/corAnal.mat")
            for s, x in zip(scans, series):
                maps = [np.asarray(view_get(v, "overlayData", s, view_get(v, "overlayNum", n)),
                                   float) for n in ("co", "amp", "ph")]
                stored[group, s] = maps
                data = x[..., RET_JUNK:] if group == gm else x
                ok = np.isfinite(data).all(axis=-1) & (np.abs(data).sum(axis=-1) > 0)
                co, amp, ph = _coranal(data[ok].T, RET_CYCLES)
                np.testing.assert_allclose(maps[0][ok], co, rtol=2.0 ** -23, atol=1e-7)
                np.testing.assert_allclose(maps[1][ok], amp, rtol=1e-9, atol=1e-12)
                assert np.abs(_wrap(maps[2][ok] - ph)).max() < 1e-9
            params = view_get(v, "analysis").params
            assert np.ravel(params.ncycles).tolist() == [RET_CYCLES] * len(scans)
            assert [str(x) for x in np.ravel(params.detrend)] == ["Highpass"] * len(scans)

        # -- step 1: the single runs' co in the responding voxels, and elsewhere
        null = ~subject.responding
        single = [stored[gm, s][0] for s in range(1, 5)]
        co_single = np.mean([c[vox].mean() for c in single])
        # (elsewhere: the voxels without a response that have data in every frame -- corAnal
        # gives a series with a missing frame co 0, MATLAB's sumAmp > 0 rule)
        co_null = np.mean([c[null & (c > 0)].mean() for c in single])
        step1 = _section(flat, "## Step 1", "## Step 2")
        quoted = re.search(r"co is ([\d.]+) on average in the responding voxels of each run and "
                           r"about ([\d.]+) elsewhere", step1)
        assert quoted and float(quoted.group(1)) == round(co_single, 2)
        assert float(quoted.group(2)) == round(co_null, 1)
        edge = null & ~(single[0] > 0)
        assert edge.any() and np.all(np.isnan(stored[gm, 1][2][edge]))    # 'co 0 and no ph'
        # (the CW and CCW runs give different phases for the same voxel)
        assert np.abs(_wrap(stored[gm, 1][2][vox] - stored[gm, 2][2][vox])).mean() > 0.5

        # -- the truth: the noise-free MotionComp runs (motion compensation's own resampling of
        # the noise-free runs), averaged and analysed by the transcriptions
        mc_nf = _noise_free_motion_comp(v, nf, gm)
        resid = [m - e for m, e in zip(mc, mc_nf)]
        # what is left is the resampled noise: white, of variance at most RET_NOISE^2 (the
        # weights of a resampling are positive and add up to 1); its SD in the responding voxels
        r_sd = np.sqrt(np.nanmean(np.concatenate([r[vox].ravel() ** 2 for r in resid])))
        n_draws = 4 * n_resp * RET_FRAMES
        assert r_sd < RET_NOISE * (1 + T._Z1 * math.sqrt(1 / (2 * n_draws))), r_sd
        avg_nf = [_average([mc_nf[a], mc_nf[b]], [0, SHIFT], [0, 1], RET_JUNK)
                  for a, b in ((0, 1), (2, 3))]
        expect = [_coranal(a[vox].T, RET_CYCLES) for a in avg_nf]
        # phase and amplitude errors: the noise's Fourier component at the stimulus' frequency
        # has, in each of its two quadratures, the SD sqrt(n v / 2) for white noise of variance v
        # per frame (removeBaseline passes that frequency: its boxcars of one period have zeros
        # there); in percent of the average's mean, v <= (100 RET_NOISE / mean)^2 / 2 (two runs
        # averaged); amp = 2|X|/n, so the radial error has the SD sqrt(2 v / n) and the phase
        # error that over amp. Bonferroni over the voxels of both averages, P(any) = 1e-6.
        z = _two_sided_z(1e-6 / (2 * n_resp))
        worst_phase = []
        for k in (0, 1):
            co_e, amp_e, ph_e = expect[k]
            co_s, amp_s, ph_s = (m[vox] for m in stored[ga, k + 1])
            mean = np.nanmean(avg_nf[k][vox], axis=-1)
            sd = np.sqrt(2 * (100 * RET_NOISE / mean) ** 2 / 2 / N_KEPT)
            assert np.all(np.abs(amp_s - amp_e) <= z * sd), np.abs(amp_s - amp_e).max()
            dph = np.abs(_wrap(ph_s - ph_e))
            assert np.all(dph <= z * sd / amp_e + 1e-9), (dph / (sd / amp_e)).max()
            worst_phase.append(float(np.degrees(dph.max())))

        # -- step 2, "Compare amp, not co": the averages for every shift from -8 to 7
        pairs = ((0, 1), (2, 3))
        nf_maps, noisy_maps = {}, {}
        for k, (a, b) in enumerate(pairs):
            for s in SHIFTS:
                nf_maps[k, s] = _coranal(_average([mc_nf[a][vox], mc_nf[b][vox]], [0, s], [0, 1],
                                                  RET_JUNK).T, RET_CYCLES)
                noisy_maps[k, s] = _coranal(_average([mc[a][vox], mc[b][vox]], [0, s], [0, 1],
                                                     RET_JUNK).T, RET_CYCLES)
            # noise-free, every responding voxel's amp is largest at the tutorial's shift;
            # with the noise, the responding voxels' mean amp too
            amps = np.stack([nf_maps[k, s][1] for s in SHIFTS])
            assert np.all(amps.argmax(axis=0) == SHIFTS.index(SHIFT)), k
            assert SHIFTS[int(np.argmax([noisy_maps[k, s][1].mean() for s in SHIFTS]))] == SHIFT
        step2 = _section(flat, "## Step 2", "## Step 3")
        q = re.search(r"the wedges' average has co ([\d.]+) at the right shift, -4, but ([\d.]+) "
                      r"at -6 and ([\d.]+) at -8, where amp has fallen from ([\d.]+) % to "
                      r"([\d.]+) % and ([\d.]+) %", step2)
        assert q and [float(x) for x in q.groups()] == \
            [round(nf_maps[0, s][0].mean(), 2) for s in (-4, -6, -8)] + \
            [round(nf_maps[0, s][1].mean(), 2) for s in (-4, -6, -8)]
        # (co is not largest at the right shift, which amp is)
        assert all(nf_maps[0, s][0].mean() > nf_maps[0, SHIFT][0].mean() for s in (-6, -8))
        assert "With the noise, co stays at 0.71 from -6 to -3 while amp peaks at -4" in step2
        assert [round(noisy_maps[0, s][0].mean(), 2) for s in (-6, -5, -4, -3)] == [0.71] * 4

        # the amplitude law and step 7's angles for the shift's assumed delay, on the plain DFT
        # of the noise-free series (_fundamental: exact under circular shifts and reversals).
        # Each voxel's own best shift s_v follows from its runs' phases (step 2's formula), and a
        # shift s is D = (s - s_v) / 2 frames of delay away. For two sinusoids F1, F2 of
        # amplitudes A1, A2 whose phases differ by Delta, |(F1 + F2) / 2|^2 = ((A1 + A2) / 2)^2
        # cos^2(Delta / 2) + ((A1 - A2) / 2)^2 sin^2(Delta / 2): within |A1 - A2| / 2 above the
        # law (A1 + A2) / 2 |cos(Delta / 2)|, and its phase within atan(r |tan(Delta / 2)|),
        # r = |A1 - A2| / (A1 + A2), of the two phases' mean -- whose polar angle by step 7's
        # conversion with d = (2 - s) / 2 is the same for every s. The average weights the runs
        # by their means, m1 / (m1 + m2) = 1/2 + e, which moves it by at most |e| (A1 + A2).
        assert "the average keeps cos(πD/8) of their amplitude, 0.92 for a delay one frame " \
               "(1.5 s) away from d, 0.71 for two frames, nothing for four" in step2
        for k, (a, b) in enumerate(pairs):
            x1 = mc_nf[a][vox][:, RET_JUNK:]
            x2 = mc_nf[b][vox][:, RET_JUNK:]
            A1, p1, _ = _fundamental(x1)
            A2, p2, _ = _fundamental(x2)
            s_v = (-1 - (p1 + p2 + np.pi) / step + 12) % 16 - 12
            assert np.all(np.abs(s_v - SHIFT) < 0.5)
            e = np.abs(x1.mean(-1) / (x1.mean(-1) + x2.mean(-1)) - 0.5)
            r = np.abs(A1 - A2) / (A1 + A2)
            angles = {}
            for s in SHIFTS:
                Aav, pav, cav = _fundamental(_average([mc_nf[a][vox], mc_nf[b][vox]], [0, s],
                                                      [0, 1], RET_JUNK))
                half = np.pi * (s - s_v) / 16                          # Delta / 2
                law = (A1 + A2) / 2 * np.abs(np.cos(half))
                tol = np.abs(A1 - A2) / 2 + e * (A1 + A2) + 1e-9
                assert np.all(np.abs(Aav - law) <= tol), (k, s)
                if np.all(np.abs(half) < np.pi / 2):              # (not past the cancellation)
                    frame = (pav + np.pi / 2) / step - (2 - s) / 2
                    angles[s] = (45 - 22.5 * frame) % 360
                    dev = np.arctan(r * np.abs(np.tan(half))) + np.arcsin(
                        np.minimum(1, e * (A1 + A2) / Aav))
                    angles[s, "dev"] = np.degrees(dev)
            kept = [s for s in SHIFTS if s in angles]
            assert kept == list(range(-8, 4))
            for s in kept:
                diff = np.abs((angles[s] - angles[SHIFT] + 180) % 360 - 180)
                assert np.all(diff <= angles[s, "dev"] + angles[SHIFT, "dev"] + 1e-6), (k, s)

        # -- the MATLAB note: every scan shifted by k is the reversed run alone shifted by 2k,
        # the average moved k frames (np.roll: the same numbers, circularly shifted)
        for k_ in (-2, 2, 3):
            for a, b in pairs:
                both = _average([mc_nf[a][vox], mc_nf[b][vox]], [k_, k_], [0, 1], RET_JUNK)
                alone = _average([mc_nf[a][vox], mc_nf[b][vox]], [0, 2 * k_], [0, 1], RET_JUNK)
                assert np.array_equal(both, np.roll(alone, k_, axis=-1))
        # +2 on every scan: the stand-in's averages keep 2 to 4 % of the amplitude (noise-free)
        assert "+2 on every scan puts the runs half a cycle apart" in flat
        assert "the stand-in's averages keep 2 to 4 % of the amplitude" in flat
        kept_amp = []
        for a, b in pairs:
            single_amp = np.mean([_coranal(mc_nf[x][vox][:, RET_JUNK:].T, RET_CYCLES)[1]
                                  for x in (a, b)], axis=0)
            plus2 = _coranal(_average([mc_nf[a][vox], mc_nf[b][vox]], [2, 2], [0, 1],
                                      RET_JUNK).T, RET_CYCLES)[1]
            kept_amp.append((plus2 / single_amp).mean())
        assert 2 <= round(100 * min(kept_amp)) and round(100 * max(kept_amp)) <= 4, kept_amp
        # -2 on every scan: this tutorial's average moved 2 frames earlier -- its phases 2
        # frames (pi/4) earlier, so step 7 subtracts a delay of 1 frame, not 3, for the same angles
        assert "-2 on every scan is this tutorial's average moved 2 frames earlier: as strong, " \
               "its phases holding a delay of 1 frame, not 3" in flat
        for a, b in pairs:
            m2 = _fundamental(_average([mc_nf[a][vox], mc_nf[b][vox]], [-2, -2], [0, 1],
                                       RET_JUNK))
            t4 = _fundamental(_average([mc_nf[a][vox], mc_nf[b][vox]], [0, SHIFT], [0, 1],
                                       RET_JUNK))
            np.testing.assert_allclose(m2[0], t4[0], rtol=1e-12)
            assert np.abs(_wrap(m2[1] - (t4[1] - np.pi / 4))).max() < 1e-9
            angle_m2 = (45 - 22.5 * ((m2[1] + np.pi / 2) / step - 1)) % 360
            angle_t4 = (45 - 22.5 * ((t4[1] + np.pi / 2) / step - (2 - SHIFT) / 2)) % 360
            assert np.abs((angle_m2 - angle_t4 + 180) % 360 - 180).max() < 1e-6

        # -- the averages' co, and the voxels without a response
        co_avg = [stored[ga, s][0] for s in (1, 2)]
        step4 = _section(flat, "## Step 4", "## Step 5")
        q = re.search(r"co is now ([\d.]+) on average for the wedges and ([\d.]+) for the rings, "
                      r"up from ([\d.]+) for single runs", step4)
        assert q and [float(x) for x in q.groups()] == [round(co_avg[0][vox].mean(), 2),
                                                       round(co_avg[1][vox].mean(), 2),
                                                       round(co_single, 2)]
        # their amp stays the single runs'
        q = re.search(r"Their amp stays where it was in the single runs, ([\d.]+) % for the wedges "
                      r"and ([\d.]+) % for the rings", step4)
        single_amp = [np.mean([stored[gm, s][1][vox].mean() for s in scans])
                      for scans in ((1, 2), (3, 4))]
        assert q and [float(x) for x in q.groups()] == [round(x, 2) for x in single_amp]
        assert [round(stored[ga, s][1][vox].mean(), 2) for s in (1, 2)] == \
            [round(x, 2) for x in single_amp]
        far = _null_far(subject)
        step5 = _section(flat, "## Step 5", "## Step 6")
        far_mean = np.mean([c[far].mean() for c in co_avg])
        sim = _white_noise_co(100000, seed=6)
        q = re.search(r"\(([\d.]+) in the stand-in's voxels without a response between the "
                      r"responding blocks\)", step5)
        assert q and float(q.group(1)) == round(far_mean, 2)
        # their mean against the white-noise null's (each voxel's noise white, of the same
        # variance before the resampling; neighbours share some of it: n_eff >= n / 8)
        n_far = int(far.sum())
        assert abs(far_mean - sim.mean()) < T._Z1 * sim.std() / math.sqrt(2 * n_far / 8)
        assert max(c[far].max() for c in co_avg) < np.quantile(sim, 1 - 1e-3 / (2 * n_far)) + 0.05
        # the white-noise probabilities quoted (binomial errors of the simulation)
        for level, quoted_p in ((0.2, 0.05), (0.3, 0.001), (0.3, 0.0009)):
            p = float(np.mean(sim > level))
            assert abs(p - quoted_p) < T._Z1 * math.sqrt(p * (1 - p) / sim.size) + quoted_p * 0.1
        assert "about 0.10 on average" in step5 and abs(sim.mean() - 0.10) < 0.005
        assert "passes 0.2 with a probability of 5 % and 0.3 with a probability of 0.1 %" in step5
        counts = [int(((c > 0.3) & null & np.isfinite(c)).sum()) for c in co_avg]
        q = re.search(r"Of the stand-in's (\d+) voxels without a response, (\d+) pass 0.3 in the "
                      r"wedges' average and (\d+) in the rings'", step5)
        assert q and [int(x) for x in q.groups()] == [int(null.sum())] + counts
        # chance: the voxels without a response that have data in every frame, times 0.0009
        with_data = [null & np.isfinite(c) & (c > 0) for c in co_avg]
        q = re.search(r"Chance accounts for about (\d+) of each \(the (\d+) and (\d+) of them with "
                      r"data in every frame, times 0.0009\)", step5)
        assert q and [int(x) for x in q.groups()[1:]] == [int(w.sum()) for w in with_data]
        assert all(round(int(w.sum()) * 0.0009) == int(q.group(1)) for w in with_data)
        # 10 of the wedges' others lie right next to a block (Chebyshev distance 1) -- where
        # chance alone would put fewer than 1 (a Poisson tail below 1e-6 for that many)
        p_hi = float(np.mean(sim > 0.3)) + T._Z1 * math.sqrt(np.mean(sim > 0.3) / sim.size)
        q = re.search(r"Of the wedges' others, (\d+) lie right next to a block", step5)
        adjacent = _near(subject.responding) & with_data[0]
        n_adj = int((adjacent & (co_avg[0] > 0.3)).sum())
        assert q and int(q.group(1)) == n_adj
        assert n_adj > _poisson_upper(int(adjacent.sum()) * p_hi, 1e-6)
        # the voxels whose noise-free signal is negligible pass as chance has it: their noise-free
        # amp (the transcription of the noise-free average) below 0.05 of their noise's (the
        # average's residual SD, lower-bounded by its chi-square margin over 160 frames) raises
        # P(co > 0.3) by at most exp(0.05 r) for an amplitude threshold r of the noise's SD -- 1.35
        # up to r = 6, far beyond the 3.7 of P = 0.0009; so their count is at most a Poisson
        # count's of mean 1.35 p n (P of more below 1e-6)
        neglected = []
        for k, (a, b) in enumerate(pairs):
            ok = with_data[k]
            nf_amp = np.full(ok.shape, np.inf)
            nf_amp[ok] = _coranal(avg_nf[k][ok].T, RET_CYCLES)[1]
            res = (avg[k] - avg_nf[k])[ok]
            sd_lo = res.std(axis=-1) * (1 - T._Z1 * math.sqrt(1 / (2 * (N_KEPT - 1))))
            noise_amp = np.full(ok.shape, np.nan)
            noise_amp[ok] = math.sqrt(2 / N_KEPT) * 100 * sd_lo / avg_nf[k][ok].mean(axis=-1)
            negligible = ok & (nf_amp < 0.05 * noise_amp)
            n_neg = int(negligible.sum())
            passing = int((negligible & (co_avg[k] > 0.3)).sum())
            neglected.append((n_neg, passing))
            assert n_neg > 1000 and passing <= _poisson_upper(1.35 * p_hi * n_neg, 1e-6), \
                (k, n_neg, passing)
        assert "co passes 0.3 with a probability of about 2 % instead of 0.1 %, and 0.2 with " \
               "about 19 % instead of 5 %" in step5
        amp_mean = np.mean([stored[ga, s][1][vox].mean() for s in (1, 2)])
        q = re.search(r"about ([\d.]+) % in the stand-in's responding voxels", step5)
        assert q and abs(float(q.group(1)) - amp_mean) < 0.05

        # -- step 5 in the window: co's Min 0.3 clips ph too (Clip across overlays, on for
        # corAnal), on the mean image of an average as base (Use current scan)
        view_set(v, "curGroup", ga)
        load_analysis(v, "corAnal/corAnal.mat")
        assert view_get(v, "clipAcrossOverlays") == 1
        names = list(view_get(v, "overlayNames"))
        assert names == ["co", "amp", "ph"]
        o = view_get(v, "analysis").overlays
        from mrpytools.core.mlrutil import hsv, jet
        assert np.allclose(np.asarray(o[0].colormap, float), jet(256))
        assert np.allclose(np.asarray(o[2].colormap, float), hsv(256))
        assert np.ravel(o[0].range).tolist() == [0.0, 1.0]
        assert np.allclose(np.ravel(o[2].range), [0, 2 * np.pi])
        assert all(str(x.interrogator) == "corAnalPlot" for x in o)
        view_set(v, "curScan", 1)
        assert use_current_scan(v) is not None
        L.on_overlay_selection(v, [names.index("co") + 1])
        assert view_get(v, "curClippingOverlay") == names.index("co") + 1
        L.on_overlay_min(v, 0.3, (0.0, 1.0), True)
        L.on_overlay_selection(v, [names.index("ph") + 1])
        view_set(v, "sliceOrientation", "axial")
        view_set(v, "curSlice", VOXEL[2])
        out = refresh_display(v)
        drawn = np.asarray(out.overlays.alphaMaps, float)[:, :, 0, 0] > 0
        coords = np.rint(np.asarray(out.overlays.coords, float)).astype(int)
        co1 = co_avg[0]
        shown_vox = {tuple(c - 1) for c in coords[drawn].reshape(-1, coords.shape[-1])[:, :3]}
        z0 = VOXEL[2] - 1
        want = {(i, j, z0) for i, j in zip(*np.nonzero(co1[:, :, z0] >= 0.3))}
        assert shown_vox == want and {tuple(x) for x in subject.voxels if x[2] == z0} <= want

        # -- step 6: corAnalPlot for the voxel the tutorial quotes
        view_set(v, "curOverlay", names.index("ph") + 1)
        spec = cor_anal_plot(v, names.index("ph") + 1, 1, *VOXEL)
        title = spec.panels[0].title.split("\n")[0]
        q = re.search(r'"(Times series from voxel \[[\d ]+\]\s+co=[\d.]+ amp=[\d.]+ ph\(Sine\)='
                      r'[\d.]+ \(\d+ deg\))"', flat)
        assert q, "step 6 quotes no corAnalPlot title"
        assert re.sub(r"[\d.]+", "#", q.group(1)) == re.sub(r"[\d.]+", "#", title)
        assert np.allclose(_numbers(q.group(1)), _numbers(title), atol=1.5e-6)
        assert title.startswith("Times series from voxel [%d %d %d]" % VOXEL)
        assert '("Times series" is MATLAB\'s own spelling)' in flat
        assert spec.panels[1].title == "Single cycle with STE across cycles"
        assert spec.panels[2].title.startswith("Stimulus (red): ")
        # (the spectrum's component 10: 80 times amp, for 160 frames)
        assert "component 10, the stimulus', in red: 80 times amp, for 160 frames" in flat
        voxel_amp = stored[ga, 1][1][tuple(c - 1 for c in VOXEL)]
        red = [t for t in spec.panels[2].traces if t.x.size == 1][0]
        assert N_KEPT // 2 == 80 and abs(float(red.y[0]) - 80 * voxel_amp) < 1e-9 * 80
        i = [tuple(x) for x in subject.voxels.tolist()].index(tuple(c - 1 for c in VOXEL))
        assert subject.voxels[i, 0] - RET_BLOCKS["left"][0].start == 3
    finally:
        close_session()

    # ---- step 7's script: its output, the maps against the truth, the analysis it saves
    caplog.clear()
    capsys.readouterr()
    ns = T._exec_block(RETINOTOPY, _block("mr_disp_overlay"))
    printed = [l for l in capsys.readouterr().out.splitlines() if l.strip()]
    passed = [int(((c >= 0.3) & np.isfinite(c)).sum()) for c in co_avg]
    angle, ecc = ns["angle"], ns["eccentricity"]
    stim = retinotopy_stimulus("rings", 1, *retinotopy_image_size())
    centre = np.ravel(stim.ringRadiusMax) - stim.ringSize / 2
    # (the eccentricities read: the voxels that passed whose phase points to frames 0-14 of a
    # cycle, rings 2-16, and there to a radius between minRadius and maxRadius)
    frame_all = ((stored[ga, 2][2] + np.pi / 2) / step - (2 - SHIFT) / 2) % 16
    inside = np.interp(frame_all, np.arange(15), centre[1:16], right=np.inf)
    readable = (co_avg[1] >= 0.3) & (inside >= float(stim.minRadius)) & \
        (inside <= float(stim.maxRadius))
    assert printed == ["%d voxels with a polar angle, %d with an eccentricity"
                       % (passed[0], int(readable.sum()))]
    assert passed[0] - n_resp == counts[0] and passed[1] - n_resp == counts[1]
    assert np.array_equal(np.isfinite(ecc), readable)
    lost = passed[1] - int(readable.sum())
    assert lost == 2 and "but for two of the rings' whose phase points outside the rings drawn" \
        in T._flat_prose(text)
    assert np.all(ecc[np.isfinite(ecc)] >= float(stim.minRadius)) and \
        np.all(ecc[np.isfinite(ecc)] <= float(stim.maxRadius))
    assert "`%s`" % printed[0] in text and f"the {n_resp} responding voxels" in T._flat_prose(text)
    saved = os.path.join(home, "Averages", "retinotopy", "retinotopy.mat")
    assert f"Saving {saved}...done" in caplog.text
    assert '"Saving …/Averages/retinotopy/retinotopy.mat...done"' in flat
    assert np.isfinite(angle).sum() == passed[0] and np.isfinite(angle[vox]).all()
    assert np.isfinite(ecc[vox]).all()
    truth_angle = subject.truth_map("polarAngle")[vox]
    truth_ecc = subject.truth_map("eccentricity")[vox]
    err_angle = np.abs((angle[vox] - truth_angle + 180) % 360 - 180)
    err_ecc = np.abs(ecc[vox] - truth_ecc)
    # noise-free, by the transcriptions: the conversion's own error
    delay = (2 - SHIFT) / 2
    frame_w = (expect[0][2] + np.pi / 2) / step - delay
    nf_angle = (45 - 22.5 * frame_w) % 360
    nf_err_angle = np.abs((nf_angle - truth_angle + 180) % 360 - 180)
    frames = np.arange(15)
    frame_r = ((expect[1][2] + np.pi / 2) / step - delay) % 16
    nf_ecc = np.interp(frame_r, frames, centre[frames + 1], right=np.nan)
    assert np.all((nf_ecc >= float(stim.minRadius)) & (nf_ecc <= float(stim.maxRadius)))
    nf_err_ecc = np.abs(nf_ecc - truth_ecc)
    # noisy: the phase bound carried through (polar angle: 1 degree per degree of phase;
    # eccentricity: the centres' largest step per frame, 22.5 degrees of phase a frame)
    ecc_step = np.abs(np.diff(centre[1:15])).max()
    assert np.all(err_angle <= nf_err_angle + worst_phase[0] + 1e-6)
    assert np.all(err_ecc <= nf_err_ecc + ecc_step * worst_phase[1] / 22.5 + 1e-6)
    step7 = _section(flat, "## Step 7", "## Steps 1, 3 and 4")
    q = re.search(r"the responding voxels' polar angles come within (\d+)° of the true ones and "
                  r"their eccentricities within ([\d.]+)°; on the same runs without their noise "
                  r"they would be within (\d+)° and ([\d.]+)°", step7)
    assert q, "step 7 quotes no accuracy"
    lim = [float(x) for x in q.groups()]
    assert err_angle.max() <= lim[0] and err_ecc.max() <= lim[1]
    assert nf_err_angle.max() <= lim[2] and nf_err_ecc.max() <= lim[3]
    assert err_angle.max() > lim[0] - 1.5 and err_ecc.max() > lim[1] - 0.15
    assert f"(`stimulus.ringSize`, {float(stim.ringSize):.1f}° here)" in step7
    # the saved analysis: two overlays of scan 1, as the window loads it
    open_session(home)
    try:
        v = new_view()
        view_set(v, "curGroup", "Averages")
        from mrpytools.edit.filesave import load_analysis
        load_analysis(v, "retinotopy/retinotopy.mat")
        assert view_get(v, "analysisNames")[-1] == "retinotopy"
        assert list(view_get(v, "overlayNames")) == ["polarAngle", "eccentricity"]
        got = np.asarray(view_get(v, "overlayData", 1, 1), float)
        np.testing.assert_allclose(got[vox], angle[vox])
        assert np.all(np.isnan(np.asarray(view_get(v, "overlayData", 2, 1), float)))
    finally:
        close_session()
    with capsys.disabled():
        print("\nretinotopy: co single %.3f (null %.3f), averages %.3f / %.3f, null far %.4f "
              "(white %.4f), null >0.3 %s of %d, adjacent %d, negligible (n, passing) %s; amp "
              "%.3f; worst phase %.1f / %.1f deg; angle err %.2f (nf %.2f), ecc err %.3f (nf "
              "%.3f); +2 kept %s; title %s"
              % (co_single, co_null, co_avg[0][vox].mean(), co_avg[1][vox].mean(), far_mean,
                 sim.mean(), counts, int(null.sum()), n_adj, neglected, amp_mean, worst_phase[0],
                 worst_phase[1], err_angle.max(), nf_err_angle.max(), err_ecc.max(),
                 nf_err_ecc.max(), np.round(kept_amp, 3).tolist(), title))


# ----------------------------------------------------------------------------------------------
# what the tutorial names, the dialogs, the stimfiles and the derivations
# ----------------------------------------------------------------------------------------------
def _table(text, heading):
    """The first column of the Markdown table under ``heading``."""
    part = text.split(heading, 1)[1].split("\n## ", 1)[0].split("\n### ", 1)[0]
    rows = re.findall(r"(?m)^\| ([^|]+?) \|", part)
    return [r for r in rows if r not in ("column", "control", "field") and not r.startswith("---")]


def test_retinotopy_dialogs_are_the_codes(tmp_path, monkeypatch):
    """corAnal's table (gui/coranaldialog.py, which needs Qt: read from its source) and its
    defaults (corAnalReconcileParams); Average Time Series' window title and controls
    (gui/mcdialogs.py) in their order; driven as step 3 says, the Qt-free model of that dialog
    (analysis/averagegui.py) gives the script's settings -- also with a shift pasted with a
    typeset minus sign --, and the table's settings as step 1 says are the script's too."""
    from _session_factory import make_session
    from mrpytools.analysis.average import average_tseries
    from mrpytools.analysis.averagegui import AverageGuiModel
    from mrpytools.analysis.coranal import PARAM_CHOICES, cor_anal
    text = _text()
    dialog = T._read(os.path.join(SRC, "gui", "coranaldialog.py"))
    headers = eval(re.search(r"(?m)^HEADERS = (\[.*\])$", dialog).group(1))
    assert _table(text, '### The dialog: "corAnal: MotionComp"') == headers
    assert 'self.setWindowTitle(f"corAnal: {group_name}")' in dialog
    button = re.search(r'QPushButton\("([^"]+)"\)', dialog).group(1)
    assert button == "Copy selected row to all scans" and f"**{button}**" in text
    assert PARAM_CHOICES == {"detrend": ["None", "Highpass", "Linear", "Quadratic"],
                             "spatialnorm": ["None", "Divide by mean"],
                             "trigonometricFunction": ["Sine", "Cosine"]}
    mc = T._read(os.path.join(SRC, "gui", "mcdialogs.py"))
    window = mc.split("class AverageTSeriesDialog", 1)[1].split("\nclass ", 1)[0]
    assert 'self.setWindowTitle("averageTSeries")' in window
    labels = re.findall(r'(?:QLabel|QCheckBox|QPushButton)\("([^"]+)"\)', window)
    expected = ["ave group", "interpolation method", "base scan", "Scan", "Copy", "<", ">",
                "include in average", "shift", "reverse", "OK", "Cancel"]
    assert sorted(labels) == sorted(expected)
    # (their order, top to bottom, as the model's docstring gives the figure's)
    from mrpytools.analysis import averagegui
    order = " ".join(averagegui.__doc__.split())
    assert ("'ave group' popup ('New' first, then the session's groups and 'Averages'), "
            "'interpolation method' popup, 'base scan' popup, 'Scan' number with '<' and '>' and "
            "'Copy', the scan's description, 'include in average', 'shift', 'reverse', OK and "
            "Cancel") in order
    table = _table(text, '### The dialog: "averageTSeries"')
    assert table == ["ave group", "interpolation method", "base scan", "Scan", "Copy",
                     "(description)", "include in average", "shift", "reverse"]
    assert "**<**" in text and "**>**" in text
    # the values the reader types are ASCII: a typeset minus sign is no minus to Python
    flat = T._flat_prose(text)
    assert "type `-4` into **shift**" in flat and "type `-4` into its **shift**" in flat
    assert "−4`" not in text and "`−" not in text

    # a session of four runs: the defaults, the dialogs as the tutorial says, the script's params
    datas = [np.ones((6, 6, 8, RET_FRAMES), np.float32) * 100 for _ in range(4)]
    v = make_session(str(tmp_path / "s"), datas, junk=RET_JUNK, monkeypatch=monkeypatch,
                     descriptions=[r[2] for r in RET_RUNS])
    p = cor_anal(v, just_get_params=True, default_params=True)
    assert np.ravel(p.recompute).tolist() == [0] * 4 and np.ravel(p.ncycles).tolist() == [0] * 4
    assert [str(x) for x in np.ravel(p.detrend)] == ["Highpass"] * 4
    assert [str(x) for x in np.ravel(p.spatialnorm)] == ["Divide by mean"] * 4
    assert [str(x) for x in np.ravel(p.trigonometricFunction)] == ["Sine"] * 4
    # the table: first row ticked with 10 cycles, copied to all (CorAnalDialog._copy / params)
    table_params = p.copy(deep=True)
    table_params.recompute = np.ones((1, 4))
    table_params.ncycles = np.full((1, 4), 10.0)
    script = cor_anal(v, just_get_params=True, default_params=True)
    script.recompute[:] = 1
    script.ncycles[:] = 10
    for key in ("recompute", "ncycles"):
        assert np.array_equal(np.ravel(script[key]), np.ravel(table_params[key]))
    # Average Time Series' model, step 3's clicks (each dialog afresh), against the script's
    # params; the shift typed, and pasted from a page with a typeset minus sign
    for typed in ("-4", "−4"):
        for scans, rev in (([1, 2], 2), ([3, 4], 4)):
            model = AverageGuiModel(view_get(v, "groupName"))
            assert model.include.tolist() == [1, 1, 1, 1] and not model.reverse.any()
            for s in range(1, 5):
                model.set_scan(s)
                if s not in scans:
                    model.include_toggled(False)
                if s == rev:
                    assert model.description_text == RET_RUNS[s - 1][2]
                    model.reverse_toggled(True)
                    assert model.shift_text_edited(typed) == "-4"
            got = model.params()
            want = average_tseries(v, just_get_params=True, default_params=True, scan_list=scans)
            want.shiftList = np.array([[0, -4]])
            want.reverseList = np.array([[0, 1]])
            want = average_tseries(v, want, just_get_params=True)
            for key in ("scanList", "shiftList", "reverseList", "baseScan"):
                assert np.array_equal(np.ravel(got[key]), np.ravel(want[key])), key
            assert got.description == want.description == \
                "Average from Raw of scans: %d  %d" % tuple(scans)
            assert got.aveGroupName == want.aveGroupName == "Averages"
    assert RET_RUNS[1][2] == "wedges CCW" and RET_RUNS[3][2] == "rings contracting"
    close_session()
    # the window's labels the tutorial names
    for label in ("Clipping overlays", "Clip across overlays"):
        assert label in T._read(os.path.join(SRC, "gui", "mainwindow.py")) and \
            f"**{label}**" in text
    assert "_bold(\"Overlays\")" in T._read(os.path.join(SRC, "gui", "mainwindow.py")) and \
        "the **Overlays** list" in text
    assert "**(Re-)compute**" in text and "**# cycles**" in text


def test_retinotopy_stimfiles_and_derivations(scratch_home):
    """The four stimfiles: the port's pRF reader accepts them and draws mglRetinotopy's stimulus
    (masks, directions, timing, the volumes counted); the timing facts the tutorial uses (the
    reversed runs two frames behind the forward ones; the CW wedge at 45 degrees on the first frame
    analysed, ring (n + 1) % 16 + 1 on frame n; for a lead of L steps 2L frames, 67.5 - 22.5 L
    degrees and ring (n + L) % 16 + 1); the HRF models' delays at the stimulus frequency and the
    shifts they imply; the amplitude kept by an average whose delay is off, and with slice timing;
    corAnal's null probabilities for white and AR(1) noise (simulated); step 7's eccentricities on
    the runs without noise, too large by the ring's geometry as quoted."""
    from mrpytools.analysis.prf import hrf as prf_hrf
    from mrpytools.analysis.prf import stimulus as S
    from mrpytools.analysis.stimvol import get_task_parameters
    from mrpytools.edit.setstimfile import set_stimfile  # noqa: F401  (the listing reads volnum)
    text = _text()
    flat = T._flat_prose(text)
    subject = RetinotopySubject(noise=0.0)
    paths = subject.write_stimfiles(os.path.join(scratch_home, "stim"))
    quiet = lambda *a, **k: None                                       # noqa: E731
    seq = {}
    for path, (stim_type, direction, _), stim in zip(paths, RET_RUNS, subject.stim):
        s = S.getStimfile(path, disp=quiet)
        tf, s, task_num = S.checkStimfile(s, disp=quiet)
        assert tf and task_num == 2
        assert float(s.myscreen.volnum) == RET_FRAMES
        e = get_task_parameters(s.myscreen, s.task[0, 1])
        e = e[0] if isinstance(e, list) else e
        assert np.ravel(e.trialVolume).tolist() == [1] + [8 + 16 * k for k in range(10)]
        im = np.asarray(stim.im, float)
        assert im.shape == (round(800 / 10), round(600 / 10), RET_FRAMES)
        mask, _ = _masks(stim, retinotopy_stimulus(stim_type, direction,
                                                   *retinotopy_image_size()))
        want = retinotopy_mask_sequence(direction)
        ok = _drawn(want, retinotopy_stimulus(stim_type, direction, *retinotopy_image_size()))
        assert np.array_equal(mask[ok], want[ok]) and np.all(mask[~ok] == 0), (stim_type,
                                                                             direction)
        seq[stim_type, direction] = want
    # the lead: J junk frames, cycles from volume 8 (the second trial's) -- the frames analysed
    # begin J + 1 - 8 steps into a cycle; the tutorial's J = 8 gives 1, and J = 7 (frames from
    # volume 8, the cycles' first, to 167) gives 0. For a lead L the reversed CCW run shows at
    # frame n the CW run's wedge of frame n - 2L, the CW wedge of frame 0 is centred at
    # 67.5 - 22.5 L degrees, and the expanding run's frame n shows ring (n + L) % 16 + 1
    # (to the 167th volume: the stimulus program ends with the 168th trigger, whose frame keeps
    # the last mask -- no response in the run comes from it: the HRF is 0 at lag 0)
    assert "With a lead of L steps (\"Before you start\"), the reversed runs are 2L frames " \
           "behind, " \
           "the shift is 2L − 2d and the delay the average holds (2L − s)/2; the CW wedge is " \
           "centred at 67.5° − 22.5° × L at the first frame analysed, and frame n shows ring " \
           "(n + L) mod 16 + 1" in flat
    for junk in (RET_JUNK, RET_JUNK - 1):
        lead = junk + 1 - FIRST_CYCLE_VOLUME
        for kind, fwd, bwd in (("wedges", -1, 1), ("rings", 1, -1)):
            f = seq[kind, fwd][junk:junk + N_KEPT]
            b = seq[kind, bwd][junk:junk + N_KEPT][::-1]
            assert np.array_equal(b[2 * lead:], f[:N_KEPT - 2 * lead]), (kind, junk)
        n = np.arange(min(N_KEPT, RET_FRAMES - 1 - junk))         # (to the 167th volume)
        cw = seq["wedges", -1][junk:junk + n.size]
        assert np.all(((90 + 22.5 * (cw - 1)) - (67.5 - 22.5 * lead - 22.5 * n)) % 360 == 0)
        assert np.array_equal(seq["rings", 1][junk:junk + n.size], (n + lead) % 16 + 1)
    assert all(m[-1] == m[-2] for m in seq.values())             # (the 168th: the 167th's)
    assert "a CCW run shows at every frame the wedge the CW run showed two frames earlier" in flat
    assert "the first frame analysed (volume 9) shows the wedge centred at 45°" in flat
    assert "begin at volume 8. The 8 junk frames end one volume later, so the 160 frames " \
           "analysed (volumes 9 to 168) begin one step into a cycle" in flat
    assert np.ravel(subject.hrf.hrf)[0] == 0
    # the delay of pRFv2's canonical HRF at the stimulus frequency, and the shift it gives
    h = np.ravel(subject.hrf.hrf)
    omega = 2 * np.pi / RET_STEPS
    d = -np.angle(np.sum(h * np.exp(-1j * omega * np.arange(h.size)))) / omega
    assert f"delay of {d:.2f} frames ({d * RET_TR:.1f} s)" in flat
    assert round(2 - 2 * d) == SHIFT
    # the standard models' delays at 1 / 24 Hz (finely sampled): Glover's (vistasoft's
    # rmHrfTwogammas, pRFFit's), pRFv2's canonical gamma, SPM's double gamma (GLM_v2's
    # hrfDoubleGamma: gampdf(t, 6, 1) - gampdf(t, 16, 1) / 6)
    t = np.arange(0, 60, 0.005)
    w = 2 * np.pi / (RET_STEPS * RET_TR)

    def delay_s(hrf):
        return (-np.angle(np.sum(hrf * np.exp(-1j * w * t))) / w) % (RET_STEPS * RET_TR)

    def gampdf(x, a):
        out = np.zeros_like(x)
        out[x > 0] = np.exp((a - 1) * np.log(x[x > 0]) - x[x > 0] - math.lgamma(a))
        return out
    glover = delay_s(prf_hrf.rm_hrf_twogammas(t))
    # (pRFv2's canonical gamma with the parameters the stand-in's responses use: pRFGUI's
    # defaults, tests/_tutorial_data.py RetinotopySubject._models)
    canonical = delay_s(prf_hrf.get_gamma_hrf(t, matfile.MatStruct(
        timelag=1.0, tau=0.6, exponent=6.0, offset=0.0, diffOfGamma=0.0)))
    spm = delay_s(gampdf(t, 6) - gampdf(t, 16) / 6)
    assert round(glover, 1) == round(canonical, 1) == 4.6 and round(glover / RET_TR) == 3
    assert round(spm, 1) == 5.6 and round(spm / RET_TR, 1) == 3.8
    assert "between about 3 frames (4.6 s: Glover's model, and pRF's canonical one) and 3.8 " \
           "frames (5.6 s: SPM's double gamma, the GLM's default), that is shifts of -4 to " \
           "-5.5; with slice timing and the subject's own response, expect between about -3 " \
           "and -6.5 at a frame period of 1.5 s" in flat
    fastest, slowest = min(glover, canonical) / RET_TR, spm / RET_TR
    assert round(2 - 2 * fastest) == -4 and round(2 - 2 * slowest, 1) == -5.5
    # (slice timing: up to half a frame either way)
    assert round(2 - 2 * (fastest - 0.5)) == -3 and round(2 - 2 * (slowest + 0.5), 1) == -6.5
    # an average whose delay is off by D frames keeps cos(pi D / 8) of the amplitude; half a
    # frame of slice timing costs at most 1 - cos(pi / 16)
    keep = [math.cos(math.pi * D / 8) for D in (1, 2, 4)]
    assert [round(keep[0], 2), round(keep[1], 2), abs(round(keep[2], 6))] == [0.92, 0.71, 0.0]
    assert round(100 * (1 - math.cos(math.pi / 16))) == 2
    assert "costs at most 1 - cos(π/16), 2 %, of its amplitude" in flat
    assert "cos(π·4/8) = 0" in flat
    # the reversed sine's phase: shifted by s, then reversed (160 frames, 10 cycles)
    n = np.arange(N_KEPT)
    for ph, s in ((0.7, -4), (2.9, 3), (5.1, 0)):
        x = np.sin(omega * n - ph)
        zr = np.roll(x, s)[::-1]
        got = -np.pi / 2 - np.angle(np.fft.fft(zr)[RET_CYCLES])     # (its sine phase)
        assert abs(_wrap(got - (-ph - np.pi - (1 + s) * np.pi / 8))) < 1e-9
    assert "has the phase −ph − π − (1 + s)π/8" in flat
    # corAnal's co for AR(1) noise of 0.3 (simulated; binomial errors, and 10 % for the
    # rounding of the quoted values)
    co_ar = _ar1_co(0.3, 60000, seed=8)
    for level, quoted_p in ((0.3, 0.02), (0.2, 0.19)):
        p = float(np.mean(co_ar > level))
        assert abs(p - quoted_p) < T._Z1 * math.sqrt(p * (1 - p) / co_ar.size) + quoted_p * 0.1
    assert "each frame keeps 0.3 of the one before (an AR(1) process)" in flat
    # step 7's eccentricities on the runs without noise (and without motion): the ring's
    # geometric bias, quoted (the conversion's own accuracy is the end-to-end test's)
    _check_eccentricity_bias(subject, _section(flat, "## Step 7", "## Steps 1, 3 and 4"))


def _masks(stim, stimulus):
    """The mask each volume of a reader's stim struct shows (0: none drawn): for wedges the one
    centred nearest the drawing's angular centroid (wedge k at 90 + 22.5 (k - 1) degrees), for
    rings the one whose drawn annulus -- its radii clipped to the stimulus' -- has the mean radius
    nearest the drawing's; and each volume's centroid angle (degrees)."""
    im = np.asarray(stim.im, float)
    X, Y = np.asarray(stim.x, float), np.asarray(stim.y, float)
    area = im.sum((0, 1))
    angle = np.degrees(np.arctan2((im * Y[..., None]).sum((0, 1)),
                                  (im * X[..., None]).sum((0, 1)))) % 360
    if float(stimulus.stimulusType) == 1:
        mask = (np.rint((angle - 90) / 22.5) % 16 + 1).astype(int)
    else:
        radius = np.full(area.shape, np.nan)
        radius[area > 0] = (im * np.hypot(X, Y)[..., None]).sum((0, 1))[area > 0] / area[area > 0]
        mean_r = _ring_mean_radii(stimulus)
        mask = np.array([np.nanargmin(np.abs(mean_r - r)) + 1 if np.isfinite(r) else 0
                         for r in radius])
    return np.where(area > 0, mask, 0), angle


def _ring_mean_radii(stimulus):
    """Each ring's drawn annulus' mean radius (NaN for a ring not drawn)."""
    inner = np.maximum(np.ravel(stimulus.ringRadiusMin), 0)
    outer = np.minimum(np.ravel(stimulus.ringRadiusMax), float(stimulus.maxRadius))
    return np.array([(2 / 3) * (b ** 3 - a ** 3) / (b ** 2 - a ** 2) if b > a else np.nan
                     for a, b in zip(inner, outer)])


def _drawn(masks, stimulus):
    """Whether each volume's mask (1-based) is drawn: every wedge; a ring with a part between
    0 and maxRadius."""
    if float(stimulus.stimulusType) == 1:
        return np.ones(masks.shape, bool)
    return np.isfinite(_ring_mean_radii(stimulus))[masks - 1]


def test_retinotopy_claims_on_a_small_session(tmp_path, monkeypatch, headless_ui):
    """What 'If something goes wrong' says: ncycles 0 skips a scan with corAnal's warning; 7 junk
    frames leave 161 frames, which corAnalPlot refuses with its message."""
    from _session_factory import make_session
    from mrpytools.analysis.coranal import cor_anal
    from mrpytools.plot.interrogators import cor_anal_plot
    flat = T._flat_prose(_text())
    rng = np.random.default_rng(3)
    t = np.arange(RET_FRAMES)
    datas = [(100 + np.sin(2 * np.pi * t / 16) + rng.normal(scale=0.3, size=(4, 4, 8, RET_FRAMES)))
             .astype(np.float32)]
    v = make_session(str(tmp_path / "s"), datas, junk=7, monkeypatch=None)
    warned = []
    monkeypatch.setattr(mlr, "warn", warned.append)
    p = cor_anal(v, just_get_params=True, default_params=True)
    p.recompute[:] = 1
    cor_anal(v, p, save=True)
    assert warned and warned[0].startswith("(corAnal:computeCorrelationAnalysis) !!! Scan 1 has "
                                           "ncycles set to 0")
    assert np.all(np.isnan(np.asarray(view_get(v, "overlayData", 1, 1), float)))
    p.ncycles[:] = 10
    cor_anal(v, p)
    assert view_get(v, "nFrames", 1) == 161
    said = []
    monkeypatch.setattr(mlr, "disp", said.append)
    assert cor_anal_plot(v, 1, 1, 2, 2, 4) is None
    assert said[-1] == "(corAnalPlot) Scan has 161 frames, not evenly divisible by 10 cycles"
    assert '"(corAnalPlot) Scan has … frames, not evenly divisible by … cycles"' in flat
    assert '"(corAnal:computeCorrelationAnalysis) !!! Scan … has ncycles set to 0"' in flat
    close_session()


# ----------------------------------------------------------------------------------------------
# the stimulus timing, against real mgl stimfiles
# ----------------------------------------------------------------------------------------------
#: the user's 7T retinotopy session's mglRetinotopy runs with the tutorial's parameters: (Raw scan,
#: stimulus type, direction) -- each scan's stimfile as the session's mrSession.mat links it
REAL_RUNS = ((1, "wedges", 1), (2, "wedges", -1), (3, "rings", 1), (4, "rings", -1))
#: the stand-ins' start and end in myscreen (a date of the tutorials' own stimfiles: nothing
#: depends on it)
STAND_IN_DATE = "04-Dec-2026"


def test_retinotopy_stimulus_timing_matches_real_mgl_stimfiles(prf_session_dir, tmp_path):
    """The stimulus timing the tutorial rests on (tests/_tutorial_data.py's
    retinotopy_mask_sequence and write_retinotopy_stimfile: the first trial's 7 steps on volumes
    1-7, the cycles from volume 8, the last volume repeating the 167th) against mglRetinotopy's own
    stimfiles: the user's 7T session's wedges (+1, -1) and rings (+1, -1), recorded with the
    tutorial's parameters. Volume by volume, the mask the port's pRF reader draws from each real
    stimfile (redrawn from its events), the mask of MATLAB's own drawing saved in it
    (pRFStimImage, read through the same reader), the mask the reader draws from the stand-in's
    stimfile of that run and the model's mask are the same (ring 16, beyond maxRadius in both
    displays, draws nothing); the wedges' angular centroids agree within the drawings' pixels.
    Nothing is written into the session (saveStimImage off, read_only)."""
    from _example_data import linked_stimfile
    from mrpytools.analysis.prf import stimulus as S
    from mrpytools.analysis.stimvol import get_task_parameters
    from mrpytools.io.matfile import loadmat
    quiet = lambda *a, **k: None                                       # noqa: E731
    for scan, kind, direction in REAL_RUNS:
        path = linked_stimfile(prf_session_dir, scan, "Raw")
        name = os.path.basename(path)
        real = loadmat(path)
        st, ms = real["stimulus"], real["myscreen"]
        assert (float(st.stimulusType), float(st.direction)) == \
            ({"wedges": 1.0, "rings": 2.0}[kind], float(direction))
        for field, value in (("volumesPerCycle", RET_STEPS), ("stepsPerCycle", RET_STEPS),
                             ("numCycles", RET_CYCLES), ("initialHalfCycle", 1),
                             ("dutyCycle", 0.25)):
            assert float(st[field]) == value, (name, field)
        assert float(ms.volnum) == RET_FRAMES
        e = get_task_parameters(ms, real["task"][0, -1])[0]
        assert np.ravel(e.trialVolume).tolist() == \
            [1] + [FIRST_CYCLE_VOLUME + RET_STEPS * k for k in range(RET_CYCLES)]
        redrawn = S.pRFGetStimImageFromStimfile(path, recomputeStimImage=1, saveStimImage=0,
                                                verbose=0, disp=quiet, read_only=True)
        matlab = S.pRFGetStimImageFromStimfile(path, saveStimImage=0, verbose=0, disp=quiet,
                                               read_only=True)
        stand_in = os.path.join(str(tmp_path), name)
        write_retinotopy_stimfile(stand_in, kind, direction, STAND_IN_DATE, STAND_IN_DATE)
        synthetic = S.pRFGetStimImageFromStimfile(stand_in, verbose=0, disp=quiet)
        stand_in_stimulus = loadmat(stand_in)["stimulus"]
        model = retinotopy_mask_sequence(direction)
        got = {}
        for label, stim, stimulus in (("redrawn", redrawn, st), ("matlab", matlab, st),
                                      ("synthetic", synthetic, stand_in_stimulus)):
            assert np.asarray(stim.im).shape[2] == RET_FRAMES
            got[label] = _masks(stim, stimulus)
            drawn = _drawn(model, stimulus)
            assert np.array_equal(got[label][0], np.where(drawn, model, 0)), (name, label)
        assert np.array_equal(got["redrawn"][0], got["synthetic"][0])
        if kind == "wedges":
            # a pixel moves a centroid by at most half its diagonal: at the wedge's centroid
            # radius (2/3 R sin(45°) / (pi/4) for a quarter disc of radius maxRadius) that is
            # asin(diagonal / 2 / r) of angle, for each of the two drawings
            def tolerance(stim, stimulus):
                x, y = np.ravel(stim.x), np.ravel(stim.y)
                diag = math.hypot(np.diff(np.unique(x))[0], np.diff(np.unique(y))[0])
                r = 2 / 3 * float(stimulus.maxRadius) * math.sin(math.pi / 4) / (math.pi / 4)
                return math.degrees(math.asin(diag / 2 / r))
            tol = tolerance(redrawn, st) + tolerance(synthetic, stand_in_stimulus)
            for label in ("redrawn", "matlab"):
                diff = np.abs((got[label][1] - got["synthetic"][1] + 180) % 360 - 180)
                assert diff.max() <= tol, (name, label, diff.max(), tol)
