"""pRF (v2) on tutorials 6-7's retinotopy session (tests/_tutorial_data.py RetinotopySubject:
four runs of 168 frames, the first 8 junk, mglRetinotopy's stimfiles, responses from the port's
pRF_gaussian on the reader's stimulus images) -- the two fixes tutorial 6 found (2026-12-08), (a)
and (b), and two that tutorial 7 found the same day, (c) and (d):

(a) **Junk frames.** The stimulus covers every volume of a run's stimfile, the junk ones too; the
    data of a run lack its junk frames. By default every model drops the run's
    concatInfo.totalJunkedFrames(i) (models.Model.junk): checked to be the right count -- the
    stimfile's frames less the run's -- for a scan with junk frames (pRFFit's own concatInfo plus
    the scan's junkFrames), a concatenation of raw runs with junk frames, a concatenation of
    averages (averageTSeries removed the junk frames: junkFrames 0, totalJunkedFrames 8) and a
    concatenation of runs without junk frames, with the frames every model computes; on the
    noise-free concatenation of the four runs the Gaussian's fit (the driver) returns the truth,
    and every model that contains the Gaussian has the noise-free data as its model at its nested
    point and returns the truth from its nested start (the driver with nestedStart 'on', which
    the junk frames of MATLAB's per-file rules made unavailable). ``matlab=True`` keeps each
    file's own rule: pRF_gaussian.m drops none -- its model is NaN in every frame of the
    concatenation and the fit fails --, pRF_css.m's junkFrames rule drops none on the
    concatenation of averages.
(b) **Stimulus coordinates** (the user's decision of 2026-12-08, "Fix by default"): the reader's
    x / y at the centres of the drawn pixels by default -- computed here independently from the
    stimfile's imageWidth and the image's pixels --, MATLAB's grid from edge to edge with
    ``matlab=True`` / ``pixel_centres=False`` / stimulus.MATLAB_STIM_COORDINATES, the N/(N-1)
    between them; the subject's truth is defined at the drawn pixels, which the default fit
    returns and MATLAB's grid stretches by N/(N-1); a stimfile saved by the port holds MATLAB's
    grid (as MATLAB saves it) and reads back as the drawn image; get_stim's cache keeps the two
    apart; a continued analysis is fitted on its own grid and saveAnalysis' Merge refuses fits on
    two grids.
(c) **prefitOnly's r2** (found by tutorial 7, 2026-12-08: fit.py): through the driver, a
    prefit-only run reports the fit's r2 and per-run r at each voxel's prefit point by default;
    ``matlab=True`` MATLAB's maxr^2, which on the concatenation (values around 1) is that r2 times
    the series' centred over its uncentred sum of squares, ~1e-4 here.
(d) **gaussian-css that runs off** (found by tutorial 7, 2026-12-08: models.py): nelder-mead fits
    of voxels without a response whose exponent runs to hundreds say no RuntimeWarning.

The session (built once): the noise-free subject's runs at :data:`VOXELS` (one voxel per row of
a 1-D scan), Raw scans 1-4 the four runs, scans 5 and 6 copies of runs 1 and 3 with stimfiles of
their own (the same protocols), so that the averages of scans 1 and 5 and of 3 and 6 average
identical stimuli; the concatenation of scans 1-4 (concatTSeries' defaults), the two averages
and their concatenation.
"""

import os
import shutil

import numpy as np
import pytest

from _session_factory import make_session
from _tutorial_data import (RET_FRAMES, RET_JUNK, RET_RUNS, RET_STIMFILES, RET_TR,
                            RetinotopySubject, retinotopy_image_size, write_retinotopy_stimfile)
from mrpytools.analysis.average import average_tseries
from mrpytools.analysis.concat import concat_tseries
from mrpytools.analysis.prf import driver as D
from mrpytools.analysis.prf import fit as F
from mrpytools.analysis.prf import merge as MG
from mrpytools.analysis.prf import models as M
from mrpytools.analysis.prf import stimulus as S
from mrpytools.core.mlr import close_session, mlr, open_session
from mrpytools.core.ui import HeadlessUI, use_ui
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.io.matfile import MatStruct, loadmat
from mrpytools.io.tseries import load_tseries
from mrpytools.mlab import mcolon

#: the subject's voxels used (indices into its 288: both hemifields, eccentricities 1.5 to 8.1
#: deg, pRF sizes 0.8 to 2.1 deg)
VOXELS = (0, 40, 100, 150, 200, 287)
N_KEPT = RET_FRAMES - RET_JUNK
#: the models that contain the circular Gaussian (models.Model.nests_gaussian), as rfTypes
NESTING = ("gaussian-hdr", "gaussian-css", "gaussian-diffs", "gaussian-divs", "gaussian-DoG-CSS",
           "divNorm", "gaussian-elliptical", "divNorm-neural")
#: noise-free recovery: the fits' parameters (deg) within this of the truth -- the data are
#: float32 (4e-6 of the response's range), the objective flat for the largest pRF
RECOVERY_ATOL = 2e-3


def _quiet(*_a, **_k):
    pass


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """The session (module docstring), built once: ``{'root', 'subject', 'groups'}``."""
    root = str(tmp_path_factory.mktemp("retsubject"))
    with use_ui(HeadlessUI()):
        subject = RetinotopySubject(noise=0.0, stimfile_dir=os.path.join(root, "stimgen"))
        rows = [tuple(v) for v in subject.voxels[list(VOXELS)]]
        runs = [np.stack([r[k] for k in rows])[:, None, None, :].astype(np.float32)
                for r in subject.runs]
        datas = runs + [runs[0], runs[2]]
        home = os.path.join(root, "s")
        v = make_session(home, datas, junk=RET_JUNK, tr=RET_TR,
                         descriptions=[r[2] for r in RET_RUNS] + ["wedges CW again",
                                                                  "rings expanding again"])
        etc = os.path.join(home, "Etc")
        os.makedirs(etc)
        names = [name for name, _s, _e in RET_STIMFILES] + ["261204_stim05.mat",
                                                           "261204_stim06.mat"]
        subject.write_stimfiles(etc)
        for name, src in (("261204_stim05.mat", 0), ("261204_stim06.mat", 2)):
            stim_type, direction, _ = RET_RUNS[src]
            write_retinotopy_stimfile(os.path.join(etc, name), stim_type, direction,
                                      RET_STIMFILES[src][1], RET_STIMFILES[src][2])
        for k, name in enumerate(names, 1):
            view_set(v, "stimFileName", name, k)
        concat_tseries(v, default_params=True, scan_list=[1, 2, 3, 4])
        view_set(v, "curGroup", "Raw")
        for pair in ([1, 5], [3, 6]):
            average_tseries(v, default_params=True, scan_list=pair)
        view_set(v, "curGroup", "Averages")
        p = concat_tseries(v, just_get_params=True, default_params=True, scan_list=[1, 2])
        p.newGroupName = "ConcatAverages"
        concat_tseries(v, p)
        close_session()
    return {"root": root, "home": home, "subject": subject}


@pytest.fixture
def session(built):
    """The built session open, a view on it; closed afterwards."""
    mlr.warn = _quiet
    open_session(built["home"])
    v = new_view()
    yield v, built["subject"]
    S.clear_stim_cache()
    close_session()


def _truth(subject):
    return subject.truth[list(VOXELS)]


def _ftp(**kw):
    p = MatStruct(rfType="gaussian", algorithm="levenberg-marquardt", quickPrefit=1.0,
                  prefitOnly=0.0, defaultConstraints=1.0, betaEachScan=0.0, applyFiltering=1.0,
                  dispFit=0.0, verbose=0.0, timelag=1.0, tau=0.6, exponent=6.0, diffOfGamma=0.0,
                  amplitudeRatio=0.3, timelag2=2.0, tau2=1.2, exponent2=6.0, xFlipStimulus=0.0,
                  yFlipStimulus=0.0, timeShiftStimulus=0.0, saveStimImage=0.0,
                  recomputeStimImage=0.0, stimImageDiffTolerance=5.0)
    for k, val in kw.items():
        p[k] = val
    return p


def _params(v, group, **fit):
    """pRFGUI's defaults for scan 1 of ``group`` (quick prefit, quiet; the HRF rows MATLAB's
    dialog leaves [] while diffOfGamma is off filled in) with ``fit`` in params.pRFFit."""
    from mrpytools.analysis.prf.gui import pRFGUI
    view_set(v, "curGroup", group)
    params = pRFGUI(v=v, defaultParams=1, scanList=[1])
    params.pRFFit.quickPrefit = 1.0
    params.pRFFit.verbose = 0.0
    for k, val in (("amplitudeRatio", 0.3), ("timelag2", 2.0), ("tau2", 1.2),
                   ("exponent2", 6.0)):
        if params.pRFFit[k] is None:
            params.pRFFit[k] = val
    for k, val in fit.items():
        params.pRFFit[k] = val
    return params


def _overlay(v, name):
    a = view_get(v, "analysis")
    k = [o.name for o in a.overlays].index(name)
    return np.ravel(np.asarray(a.overlays[k].data[0, 0], float), order="F")


def _by_voxel(d):
    """d.params' columns in the session's voxel order (linearCoords 1..n)."""
    order = np.argsort(np.ravel(d.linearCoords))
    return np.asarray(d.params, float)[:, order]


def _scan_parts(v, group):
    """(group number, pRFFit's concatInfo of scan 1, the stim cell, the voxels' series)."""
    g = view_get(v, "groupNum", group)
    view_set(v, "curGroup", g)
    ci = D.first_fit_concat_info(v, 1, g)
    stim = S.get_stim(v, 1, MatStruct(verbose=0, stimImageDiffTolerance=5, concatInfo=ci),
                      group_num=g)
    ts = np.asarray(load_tseries(v, 1, None, None, None, None, "double", g), float)
    return g, ci, stim, ts.reshape(-1, ts.shape[-1])


# ----------------------------------------------------------------------------------------------
# (a) the junk frames
# ----------------------------------------------------------------------------------------------
def _frames_dropped(model, ci, stim, junk_frames=0.0, matlab=False):
    """Per run: the junk frames ``model`` drops and the frames of its response, in the voxels'
    calls (fit.voxel_concat_info: isConcat true, the scan's junk frames added once)."""
    fp = MatStruct(stim=stim, concatInfo=F.voxel_concat_info(ci, junk_frames),
                   rfType="gaussian")
    fp.stimX, fp.stimY = stim[0].x, stim[0].y
    op = M.prepare_stim(stim, double=True)
    out = []
    for i in range(1, int(np.ravel(ci.n)[0]) + 1):
        drop = model.junk(fp, i, matlab)
        n = model.n_alloc(fp, i, op, matlab)
        n_frames = op.n_frames(i) if n is None else max(op.n_frames(i), int(n))
        out.append((drop, n_frames - (drop or 0)))
    return out


def test_junk_frames_per_case(session, tmp_path, monkeypatch):
    """totalJunkedFrames(i), the count every model drops by default, is the stimfile's frames
    less the run's in each case -- a scan with junk frames (pRFFit's concatInfo: totalJunkedFrames
    0 plus the scan's junkFrames 8, added once), a concatenation of raw runs (concatInfo
    junkFrames and totalJunkedFrames 8 per run), a concatenation of averages (junkFrames 0,
    totalJunkedFrames 8: averageTSeries dropped them), a concatenation of runs without junk frames
    (0) -- and every model's response has the run's frames (pRF_gaussianhdr's and pRF_DoG_CSS's
    allocation, the run's frames, padded to the stimulus'). matlab=True: the files' rules --
    pRF_gaussian none (the response the stimulus' 168 frames), pRF_css junkFrames(i) of a
    concatenation (none for the averages')."""
    v, _subject = session
    cases = []
    # a scan with junk frames (not a concatenation)
    g = view_get(v, "groupNum", "Raw")
    ci = D.first_fit_concat_info(v, 1, g)
    assert ci.isConcat is False and float(np.ravel(ci.totalJunkedFrames)[0]) == 0.0
    assert float(np.ravel(ci.junkFrames)[0]) == RET_JUNK
    stim = S.get_stim(v, 1, MatStruct(verbose=0, concatInfo=ci), group_num=g)
    cases.append(("scan", ci, stim, float(RET_JUNK), [RET_JUNK], [N_KEPT]))
    for group, n_runs, junk in (("Concatenation", 4, RET_JUNK), ("ConcatAverages", 2, 0)):
        g, ci, stim, _ts = _scan_parts(v, group)
        assert np.ravel(ci.totalJunkedFrames).tolist() == [RET_JUNK] * n_runs
        assert np.ravel(ci.junkFrames).tolist() == [junk] * n_runs
        assert [s.im.shape[2] for s in stim] == [RET_FRAMES] * n_runs
        assert np.ravel(np.diff(np.asarray(ci.runTransition), axis=1) + 1).tolist() == \
            [N_KEPT] * n_runs
        cases.append((group, ci, stim, 0.0, [RET_JUNK] * n_runs, [N_KEPT] * n_runs))
    # runs without junk frames: stimfiles of 160 volumes, a concatenation
    rng = np.random.default_rng(2)
    datas = [(100 + rng.normal(size=(2, 1, 1, N_KEPT))).astype(np.float32) for _ in range(2)]
    close_session()
    w = make_session(str(tmp_path / "nojunk"), datas, junk=0, tr=RET_TR)
    etc = tmp_path / "nojunk" / "Etc"
    os.makedirs(etc)
    for k in (1, 2):
        write_retinotopy_stimfile(str(etc / ("nj%i.mat" % k)), "wedges", -1, RET_STIMFILES[0][1],
                                  RET_STIMFILES[0][2], n_volumes=N_KEPT)
        view_set(w, "stimFileName", "nj%i.mat" % k, k)
    concat_tseries(w, default_params=True)
    g, ci, stim, _ts = _scan_parts(w, "Concatenation")
    assert np.ravel(ci.totalJunkedFrames).tolist() == [0, 0] and [s.im.shape[2] for s in stim] \
        == [N_KEPT] * 2
    cases.append(("no junk", ci, stim, 0.0, [0, 0], [N_KEPT] * 2))
    for name, ci, stim, junk, drops, frames in cases:
        for model in (M.model_by_name(n) for n in M._MODELS):
            got = _frames_dropped(model, ci, stim, junk)
            assert [d for d, _n in got] == drops, (name, model.name)
            assert [n for _d, n in got] == frames, (name, model.name)
        # MATLAB's per-file rules
        gauss = _frames_dropped(M.model_by_name("pRF_gaussian"), ci, stim, junk, matlab=True)
        assert [d for d, _n in gauss] == [None] * len(drops)
        css = _frames_dropped(M.model_by_name("pRF_css"), ci, stim, junk, matlab=True)
        want = {"scan": [RET_JUNK], "Concatenation": [RET_JUNK] * 4, "ConcatAverages": [0, 0],
                "no junk": [0, 0]}[name]
        assert [d for d, _n in css] == want, name
        hdr = _frames_dropped(M.model_by_name("pRF_gaussianhdr"), ci, stim, junk, matlab=True)
        assert [d for d, _n in hdr] == drops, name


def test_gaussian_recovers_the_truth_on_the_concatenation(session):
    """The driver on the noise-free concatenation of the four runs (8 junk frames each): every
    voxel's Gaussian fit returns the truth (RECOVERY_ATOL), r2 1 to 1e-7 -- with
    levenberg-marquardt and with nelder-mead-bnd. pRFFit's scan-length warning, which MATLAB gives
    for every run with junk frames, is not given: the stimulus and the runs pair."""
    v, subject = session
    truth = _truth(subject)
    for alg in ("levenberg-marquardt", "nelder-mead-bnd"):
        said = []
        mlr.warn = said.append
        d = D.pRF(v, _params(v, "Concatenation", algorithm=alg), n_workers=1, save=False)
        np.testing.assert_allclose(_by_voxel(d).T, truth, atol=RECOVERY_ATOL, err_msg=alg)
        r2 = _overlay(v, "r2")[np.argsort(np.ravel(d.linearCoords))]
        assert np.all(r2 > 1 - 1e-7), (alg, r2)
        assert not [w for w in said if w.startswith(F.SCAN_LENGTH_WARNING)], said


def test_matlab_gaussian_model_is_nan(session):
    """matlab=True: pRF_gaussian.m drops no junk frames -- its model of each run, 168 frames for
    a run of 160, is resampled from t = 0, before the stimulus' first time (NaN there), and the
    concatenation's filter spreads the NaN over the run: the model at the truth is NaN in every
    frame and every fit fails (r2 NaN with nelder-mead, as tutorial 6's writer found); MATLAB's
    scan-length warning comes for each run. (The reader's stimulus as by default: MATLAB's own
    redraw of these stimfiles stops at today's two-semicircle wedge masks -- the reader's
    matlab=True too.)"""
    v, subject = session
    _g, ci, stim, ts = _scan_parts(v, "Concatenation")
    truth = _truth(subject)
    for matlab in (False, True):
        warned = []
        ftp = _ftp(algorithm="nelder-mead")
        first = F.pRFFit(None, 1, [], [], [], stim=stim, concatInfo=ci, concatInfoIsOwn=True,
                         fitTypeParams=ftp, returnPrefit=True, framePeriod=RET_TR,
                         junkFrames=0.0, matlab=matlab, disp=_quiet, warn=warned.append)
        for k in range(len(VOXELS)):
            m = F.pRFFit(None, 1, k + 1, 1, 1, stim=stim, concatInfo=first.concatInfo,
                         fitTypeParams=ftp, getModelResponse=1, params=truth[k].reshape(1, -1),
                         tSeries=ts[k], framePeriod=RET_TR, junkFrames=0.0,
                         paramsInfo=first.paramsInfo, matlab=matlab, disp=_quiet, warn=_quiet)
            model = np.ravel(m.modelResponse)
            assert np.all(np.isnan(model)) == matlab and not np.any(np.isnan(model)) != matlab
            if k not in (0, len(VOXELS) - 1):
                continue                        # (the fits of two voxels: NaN runs nelder-mead
            #                                     to its evaluation limit)
            fit = F.pRFFit(None, 1, k + 1, 1, 1, stim=stim, concatInfo=first.concatInfo,
                           prefit=first.prefit, fitTypeParams=ftp, tSeries=ts[k],
                           framePeriod=RET_TR, junkFrames=0.0, paramsInfo=first.paramsInfo,
                           matlab=matlab, disp=_quiet, warn=_quiet)
            if matlab:
                assert np.isnan(fit.r2)
            else:
                assert fit.r2 > 1 - 1e-6
        lengths = [w for w in warned if w.startswith(F.SCAN_LENGTH_WARNING)]
        assert len(lengths) == (4 if matlab else 0)
        if matlab:
            assert lengths[0] == ("(pRFFit) Data length of 160 for scan 1 (concatNum:1) does not "
                                  "match stimfile length 168")


def test_nesting_models_at_the_truth_and_their_fits(session):
    """Every model that contains the Gaussian, on the noise-free concatenation: its model at its
    nested point (models.nested_point of the truth) is the noise-free data -- pRFFit's
    getModelResponse scaled to the series within 2e-5 of its range (the data are float32) --, it
    contains the Gaussian in the voxels' calls by default (models.nests_gaussian_in: the same
    junk frames dropped as pRF_gaussian's) and not with MATLAB's per-file rules (but
    'gaussian-elliptical', pRF_gaussian's rule), and the driver with nestedStart 'on'
    (levenberg-marquardt, quick prefit) returns the truth for x, y and the width (RECOVERY_ATOL)
    at r2 1 to 1e-6. (From the usual start alone some fits of gaussian-diffs, -divs and -DoG-CSS
    end in local optima -- with either algorithm --: what the nested start is for.)"""
    v, subject = session
    truth = _truth(subject)
    _g, ci, stim, ts = _scan_parts(v, "Concatenation")
    for rf in NESTING:
        model = M.get_model(rf)
        ftp = _ftp(rfType=rf, algorithm="nelder-mead-bnd")
        op = M.prepare_stim(stim)
        first = F.pRFFit(None, 1, [], [], [], stim=op, concatInfo=ci, concatInfoIsOwn=True,
                         fitTypeParams=ftp, returnPrefit=True, framePeriod=RET_TR,
                         junkFrames=0.0, disp=_quiet, warn=_quiet)
        fp = MatStruct(stim=op.stim, concatInfo=F.voxel_concat_info(first.concatInfo))
        assert M.nests_gaussian_in(model, fp), rf
        assert M.nests_gaussian_in(model, fp, matlab=True) == (rf == "gaussian-elliptical"), rf
        for k in range(len(VOXELS)):
            P = M.nested_point(model, fp, truth[k], first.paramsInfo.initParams)
            m = F.pRFFit(None, 1, k + 1, 1, 1, stim=op, concatInfo=first.concatInfo,
                         fitTypeParams=ftp, getModelResponse=1, params=P.reshape(1, -1),
                         tSeries=ts[k], framePeriod=RET_TR, junkFrames=0.0,
                         paramsInfo=first.paramsInfo, disp=_quiet, warn=_quiet)
            model_ts, series = np.ravel(m.modelResponse), np.ravel(m.tSeries)
            assert np.max(np.abs(model_ts - series)) <= 2e-5 * np.ptp(series), (rf, k)
        d = D.pRF(v, _params(v, "Concatenation", rfType=rf, algorithm="levenberg-marquardt",
                             nestedStart="on"), n_workers=1, save=False)
        # (x, y and the overlay rfHalfWidth: the width -- for 'gaussian-elliptical' the
        # equal-area SD rfWidth*sqrt(sigmaRatio), which a circle's fit ending at a sigmaRatio a
        # little above 1 keeps)
        width = _overlay(v, "rfHalfWidth")[np.ravel(np.asarray(d.linearCoords, int)) - 1]
        got = np.column_stack([np.asarray(d.params, float)[:2].T, width])
        got = got[np.argsort(np.ravel(d.linearCoords))]
        np.testing.assert_allclose(got, truth, atol=RECOVERY_ATOL, err_msg=rf)
        r2 = _overlay(v, "r2")
        assert np.all(r2[np.isfinite(r2)] > 1 - 1e-6) and np.isfinite(r2).sum() == len(VOXELS), \
            (rf, r2)


def test_concatenation_of_averages(session):
    """The concatenation of the two averages (junkFrames 0, totalJunkedFrames 8 per run): by
    default the Gaussian returns the truth and pRF_css's model at the truth (exponent 1) is the
    data; with matlab=True pRF_css.m's junkFrames rule drops none there -- its model, the
    stimulus' 168 frames, is resampled and NaN in every frame."""
    v, subject = session
    truth = _truth(subject)[[0, 1, 2, 3, 4, 5]]
    d = D.pRF(v, _params(v, "ConcatAverages", algorithm="levenberg-marquardt"), n_workers=1,
              save=False)
    np.testing.assert_allclose(_by_voxel(d).T, truth, atol=RECOVERY_ATOL)
    _g, ci, stim, ts = _scan_parts(v, "ConcatAverages")
    ftp = _ftp(rfType="gaussian-css", algorithm="nelder-mead-bnd")
    for matlab in (False, True):
        first = F.pRFFit(None, 1, [], [], [], stim=stim, concatInfo=ci, concatInfoIsOwn=True,
                         fitTypeParams=ftp, returnPrefit=True, framePeriod=RET_TR,
                         junkFrames=0.0, matlab=matlab, disp=_quiet, warn=_quiet)
        m = F.pRFFit(None, 1, 1, 1, 1, stim=stim, concatInfo=first.concatInfo, fitTypeParams=ftp,
                     getModelResponse=1, params=np.r_[truth[0], 1.0].reshape(1, -1),
                     tSeries=ts[0], framePeriod=RET_TR, junkFrames=0.0,
                     paramsInfo=first.paramsInfo, matlab=matlab, disp=_quiet, warn=_quiet)
        model_ts, series = np.ravel(m.modelResponse), np.ravel(m.tSeries)
        if matlab:
            assert np.all(np.isnan(model_ts))
        else:
            assert np.max(np.abs(model_ts - series)) <= 2e-5 * np.ptp(series)


# ----------------------------------------------------------------------------------------------
# (b) the stimulus coordinates
# ----------------------------------------------------------------------------------------------
def test_coordinates_at_the_drawn_pixel_centres(session, monkeypatch):
    """The reader's x / y by default: the centres of the drawn pixels, ``-w/2 + (k + 1/2)*w/N``
    with w the stimfile's imageWidth (imageHeight) and N its pixels -- computed here from the
    stimfile alone (to rounding), and where the reader's screen draws pixel k (its device width,
    mglVisualAngleCoordinates with mgl's defaults, is the stimfile's imageWidth here, its pixel
    k's centre that value); symmetric about 0 bit for bit; the struct says so. MATLAB's grid --
    ``-w/2:w/(N-1):w/2``, mlab.mcolon bit for bit -- with matlab=True, pixel_centres=False and
    stimulus.MATLAB_STIM_COORDINATES; MATLAB's values are the centres times N/(N-1). (The rings'
    stimfile: MATLAB's redraw -- the reader's matlab=True -- stops at today's two-semicircle
    wedge masks.)"""
    v, _subject = session
    path = os.path.join(view_get(v, "homeDir"), "Etc", RET_STIMFILES[2][0])
    myscreen = loadmat(path)["myscreen"]
    w, h = float(myscreen.imageWidth), float(myscreen.imageHeight)
    assert (w, h) == pytest.approx(retinotopy_image_size(), rel=1e-15)
    centres = S.pRFGetStimImageFromStimfile(path, verbose=0, disp=_quiet)
    N, H = centres.x.shape
    assert (N, H) == (80, 60)
    xs = -w / 2 + (np.arange(N) + 0.5) * w / N
    ys = -h / 2 + (np.arange(H) + 0.5) * h / H
    np.testing.assert_allclose(centres.x, np.broadcast_to(xs[:, None], (N, H)), rtol=0,
                               atol=1e-13)
    np.testing.assert_allclose(centres.y, np.broadcast_to(ys[None, :], (N, H)), rtol=0,
                               atol=1e-13)
    assert np.array_equal(centres.x[::-1, 0], -centres.x[:, 0])
    assert np.array_equal(centres.y[0, ::-1], -centres.y[0, :])
    assert S.stim_coordinates(centres) == S.PIXEL_CENTRES
    screen = S.MglScreen(N, H)
    screen.visual_angle_coordinates(float(myscreen.displayDistance),
                                    np.ravel(myscreen.displaySize))
    assert screen.device_width == pytest.approx(w, rel=1e-14)
    assert screen.device_height == pytest.approx(h, rel=1e-14)
    # MATLAB's grid
    mx = mcolon(-w / 2, w / (N - 1), w / 2).ravel()
    my = mcolon(-h / 2, h / (H - 1), h / 2).ravel()
    grids = [S.pRFGetStimImageFromStimfile(path, verbose=0, disp=_quiet, matlab=True),
             S.pRFGetStimImageFromStimfile(path, verbose=0, disp=_quiet, pixel_centres=False)]
    monkeypatch.setattr(S, "MATLAB_STIM_COORDINATES", True)
    grids.append(S.pRFGetStimImageFromStimfile(path, verbose=0, disp=_quiet))
    monkeypatch.setattr(S, "MATLAB_STIM_COORDINATES", False)
    for g in grids:
        assert np.array_equal(g.x[:, 0], mx) and np.array_equal(g.y[0, :], my)
        assert S.stim_coordinates(g) == S.MATLAB_GRID
        np.testing.assert_allclose(g.x[:5, 0] / centres.x[:5, 0], N / (N - 1), rtol=1e-14)
        np.testing.assert_allclose(g.y[0, :5] / centres.y[0, :5], H / (H - 1), rtol=1e-14)
        assert np.array_equal(g.t, centres.t)
    assert np.array_equal(grids[1].im, centres.im) and np.array_equal(grids[2].im, centres.im)
    # the conversions both ways
    device = S.device_size(myscreen, N, H)
    assert device == (screen.device_width, screen.device_height)
    assert np.array_equal(S.to_matlab_grid(centres, S.image_size(myscreen)).x, grids[0].x)
    np.testing.assert_allclose(S.to_matlab_grid(centres).x, grids[0].x, rtol=0, atol=1e-13)
    assert np.array_equal(S.to_pixel_centres(grids[0], device).x, centres.x)
    np.testing.assert_allclose(S.to_pixel_centres(grids[0]).x, centres.x, rtol=0, atol=1e-13)
    assert S.to_pixel_centres(centres) is centres and S.to_matlab_grid(grids[0]) is grids[0]


def test_coordinates_where_the_display_is_not_the_drawing(session, tmp_path):
    """A stimfile whose imageWidth x imageHeight are not what mgl's defaults draw on the
    reader's screen -- as the user's 7T session's (its display's calibration proportion 0.36
    without square pixels: 28.636 x 16.228 deg, the drawing 28.557 x 16.063) --: by default x / y
    are still the drawn pixels' centres, across the drawing's degrees (the image is the same);
    MATLAB's grid spans imageWidth x imageHeight, so that its values are the centres times
    N/(N-1) * imageWidth/deviceWidth."""
    v, _subject = session
    from mrpytools.io.matfile import savemat
    src = os.path.join(view_get(v, "homeDir"), "Etc", RET_STIMFILES[2][0])
    d = loadmat(src)
    ms = d["myscreen"].copy(deep=False)
    w0, h0 = float(ms.imageWidth), float(ms.imageHeight)
    ms.imageWidth, ms.imageHeight = w0 * 1.0028, h0 * 1.0103
    d["myscreen"] = ms
    path = str(tmp_path / "display.mat")
    savemat(path, {k: d[k] for k in ("myscreen", "task", "stimulus")})
    centres = S.pRFGetStimImageFromStimfile(path, verbose=0, disp=_quiet)
    grid = S.pRFGetStimImageFromStimfile(path, verbose=0, disp=_quiet, pixel_centres=False)
    N, H = centres.x.shape
    device = S.device_size(ms, N, H)
    assert device == pytest.approx((w0, h0), rel=1e-14)       # (the drawing: mgl's defaults)
    np.testing.assert_allclose(centres.x[:, 0], -w0 / 2 + (np.arange(N) + 0.5) * w0 / N, atol=1e-13)
    assert np.array_equal(grid.x[:, 0], mcolon(-ms.imageWidth / 2, ms.imageWidth / (N - 1),
                                               ms.imageWidth / 2).ravel())
    np.testing.assert_allclose(grid.x[:5, 0] / centres.x[:5, 0],
                               N / (N - 1) * float(ms.imageWidth) / device[0], rtol=1e-12)
    np.testing.assert_allclose(grid.y[0, :5] / centres.y[0, :5],
                               H / (H - 1) * float(ms.imageHeight) / device[1], rtol=1e-12)
    assert np.array_equal(grid.im, centres.im)


def test_stimfiles_hold_matlab_grid(session, tmp_path):
    """saveStimImage writes MATLAB's grid into the stimfile, as MATLAB saves it (no
    coordinates field); reading the stimfile back gives the drawn image's coordinates -- the
    centres by default, bit for bit, MATLAB's grid with matlab=True; a pRFStimImage that says it
    holds pixel centres (another program's) is taken at its word."""
    v, _subject = session
    src = os.path.join(view_get(v, "homeDir"), "Etc", RET_STIMFILES[2][0])
    copy = str(tmp_path / RET_STIMFILES[2][0])
    shutil.copyfile(src, copy)
    loaded = {k: val for k, val in loadmat(copy).items()}
    drawn = S.pRFGetStimImageFromStimfile(MatStruct(filename=copy, **loaded), verbose=0,
                                          disp=_quiet, saveStimImage=1, read_only=False)
    saved = loadmat(copy, variable_names=["pRFStimImage"])["pRFStimImage"]
    assert S.COORDINATES_FIELD not in saved
    w = float(loaded["myscreen"].imageWidth)
    assert np.array_equal(saved.x[:, 0], mcolon(-w / 2, w / 79, w / 2).ravel())
    again = S.pRFGetStimImageFromStimfile(copy, verbose=0, disp=_quiet)
    assert np.array_equal(again.x, drawn.x) and np.array_equal(again.y, drawn.y)
    assert np.array_equal(again.im, drawn.im)
    as_matlab = S.pRFGetStimImageFromStimfile(copy, verbose=0, disp=_quiet, matlab=True)
    assert np.array_equal(as_matlab.x, saved.x) and S.stim_coordinates(as_matlab) == S.MATLAB_GRID
    # (saveStimImageToStimfile given a struct at the centres: MATLAB's grid written)
    S.saveStimImageToStimfile(drawn, MatStruct(filename=copy, **loaded), disp=_quiet,
                              read_only=False)
    resaved = loadmat(copy, variable_names=["pRFStimImage"])["pRFStimImage"]
    assert np.array_equal(resaved.x, saved.x) and S.COORDINATES_FIELD not in resaved
    # (another program's pRFStimImage with x / y at the centres, saying so: kept so, and put on
    # MATLAB's grid with matlab=True)
    S.write_stim_image(copy, drawn)
    assert S.stim_coordinates(loadmat(copy)["pRFStimImage"]) == S.PIXEL_CENTRES
    kept = S.pRFGetStimImageFromStimfile(copy, verbose=0, disp=_quiet)
    assert np.array_equal(kept.x, drawn.x)
    assert np.array_equal(S.pRFGetStimImageFromStimfile(copy, verbose=0, disp=_quiet,
                                                        matlab=True).x, saved.x)


def test_fit_parameters_follow_the_grid(session, monkeypatch):
    """The subject's truth is defined at the drawn pixels (its responses: its pRFs on the
    reader's default grid, the pixel centres). The default fit returns it; the same data fitted
    on MATLAB's grid (stimulus.MATLAB_STIM_COORDINATES) give positions stretched by N/(N-1) --
    80/79 in x, 60/59 in y -- and widths between the two factors; setFitParams' stimExtents (and
    the x / y constraints from them) are the outermost pixel centres, MATLAB's +-w/2 on its grid
    (the same pixels), and pRF_elliptical's one-pixel floor is w/N against MATLAB's w/(N-1)."""
    v, subject = session
    truth = _truth(subject)
    lm = "levenberg-marquardt"
    d = D.pRF(v, _params(v, "Concatenation", algorithm=lm), n_workers=1, save=False)
    np.testing.assert_allclose(_by_voxel(d).T, truth, atol=RECOVERY_ATOL)
    w, h = retinotopy_image_size()
    np.testing.assert_allclose(np.ravel(d.paramsInfo.minParams)[:2],
                               [-w / 2 * 79 / 80, -h / 2 * 59 / 60], rtol=0, atol=0.051)
    assert S.stim_coordinates(np.ravel(d.stim)[0] if isinstance(d.stim, np.ndarray)
                              else d.stim[0]) == S.PIXEL_CENTRES
    monkeypatch.setattr(S, "MATLAB_STIM_COORDINATES", True)
    S.clear_stim_cache()
    dm = D.pRF(v, _params(v, "Concatenation", algorithm=lm), n_workers=1, save=False)
    fx, fy = 80 / 79, 60 / 59
    P = _by_voxel(dm).T
    np.testing.assert_allclose(P[:, 0], truth[:, 0] * fx, rtol=2e-3, atol=2e-3)
    np.testing.assert_allclose(P[:, 1], truth[:, 1] * fy, rtol=2e-3, atol=2e-3)
    ratio = P[:, 2] / truth[:, 2]
    assert np.all((ratio > fx - 2e-3) & (ratio < fy + 2e-3)), ratio
    _g, ci, stim, _ts = _scan_parts(v, "Concatenation")
    fp = MatStruct(stim=stim)
    assert M.stimulus_pixel(fp) == pytest.approx(w / 79, rel=1e-12)
    monkeypatch.setattr(S, "MATLAB_STIM_COORDINATES", False)
    S.clear_stim_cache()
    _g, ci, stim, _ts = _scan_parts(v, "Concatenation")
    assert M.stimulus_pixel(MatStruct(stim=stim)) == pytest.approx(w / 80, rel=1e-12)
    fp = MatStruct(stim=stim)
    F._stim_fields(fp)
    np.testing.assert_allclose(np.ravel(fp.stimExtents), [-w / 2 * 79 / 80, -h / 2 * 59 / 60,
                                                          w / 2 * 79 / 80, h / 2 * 59 / 60],
                               rtol=1e-14)


def test_stim_cache_keeps_the_grids_apart(session):
    """getStim's cache (MATLAB's global gpRFFitStimImage) keys the coordinates too: the pixel
    centres and MATLAB's grid of the same scan are never given for one another."""
    v, _subject = session
    g = view_get(v, "groupNum", "Raw")
    ci = D.first_fit_concat_info(v, 1, g)
    fp = MatStruct(verbose=0, concatInfo=ci)
    a = S.get_stim(v, 1, fp, group_num=g)
    b = S.get_stim(v, 1, fp, group_num=g, pixel_centres=False)
    c = S.get_stim(v, 1, fp, group_num=g)
    assert S.stim_coordinates(a[0]) == S.stim_coordinates(c[0]) == S.PIXEL_CENTRES
    assert S.stim_coordinates(b[0]) == S.MATLAB_GRID
    assert not np.array_equal(a[0].x, b[0].x) and np.array_equal(a[0].x, c[0].x)


def test_stim_cache_follows_the_stimfile_links(session):
    """The cache also keys the stimfiles the images are drawn from (not MATLAB's: its
    gpRFFitStimImage keys on the scan, so a link changed in the open window kept the old images
    until mrLoadRet restarted -- the review of tutorial 7, 2026-12-08): relinking a run to another
    stimfile draws that stimfile's images at the next call, and linking it back the first ones.
    (MATLAB's key, matlab=True, is not tried here: MATLAB's redraw stops on today's mglRetinotopy
    wedge stimfiles, which these imitate.)"""
    v, _subject = session
    g = view_get(v, "groupNum", "Raw")
    ci = D.first_fit_concat_info(v, 1, g)
    fp = MatStruct(verbose=0, concatInfo=ci)
    first = view_get(v, "auxParam", "stimFileName", 1, g)
    second = view_get(v, "auxParam", "stimFileName", 2, g)
    assert first and second and first != second
    try:
        a = S.get_stim(v, 1, fp, group_num=g)
        view_set(v, "auxParam", "stimFileName", second, 1, g)     # (run 1 now linked to run 2's)
        b = S.get_stim(v, 1, fp, group_num=g)
        assert not np.array_equal(a[0].im, b[0].im)               # (CW's images, then CCW's)
        view_set(v, "auxParam", "stimFileName", first, 1, g)
        c = S.get_stim(v, 1, fp, group_num=g)
        np.testing.assert_array_equal(a[0].im, c[0].im)
    finally:
        view_set(v, "auxParam", "stimFileName", first, 1, g)
        S.clear_stim_cache()


def _roi(v, name, rows):
    roi = MatStruct()
    roi.name = name
    roi.voxelSize = view_get(v, "scanVoxelSize", 1)
    roi.xform = view_get(v, "scanSform", 1)
    roi.coords = np.vstack([np.array([[r, 1, 1] for r in rows], float).T,
                            np.ones((1, len(rows)))])
    roi.color = "yellow"
    view_set(v, "newROI", roi)


def test_continue_follows_the_analysis_grid_and_merge_refuses_two(session, monkeypatch):
    """An analysis fitted on MATLAB's grid (made so by stimulus.MATLAB_STIM_COORDINATES; MATLAB's
    and the port's before 2026-12-08 alike: no coordinates field in its d.stim), continued with
    the defaults: its new voxels are fitted on its grid -- said once --, and the merged analysis
    holds every voxel on that grid; saveAnalysis' Merge refuses to join fits on the two grids
    (merge.StimGridMismatch), and a merge of fits on one grid goes on."""
    from mrpytools.plugins import pRFv2
    v, _subject = session
    pRFv2.register()
    view_set(v, "curGroup", "Concatenation")
    _roi(v, "first", [1, 2])
    params = _params(v, "Concatenation", prefitOnly=1.0)
    params.restrict = "ROI: first"
    params.saveName = "gridtest"
    monkeypatch.setattr(S, "MATLAB_STIM_COORDINATES", True)
    d1 = D.pRF(v, params, n_workers=1)
    monkeypatch.setattr(S, "MATLAB_STIM_COORDINATES", False)
    S.clear_stim_cache()
    assert MG.stim_grid_used(d1) == S.MATLAB_GRID
    a = view_get(v, "analysis")
    cont = a.params.copy(deep=False)
    cont.restrict = "None"
    cont.mergeAnalysis = True
    cell = np.empty((1, 1), dtype=object)
    cell[0, 0] = a.d[0, 0].linearCoords
    cont.computedVoxels = cell
    said = []
    mlr.warn = said.append
    d2 = D.pRF(v, cont, n_workers=1)
    grid = [w for w in said if w.startswith("(pRF) Continuing analysis 'gridtest'")]
    assert len(grid) == 1 and "MATLAB's stimulus grid" in grid[0], said
    assert MG.stim_grid_used(d2) == S.MATLAB_GRID
    merged = view_get(v, "analysis").d[0, 0]
    assert sorted(np.ravel(merged.linearCoords)) == list(range(1, len(VOXELS) + 1))
    assert MG.stim_grid_used(merged) == S.MATLAB_GRID
    # the merge itself: fits on two grids refused, on one joined
    centred = d2.copy(deep=False)
    stims = d2.stim if isinstance(d2.stim, list) else list(np.ravel(d2.stim, order="F"))
    centred.stim = [S.to_pixel_centres(s) for s in stims]
    with pytest.raises(MG.StimGridMismatch, match="two grids"):
        MG.check_models(a.params, cont, [a.d[0, 0]], [centred])
    MG.check_models(a.params, cont, [a.d[0, 0]], [d2])
    # the grid as the files keep it: the continued analysis' file MATLAB's, a new analysis' the
    # drawn centres (d.stim's coordinates field saved and read back)
    pdir = os.path.join(view_get(v, "homeDir"), "Concatenation", "pRFAnal")
    saved = loadmat(os.path.join(pdir, "gridtest.mat"))["gridtest"]
    assert MG.stim_grid_used(saved.d[0, 0]) == S.MATLAB_GRID
    params = _params(v, "Concatenation", prefitOnly=1.0)
    params.saveName = "gridnew"
    D.pRF(v, params, n_workers=1)
    saved = loadmat(os.path.join(pdir, "gridnew.mat"))["gridnew"]
    assert MG.stim_grid_used(saved.d[0, 0]) == S.PIXEL_CENTRES


# ----------------------------------------------------------------------------------------------
# (c) prefitOnly's r2 (tutorial 7, 2026-12-08)
# ----------------------------------------------------------------------------------------------
def _prefit_only_run(v, group, rf_type, matlab, n_workers):
    """The driver's prefit-only run of scan 1 of ``group`` with ``rf_type`` and
    levenberg-marquardt: (r2 overlay, d.r, params), the voxels in the scan's order."""
    d = D.pRF(v, _params(v, group, rfType=rf_type, algorithm="levenberg-marquardt",
                         prefitOnly=1.0), n_workers=n_workers, save=False, matlab=matlab)
    order = np.argsort(np.ravel(d.linearCoords))
    lin = np.ravel(np.asarray(d.linearCoords, int))[order] - 1
    return _overlay(v, "r2")[lin], np.asarray(d.r, float)[order], _by_voxel(d)


def test_prefit_only_r2_through_the_driver(session, monkeypatch):
    """A prefit-only run (the driver, in worker processes and in the computing thread) reports
    what the fit reports at each voxel's prefit point: on the concatenation (concatTSeries'
    defaults -- 'Detrend and highpass', the percent signal: values around 1) the r2 overlay is the
    correlation of the model there (getModelResponse) with the voxel's series, squared, and d.r
    each run's correlation; with matlab=True MATLAB's maxr^2 -- that r2 times
    sum((t-mean(t)).^2)/sum(t.^2) of the voxel's series, here ~1e-4 -- and maxr in every run's
    column of d.r (MATLAB's ``r(i,:) = fit.r``). The prefit points are the same (both runs on
    MATLAB's stimulus grid, stimulus.MATLAB_STIM_COORDINATES; the matlab=True run's stimulus read
    as by default otherwise: MATLAB's own redraw of these stimfiles stops at today's wedge masks,
    test_matlab_gaussian_model_is_nan; models whose files drop the junk frames by MATLAB's rules
    too: gaussian-css on the concatenation of raw runs -- pRF_gaussian.m's MATLAB model is NaN
    there, pRF_gaussianhdr.m's stops at run 2 --, gaussian-hdr on the raw scan, whose junk frames
    pRF_css.m's rule does not drop in the first call). On Raw scan 1, a single scan (its series
    made mean 0 by percentTSeries), the two r2 agree to rounding."""
    v, _subject = session
    monkeypatch.setattr(S, "MATLAB_STIM_COORDINATES", True)
    real_get_stim = S.get_stim
    monkeypatch.setattr(S, "get_stim", lambda *a, matlab=False, **k: real_get_stim(*a, **k))
    _g, _ci, _stim, ts = _scan_parts(v, "Concatenation")
    factor = np.sum((ts - ts.mean(axis=1, keepdims=True)) ** 2, axis=1) / np.sum(ts ** 2, axis=1)
    assert np.allclose(ts.mean(axis=1), 1.0, atol=1e-6) and np.all(factor < 1e-3)
    r2, r, params = _prefit_only_run(v, "Concatenation", "gaussian-css", False, 1)
    r2m, rm, paramsm = _prefit_only_run(v, "Concatenation", "gaussian-css", True, 2)
    np.testing.assert_array_equal(params, paramsm)
    # the default: the fit's r2 and per-run r at the point (the model as getModelResponse gives it)
    a = view_get(v, "analysis")
    first = F.pRFFit(None, 1, [], [], [], stim=M.prepare_stim(_stim, double=True), concatInfo=_ci,
                     concatInfoIsOwn=True, fitTypeParams=a.params.pRFFit, returnPrefit=True,
                     framePeriod=RET_TR, junkFrames=0.0, disp=_quiet, warn=_quiet)
    rt = np.asarray(_ci.runTransition, int).reshape(-1, 2)
    for k in range(len(VOXELS)):
        m = F.pRFFit(None, 1, k + 1, 1, 1, stim=first.stim, concatInfo=first.concatInfo,
                     fitTypeParams=a.params.pRFFit, getModelResponse=1,
                     params=params[:, k].reshape(1, -1), tSeries=ts[k], framePeriod=RET_TR,
                     junkFrames=0.0, paramsInfo=first.paramsInfo, disp=_quiet, warn=_quiet)
        model = np.ravel(m.modelResponse)
        corr = np.corrcoef(model, ts[k])[0, 1]
        assert 0.3 < corr < 1 and r2[k] == pytest.approx(corr ** 2, rel=1e-9), (k, corr, r2[k])
        runs = [np.corrcoef(model[i - 1:j], ts[k][i - 1:j])[0, 1] for i, j in rt]
        np.testing.assert_allclose(r[k], runs, rtol=1e-9)
    # MATLAB's: the same correlation scaled by the series' centred over uncentred sum of squares
    np.testing.assert_allclose(r2m, r2 * factor, rtol=1e-5)
    assert np.all(rm == rm[:, :1]) and np.allclose(rm[:, 0] ** 2, r2m, rtol=1e-12)
    # a single scan: the series pRFFit compares is made mean 0 by percentTSeries -- over the
    # file's 168 frames, before the 8 junk frames are dropped: its mean is then near 0 only --,
    # so MATLAB's r2 is the fit's to within that (here < 1 %)
    s2, _r, sp = _prefit_only_run(v, "Raw", "gaussian-hdr", False, 1)
    s2m, _rm, spm = _prefit_only_run(v, "Raw", "gaussian-hdr", True, 1)
    np.testing.assert_array_equal(sp, spm)
    n = len(VOXELS)
    raw = D.read_voxels(view_get(v, "tseriesPath", 1, view_get(v, "groupNum", "Raw")),
                        np.arange(1, n + 1), np.ones(n), np.ones(n))
    t = np.array([F.percent_tseries_linear(row)[RET_JUNK:] for row in raw])
    f1 = np.sum((t - t.mean(axis=1, keepdims=True)) ** 2, axis=1) / np.sum(t ** 2, axis=1)
    assert np.all((0.99 < f1) & (f1 < 1))
    np.testing.assert_allclose(s2m, s2 * f1, rtol=1e-5)
    assert np.all(s2 > 0.9)


# ----------------------------------------------------------------------------------------------
# (d) gaussian-css that runs off on a voxel without a response: quiet (tutorial 7, 2026-12-08)
# ----------------------------------------------------------------------------------------------
#: points where the nelder-mead gaussian-css fits of the noise series below ran (seeds 60 and 3, in
#: the sandbox: their ends, and beyond the first): models whose values' squares overflow (finite,
#: up to ~1e306 and ~1e182), and one that is NaN after the filter's FFT (an exponent of 900)
RUNAWAY = ([1.780769, 0.004515, 0.287941, 553.858], [-4.560716, -7.104123, 3.406652, 72.357065],
           [1.780769, 0.004515, 0.287941, 900.0])


def test_css_runaway_on_a_null_voxel_is_quiet(session):
    """gaussian-css with nelder-mead on voxels without a response -- noise processed as the
    concatenation processes the data (as tutorial 7's tests make null voxels) --: the exponent runs
    off (to hundreds), the model's sums of squares overflow or the filter's FFT gives Inf / NaN,
    and the fit says no RuntimeWarning (2026-12-08: models.corr's and applyConcatFiltering's
    floating-point exceptions quiet, as their results are handled -- the numbers are those of
    before, bit for bit: an errstate changes none; tutorial 7 found such fits printing eight kinds
    of warning). The evaluations at two such ends (RUNAWAY) go through the overflowing paths on
    any platform: getModelResidual there is quiet too, its objective NaN or its model's squares
    beyond float64."""
    import warnings
    import test_tutorials as TT
    v, _subject = session
    _g, ci, stim, _ts = _scan_parts(v, "Concatenation")
    ftp = _ftp(rfType="gaussian-css", algorithm="nelder-mead", quickPrefit=0.0)
    op = M.prepare_stim(stim)
    first = F.pRFFit(None, 1, [], [], [], stim=op, concatInfo=ci, concatInfoIsOwn=True,
                     fitTypeParams=ftp, returnPrefit=True, framePeriod=RET_TR, junkFrames=0.0,
                     disp=_quiet, warn=_quiet)
    filters = [TT._hipass(N_KEPT, RET_TR, 0.01)] * 4
    for seed in (60, 3):
        e = np.random.default_rng(seed).normal(size=(1, 4 * RET_FRAMES))
        runs = [120 + e[:, k * RET_FRAMES:(k + 1) * RET_FRAMES] for k in range(4)]
        series = TT._concat_runs(runs, filters, RET_JUNK)[0]
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            fit = F.pRFFit(None, 1, 1.0, 1.0, 1.0, stim=op, concatInfo=first.concatInfo,
                           prefit=first.prefit, fitTypeParams=ftp, tSeries=series.reshape(-1, 1),
                           framePeriod=RET_TR, junkFrames=0.0, paramsInfo=first.paramsInfo,
                           disp=_quiet, warn=_quiet)
        assert fit is not None and fit.r2 < 0.05, (seed, fit.r2)
    # the overflowing evaluations themselves
    fp = MatStruct()
    for k, val in ftp.items():
        fp[k] = val
    fp.stim = op.stim
    fp.concatInfo = first.concatInfo.copy(deep=False)
    fp.framePeriod = RET_TR
    fp.optimDisplay = "off"
    fp.dispFit = 0
    F.set_fit_params(fp, disp=_quiet)
    ctx = F._Ctx(False, _quiet, _quiet, None)
    ctx.given_op = op
    for P in RUNAWAY:
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            _none, model, _rf, _r = F.get_model_residual(np.array(P), None, fp, True, ctx=ctx)
            res, _m, _rf, _r = F.get_model_residual(np.array(P), series, fp, ctx=ctx)
        with np.errstate(all="ignore"):                 # (the model before its scaling)
            loud = not np.all(np.isfinite(model)) or not np.isfinite(np.sum(model ** 2))
        assert loud, P                                  # (the paths that used to warn)
        assert np.isnan(res) or abs(res) <= 1
