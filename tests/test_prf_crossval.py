"""Tests of analysis/prf/crossval.py -- cross-validation of pRF models across runs
(notes/08_prf_model_comparison.md; the user's decisions of 2026-12-04; the review fixes of
2026-12-04):

1. run labels -- from stimfiles (mglRetinotopy's stimulus type and directions, a bar run's
   width: synthetic stimfile structs, and his session's stimfiles when it is connected), the
   image fallback, explicit labels first;
2. stratified folds -- his 4 + 4 layout (the folds {1, 5}, {2, 6}, {3, 7}, {4, 8}; at k = 2
   {1, 3, 5, 7}, {2, 4, 6, 8}), 12 and 16 bar runs in 4 direction groups with 2 ring and 2 wedge
   runs, type-level balance (the review's k = 2 / 3 / 4 layouts whose wedge or ring runs the
   label-level key held out together, and randomized layouts), the balance report, explicit folds
   validated;
3. sub-concatenations -- the concatInfo's fields, the shared frames, the full concatenation's
   model time course (pinned to pRFFit's getModelResponse on the full concatenation) restricted
   to some runs equal to theirs, bit for bit (every rfType, both hrfTypes, single and double
   products, junk frames, high-pass filters and projections per run), and to rounding where the
   runs' time steps differ; every fold's training runs and each held-out run alone against
   pRFFit's getModelResponse on those runs as a concatenation of their own (built here, not by
   crossval), bit for bit, with junk frames, projections and per-run time steps; fit.model_context
   without a precision or power given: pRFFit's own choices (fit_in_double, DOG_CSS_LITERAL_POWER);
4. the training amplitude: beta*m + offset equals pRFFit's getModelResponse (getModelResidual's
   scaleAndOffset at the fitted parameters), bit for bit -- with and without hipassfilter (the
   percentTSeries of the training frames); beta clipped at 0 (cvR2 0, cvr NaN where every fold's
   beta is 0);
5. no leakage: changing a held-out run's data, its stimulus, or its concatInfo entries
   (hipassfilter, projection, junkFrames, totalJunkedFrames) leaves every trained parameter,
   hrfIndex, beta and the training prefit unchanged, bit for bit;
6. the scores against a hand computation; noise-free voxels: cvR2 near 1 for the true model,
   CSS beats the linear Gaussian on CSS data; every rfType and both hrfTypes run (smoke);
   exploding held-out predictions flagged ('extreme', 'nonfinite'); combine_folds refuses a fold
   given twice or missing and folds of different plans;
7. the plan: memory per fold (his layout's numbers from the plan, the prefit's size before and
   after it is computed, release; evaluate the same after release), refusals, the FitPool with
   the fold's static data, pool.FitStatic (2 worker processes).

The synthetic experiment: a 21 x 21 pixel field of +-10 deg, TR 1.5 s; wedges (+1, -1) and
rings (+1, -1) of 28 frames, bar runs of 36 frames (4 directions, 8 steps, 4 blank frames each);
quickPrefit. Tolerances: bit for bit where the same computation is compared; 1e-10 relative for
the hand computations (sums in another order).
"""

import os

import numpy as np
import pytest

from mrpytools.analysis.prf import crossval as CV
from mrpytools.analysis.prf import fit as F
from mrpytools.analysis.prf import hrflibrary as HL
from mrpytools.analysis.prf import models as M
from mrpytools.io.matfile import MatStruct

TR = 1.5
LIB = HL.LIBRARY
NM, LM = "nelder-mead", "levenberg-marquardt"
FTP = dict(rfType="gaussian", betaEachScan=0, algorithm=NM, defaultConstraints=1, prefitOnly=0,
           quickPrefit=1, verbose=0, yFlipStimulus=0, xFlipStimulus=0, timeShiftStimulus=0,
           timelag=1.0, tau=0.6, exponent=6.0, diffOfGamma=0, amplitudeRatio=0.3, timelag2=2.0,
           tau2=1.2, exponent2=6.0, saveStimImage=0, recomputeStimImage=0, applyFiltering=1,
           stimImageDiffTolerance=5, dispFit=0.0, hrfType="canonical")
TRUTH = {"gaussian": [2.0, -3.0, 1.5], "gaussian-hdr": [2.0, -3.0, 1.5, 1.2, 0.7],
         "gaussian-css": [2.0, -3.0, 2.0, 0.5], "gaussian-diffs": [2.0, -3.0, 1.5, 2.5, 1.0, 0.3],
         "gaussian-divs": [2.0, -3.0, 1.5, 2.5, 0.5],
         "gaussian-DoG-CSS": [2.0, -3.0, 1.5, 3.0, 1.0, -0.2, 0.7],
         "divNorm": [2.0, -3.0, 1.5, 4.0, 1.0, 0.5, 10.0, 100.0],
         "gaussian-elliptical": [2.0, -3.0, 1.0, 2.0, 0.6],
         "divNorm-neural": [2.0, -3.0, 1.5, 4.0, 1.0, 0.5, 10.0, 100.0]}
LABELS = ["wedges(+1)", "wedges(-1)", "rings(+1)", "rings(-1)"] + ["bars(0,90,180,270)"] * 4


def ftp(**kw):
    d = dict(FTP)
    d.update(kw)
    return d


def quiet(_):
    pass


# ----------------------------------------------------------------------------------------------
# the synthetic experiment
# ----------------------------------------------------------------------------------------------
def grid(n=21, half=10.0):
    xs = np.linspace(-half, half, n)
    return np.meshgrid(xs, xs, indexing="ij")


def wedge_frames(X, Y, direction=1, steps=12, cycles=2, blank=4, width=90.0, radius=10.0):
    th = np.degrees(np.arctan2(Y, X)) % 360
    r = np.hypot(X, Y)
    frames = []
    for _c in range(cycles):
        for s in range(steps):
            a = (direction * s * 360.0 / steps) % 360
            d = (th - a + 180) % 360 - 180
            frames.append((np.abs(d) <= width / 2) & (r <= radius))
    frames += [np.zeros_like(X, bool)] * blank
    return np.stack(frames, axis=2)


def ring_frames(X, Y, direction=1, steps=8, cycles=3, blank=4, width=2.5, radius=10.0):
    r = np.hypot(X, Y)
    frames = []
    for _c in range(cycles):
        for s in range(steps):
            k = s if direction > 0 else steps - 1 - s
            r0 = k * radius / steps
            frames.append((r >= r0) & (r < r0 + width) & (r <= radius))
    frames += [np.zeros_like(X, bool)] * blank
    return np.stack(frames, axis=2)


def bar_frames(X, Y, angles=(0, 90, 180, 270), steps=8, blank=4, width=2.5, half=9.0):
    frames = []
    for a in angles:
        u = X * np.cos(np.radians(a)) + Y * np.sin(np.radians(a))
        for c in np.linspace(-half, half, steps):
            frames.append(np.abs(u - c) <= width / 2)
    frames += [np.zeros_like(X, bool)] * blank
    return np.stack(frames, axis=2)


def stim_struct(X, Y, im, dtype=np.float32, step=TR):
    n = im.shape[2]
    t = (np.arange(n) * step).reshape(1, -1)
    return MatStruct(x=X, y=Y, t=t, im=np.asfortranarray(im.astype(dtype)))


def hipass(n):
    """A frequency-domain high-pass filter as concatTSeries keeps one (the DC removed, the
    lowest frequency halved)."""
    f = np.ones(n)
    f[0] = 0.0
    f[1] = f[-1] = 0.5
    return f.reshape(1, -1)


def concat_info(stim, *, projection=False, junk=None, filters=True):
    """A concatenation's concatInfo as concatTSeries makes it and first_fit_concat_info passes it
    on (isConcat, totalJunkedFrames): run i has its stimulus' frames less ``junk[i]``."""
    n = len(stim)
    junk = np.zeros(n) if junk is None else np.asarray(junk, dtype=float)
    lens = [int(s.im.shape[2] - junk[k]) for k, s in enumerate(stim)]
    ends = np.cumsum(lens)
    rt = np.column_stack([ends - np.array(lens) + 1, ends]).astype(float)
    ci = MatStruct(n=float(n),
                   whichScan=np.concatenate([np.full(m, k + 1.0)
                                             for k, m in enumerate(lens)])[None],
                   whichVolume=np.concatenate([np.arange(1, m + 1.0) for m in lens])[None],
                   junkFrames=junk.reshape(1, -1).copy(), runTransition=rt,
                   filterType="Detrend and highpass", isConcat=True,
                   totalJunkedFrames=junk.reshape(1, -1).copy())
    if filters:
        hp = np.empty((1, n), dtype=object)
        for k, m in enumerate(lens):
            hp[0, k] = hipass(m)
        ci.hipassfilter = hp
    ci.filename = np.empty((1, n), dtype=object)
    for k in range(n):
        ci.filename[0, k] = "run%02d.nii" % (k + 1)
    if projection:
        rng = np.random.default_rng(5)
        proj = np.empty((1, n), dtype=object)
        for k, m in enumerate(lens):
            v = rng.standard_normal(m)
            proj[0, k] = MatStruct(sourceName="x", sourceMeanVector=(v / np.linalg.norm(v))[None])
        ci.projection = proj
    return ci


_EXPERIMENTS = {}


def experiment(dtype=np.float32):
    """Wedges +1/-1, rings +1/-1 and four bar runs (directions in four orders): (stim, concatInfo,
    labels); made once per precision."""
    if dtype not in _EXPERIMENTS:
        X, Y = grid()
        runs = [wedge_frames(X, Y, 1), wedge_frames(X, Y, -1), ring_frames(X, Y, 1),
                ring_frames(X, Y, -1)]
        for order in ((0, 90, 180, 270), (90, 180, 270, 0), (180, 270, 0, 90), (270, 0, 90, 180)):
            runs.append(bar_frames(X, Y, order))
        stim = [stim_struct(X, Y, im, dtype) for im in runs]
        _EXPERIMENTS[dtype] = (stim, concat_info(stim), list(LABELS))
    return _EXPERIMENTS[dtype]


def plan_for(rf_type="gaussian", hrf="canonical", alg=NM, *, stim=None, ci=None, folds=None,
             **kw):
    s, c, labels = experiment()
    return CV.prepare_cv(s if stim is None else stim, c if ci is None else ci,
                         ftp(rfType=rf_type, hrfType=hrf, algorithm=alg, **kw), folds,
                         labels=labels, frame_period=TR)


def voxel(plan, params, k=None, *, amplitude=2.0, noise=0.0, seed=0, offset=0.0):
    """A voxel's series over the full concatenation: the model of ``params`` (and library HRF
    ``k``) scaled to SD ``amplitude``, Gaussian noise of SD ``noise``, plus ``offset``."""
    m = plan.model_time_course(full_sub(plan), params, k)
    rng = np.random.default_rng(seed)
    return offset + amplitude * m / m.std() + noise * rng.standard_normal(m.size)


def full_sub(plan):
    """The whole concatenation as it is (its own concatInfo and operator, not a renumbered copy)."""
    n = plan.n_frames
    return CV.SubConcat(range(1, plan.n_runs + 1), plan.op, plan.concat_info,
                        np.arange(n), M.median(np.diff(np.ravel(plan.op.stim[0]["t"]))), True)


def own_concat_info(ci, runs):
    """Some runs of a concatenation as a concatenation of their own, built here from the fields
    the models read -- not by crossval.sub_concatenation: n, runTransition, whichScan,
    whichVolume, junkFrames, totalJunkedFrames, filterType, isConcat and the runs' hipassfilter
    and projection cells (as concatTSeries would make them for these runs alone)."""
    rt = np.asarray(ci.runTransition, dtype=float)
    lens = [int(rt[r - 1, 1] - rt[r - 1, 0] + 1) for r in runs]
    ends = np.cumsum(lens)
    out = MatStruct(n=float(len(runs)),
                    runTransition=np.column_stack([ends - np.array(lens) + 1, ends]).astype(float),
                    whichScan=np.concatenate([np.full(m, j + 1.0)
                                              for j, m in enumerate(lens)])[None],
                    whichVolume=np.concatenate([np.arange(1, m + 1.0) for m in lens])[None],
                    junkFrames=np.array([[float(np.ravel(ci.junkFrames)[r - 1]) for r in runs]]),
                    totalJunkedFrames=np.array([[float(np.ravel(ci.totalJunkedFrames)[r - 1])
                                                 for r in runs]]),
                    filterType=ci.filterType, isConcat=True)
    for name in ("hipassfilter", "projection"):
        if name in ci:
            cell = np.empty((1, len(runs)), dtype=object)
            for j, r in enumerate(runs):
                cell[0, j] = ci[name][0, r - 1]
            out[name] = cell
    return out


def frames_of(ci, runs):
    """The runs' frames (0-based) in the concatenation, from its runTransition."""
    rt = np.asarray(ci.runTransition, dtype=float)
    return np.concatenate([np.arange(int(rt[r - 1, 0]) - 1, int(rt[r - 1, 1])) for r in runs])


def prf_response(plan, stim, ci, runs, params, y, k=None):
    """pRFFit's getModelResponse for ``params`` (and library HRF ``k``) on the runs ``runs`` of a
    concatenation as a concatenation of their own: their stimulus structs (a plain list: pRFFit
    makes its own operator), :func:`own_concat_info`, their frames of the series ``y``."""
    extra = {} if k is None else {"hrfIndex": float(k)}
    return F.pRFFit(None, 1, 1.0, 1.0, 1.0, stim=[stim[r - 1] for r in runs],
                    concatInfo=own_concat_info(ci, runs), getModelResponse=1,
                    params=np.reshape(np.asarray(params, dtype=float), (1, -1)),
                    fitTypeParams=plan.fit_type_params, tSeries=y[frames_of(ci, runs)],
                    framePeriod=TR, junkFrames=0.0, paramsInfo=plan.params_info,
                    double=plan.double, disp=quiet, warn=quiet, **extra)


def scored(plan, params, y, k=None):
    """combine_folds of every fold's evaluation of ``params`` on the voxel series ``y`` (no fit:
    cheap scores)."""
    return CV.combine_folds([f.evaluate(y, params, k) for f in plan.folds])


# ----------------------------------------------------------------------------------------------
# 1. run labels
# ----------------------------------------------------------------------------------------------
def stimfile_struct(stim_type, direction=1, bar_angles=None, name="s.mat"):
    """A loaded stimfile as viewGet 'stimfile' gives it -- myscreen, task (a fixation task and
    mglRetinotopy's), stimulus -- with what the labels read."""
    ret = MatStruct(taskFilename="mglRetinotopy.m")
    if bar_angles is not None:
        ret.parameter = MatStruct(barAngle=np.asarray(bar_angles, dtype=float).reshape(1, -1))
    else:
        ret.parameter = MatStruct(default=1.0)
    return MatStruct(myscreen=MatStruct(stimfile=name),
                     task=[[MatStruct(taskFilename="fixStairInitTask.m")], [ret]],
                     stimulus=MatStruct(stimulusType=float(stim_type), direction=float(direction)))


def test_stimfile_labels():
    w = CV.stimfile_label(stimfile_struct(1, 1, name="a.mat"))
    assert w["type"] == "wedges" and w["directions"] == "+1" and w["key"] == "wedges(+1)"
    assert w["stimfile"] == "a.mat" and w["sequence"] is None
    assert CV.stimfile_label(stimfile_struct(2, -1))["key"] == "rings(-1)"
    b = CV.stimfile_label(stimfile_struct(3, 1, [-1, 135, 90, -1, 180, 225, 0, 270, 45, 315]))
    assert b["type"] == "bars" and b["directions"] == "0,45,90,135,180,225,270,315"
    assert b["sequence"][:3] == [-1.0, 135.0, 90.0] and b["key"].startswith("bars(0,45,")
    assert CV.stimfile_label(stimfile_struct(4, 1, [0, 180]))["key"] == "barsTask(0,180)"
    # no mglRetinotopy task, no stimulus type, an unreadable file: nothing said
    s = stimfile_struct(1)
    s.task = [[MatStruct(taskFilename="other.m")]]
    assert CV.stimfile_label(s) is None
    s = stimfile_struct(1)
    s.stimulus = MatStruct(direction=1.0)
    assert CV.stimfile_label(s) is None
    assert CV.stimfile_label("/nonexistent/stimfile.mat") is None


def test_stimfile_label_carries_a_bar_runs_width():
    """A bar run whose stimfile records stimulus.barWidth: the width is in the label's key and
    its own field -- runs of bars of different widths are different labels --; without it, and
    for wedges and rings whatever their stimulus struct holds, the label is as before."""
    angles = [-1, 135, 90, -1, 180, 225, 0, 270, 45, 315]
    plain = CV.stimfile_label(stimfile_struct(3, 1, angles))
    assert plain["key"] == "bars(0,45,90,135,180,225,270,315)" and plain["barWidth"] is None
    keys = []
    for width, text in ((1.25, "1.25"), (0.625, "0.625"), (2.5, "2.5"), (2.0, "2")):
        s = stimfile_struct(3, 1, angles)
        s.stimulus.barWidth = width
        b = CV.stimfile_label(s)
        assert b["key"] == "bars(0,45,90,135,180,225,270,315; width %s)" % text
        assert b["barWidth"] == width and isinstance(b["barWidth"], float)
        assert b["type"] == "bars" and b["directions"] == plain["directions"]
        assert b["sequence"] == plain["sequence"]
        assert CV.label_type(b["key"]) == "bars"
        keys.append(b["key"])
    assert len(set(keys)) == 4
    s = stimfile_struct(4, 1, [0, 180])
    s.stimulus.barWidth = np.array([[1.25]])                       # (as a MAT file may give it)
    assert CV.stimfile_label(s)["key"] == "barsTask(0,180; width 1.25)"
    # a width that is no number: as without one
    for none in (float("nan"), np.zeros((0, 0))):
        s = stimfile_struct(3, 1, angles)
        s.stimulus.barWidth = none
        b = CV.stimfile_label(s)
        assert b["key"] == plain["key"] and b["barWidth"] is None
    # wedges and rings: unchanged, also where the stimulus struct holds a barWidth
    for stype, key in ((1, "wedges(+1)"), (2, "rings(+1)")):
        s = stimfile_struct(stype, 1)
        s.stimulus.barWidth = 1.25
        w = CV.stimfile_label(s)
        assert w["key"] == key and w.get("barWidth") is None
    # through run_labels: the labels of runs of three widths differ, their type is one
    files = []
    for width in (0.625, 1.25, 2.5, 0.625):
        s = stimfile_struct(3, 1, angles)
        s.stimulus.barWidth = width
        files.append(s)
    labs = CV.run_labels(4, stimfiles=files)
    assert [lab["barWidth"] for lab in labs] == [0.625, 1.25, 2.5, 0.625]
    assert labs[0]["key"] == labs[3]["key"] and len({lab["key"] for lab in labs}) == 3
    assert {lab["type"] for lab in labs} == {"bars"}


def test_image_fallback_and_explicit_labels():
    stim, _ci, _labels = experiment()
    got = CV.image_labels(stim)
    assert [g["key"] for g in got] == ["unknown(28 frames)"] * 4 + ["unknown(36 frames)"] * 4
    assert [g["imageClass"] for g in got] == [1, 2, 3, 4, 5, 6, 7, 8]
    same = [stim[0], stim[4], stim[0]]                       # equal sequences: one class
    assert [g["imageClass"] for g in CV.image_labels(same)] == [1, 2, 1]
    files = [stimfile_struct(1, 1), None, stimfile_struct(2, 1)] + [None] * 5
    labs = CV.run_labels(stimfiles=files, stim=stim, labels={3: "special(x)"})
    assert [lab["source"] for lab in labs] == ["stimfile", "images", "explicit"] + ["images"] * 5
    assert labs[0]["key"] == "wedges(+1)" and labs[1]["key"] == "unknown(28 frames)"
    assert labs[2]["key"] == "special(x)" and labs[2]["type"] == "special"
    assert [lab["run"] for lab in labs] == list(range(1, 9))
    assert labs[0]["frames"] == 28 and labs[4]["imageClass"] == 5
    assert CV.run_labels(2)[0]["key"] == "unknown"
    with pytest.raises(ValueError):
        CV.run_labels(3, stim=stim)
    # the fallback stratifies like the stimfiles: one 28-frame and one 36-frame run per fold
    split = CV.stratified_folds(CV.run_labels(stim=stim), 4)
    assert split["folds"] == [[1, 5], [2, 6], [3, 7], [4, 8]]


def test_his_session_labels(prf_session_dir):
    """His Concatenation 1 (Raw 1-8): the stimfiles say wedges +1/-1, rings +1/-1 and four bar
    runs sweeping 0-315 degrees in 45-degree steps (each with two blanks, in its own order), all
    of one bar width, which their stimfiles record and the labels carry; the folds hold out one
    wedge/ring run and one bar run each. Read only."""
    from mrpytools.core.mlr import close_session, mlr, open_session
    from mrpytools.core.view import new_view, view_get
    old = mlr.read_only
    mlr.read_only = True
    open_session(prf_session_dir)
    mlr.read_only = True
    try:
        v = new_view()
        g = int(view_get(v, "groupNum", "Concatenation"))
        labs = CV.scan_run_labels(v, 1, g)
        raw = CV.scan_run_labels(v, 5, int(view_get(v, "groupNum", "Raw")))
    finally:
        close_session()
        mlr.read_only = old
    bars = "bars(0,45,90,135,180,225,270,315; width 3)"
    assert [lab["key"] for lab in labs] == ["wedges(+1)", "wedges(-1)", "rings(+1)",
                                           "rings(-1)"] + [bars] * 4
    assert [lab.get("barWidth") for lab in labs] == [None] * 4 + [3.0] * 4
    assert all(lab["source"] == "stimfile" for lab in labs)
    # the stimfiles of Raw 1-8 as the session's mrSession.mat links them (<date>_stim04.mat, ...)
    from _example_data import linked_stimfile
    linked = [os.path.basename(linked_stimfile(prf_session_dir, s, "Raw")) for s in range(1, 9)]
    assert [lab["stimfile"] for lab in labs] == linked
    assert [n.rsplit("_", 1)[-1] for n in linked] == ["stim%02d.mat" % i
                                                      for i in (4, 5, 6, 7, 9, 10, 11, 12)]
    assert labs[4]["sequence"] == [-1, 135, 90, -1, 180, 225, 0, 270, 45, 315]
    assert [lab["sequence"].count(-1) for lab in labs[4:]] == [2, 2, 2, 2]
    assert len(raw) == 1 and raw[0]["key"] == bars
    split = CV.stratified_folds(labs, 4)
    assert split["folds"] == [[1, 5], [2, 6], [3, 7], [4, 8]]
    rep = split["report"]
    assert rep["balanced"] and rep["groups"][bars]["missingFromTraining"] == []
    assert all(t["missingFromTraining"] == [] for t in rep["types"].values())


# ----------------------------------------------------------------------------------------------
# 2. stratified folds
# ----------------------------------------------------------------------------------------------
def test_folds_his_layout():
    split = CV.stratified_folds(LABELS, 4)
    assert split["k"] == 4 and split["folds"] == [[1, 5], [2, 6], [3, 7], [4, 8]]
    assert split["train"][0] == [2, 3, 4, 6, 7, 8]
    rep = split["report"]
    assert rep["balanced"] and rep["even"] and rep["complete"] and rep["typeComplete"]
    assert rep["groups"]["wedges(+1)"]["missingFromTraining"] == [1]
    assert rep["groups"]["rings(-1)"]["missingFromTraining"] == [4]
    assert rep["groups"]["bars(0,90,180,270)"]["perFold"] == [1, 1, 1, 1]
    assert rep["types"]["wedges"]["perFold"] == [1, 1, 0, 0]
    assert rep["folds"][2]["testLabels"] == ["rings(+1)", "bars(0,90,180,270)"]
    assert all(t["missingFromTraining"] == [] for t in rep["types"].values())
    assert "fold 1 holds out runs 1, 5: wedges(+1); bars(0,90,180,270)" in rep["text"]
    assert rep["text"].splitlines()[-1].startswith("  balanced: ")
    # split-half: his folds there too
    assert CV.stratified_folds(LABELS, 2)["folds"] == [[1, 3, 5, 7], [2, 4, 6, 8]]
    # by stimulus type only: the same folds
    types = [CV.label_type(lab) for lab in LABELS]
    assert CV.stratified_folds(types, 4)["folds"] == split["folds"]
    # deterministic, whatever the order the labels' runs come in
    mixed = ["bars(a)", "wedges", "bars(a)", "rings", "bars(a)", "wedges", "bars(a)", "rings"]
    f = CV.stratified_folds(mixed, 4)["folds"]
    for fold in f:
        assert sorted(mixed[r - 1][:4] for r in fold) in (["bars", "wedg"], ["bars", "ring"])


def test_folds_spread_bar_widths():
    """12 bar runs of three widths, four runs each, interleaved: the labels carry the widths
    (stimfile_label), so each of 4 stratified folds holds out one run of every width, and every
    width is in every training set."""
    widths = [0.625, 1.25, 2.5, 0.625, 2.5, 0.625, 1.25, 2.5, 0.625, 1.25, 2.5, 1.25]
    labels = ["bars(0,45,90,135,180,225,270,315; width %g)" % w for w in widths]
    split = CV.stratified_folds(labels, 4)
    assert split["k"] == 4 and sorted(r for f in split["folds"] for r in f) == list(range(1, 13))
    for fold in split["folds"]:
        assert sorted(widths[r - 1] for r in fold) == [0.625, 1.25, 2.5]
    rep = split["report"]
    assert rep["balanced"] and len(rep["groups"]) == 3
    assert all(g["perFold"] == [1, 1, 1, 1] and g["missingFromTraining"] == []
               for g in rep["groups"].values())
    assert rep["types"]["bars"]["perFold"] == [3, 3, 3, 3]
    # the same from run_labels dicts (key and type), and deterministic
    dicts = [{"run": i, "type": "bars", "key": lab} for i, lab in enumerate(labels, 1)]
    assert CV.stratified_folds(dicts, 4)["folds"] == split["folds"]
    # without the widths in the labels (one label): folds by run number, which do not spread them
    plain = CV.stratified_folds(["bars(0,45,90,135,180,225,270,315)"] * 12, 4)["folds"]
    assert plain == [[1, 5, 9], [2, 6, 10], [3, 7, 11], [4, 8, 12]]
    assert any(len({widths[r - 1] for r in fold}) < 3 for fold in plain)
    # three folds: still as even as possible -- one or two runs of each width per fold
    for fold in CV.stratified_folds(labels, 3)["folds"]:
        counts = [sum(1 for r in fold if widths[r - 1] == w) for w in (0.625, 1.25, 2.5)]
        assert len(fold) == 4 and set(counts) <= {1, 2}


@pytest.mark.parametrize("n_bars", [12, 16])
def test_folds_many_bar_runs(n_bars):
    """12 or 16 bar runs in 4 direction groups, 2 ring and 2 wedge runs: every fold holds out
    the same number of runs (+-1), every direction group is in every training set and spread
    evenly, every stimulus type in every training set."""
    groups = ["bars(0,180)", "bars(45,225)", "bars(90,270)", "bars(135,315)"]
    labels = ["wedges(+1)", "rings(+1)"] + [groups[i % 4] for i in range(n_bars)] \
        + ["wedges(-1)", "rings(-1)"]
    split = CV.stratified_folds(labels, 4)
    sizes = [len(f) for f in split["folds"]]
    assert max(sizes) - min(sizes) <= 1 and sum(sizes) == len(labels)
    rep = split["report"]
    assert rep["balanced"], rep["text"]
    for g in groups:
        assert rep["groups"][g]["missingFromTraining"] == []
        per = rep["groups"][g]["perFold"]
        assert max(per) - min(per) <= 1 and sum(per) == n_bars // 4
    for single in ("wedges(+1)", "wedges(-1)", "rings(+1)", "rings(-1)"):
        assert len(rep["groups"][single]["missingFromTraining"]) == 1
    assert all(t["missingFromTraining"] == [] for t in rep["types"].values())
    # each fold holds out one wedge or ring run
    for f in split["folds"]:
        assert sum(labels[r - 1].startswith(("wedges", "rings")) for r in f) == 1


def _type_gaps(labels, folds):
    """The stimulus types with two runs or more that some fold holds out whole."""
    types = [CV.label_type(lab) for lab in labels]
    gaps = []
    for t in dict.fromkeys(types):
        runs = [i + 1 for i, x in enumerate(types) if x == t]
        if len(runs) >= 2 and any(set(runs) <= set(f) for f in folds):
            gaps.append(t)
    return gaps


def test_folds_type_level_balance():
    """The review's layouts whose wedge (or ring) runs, different labels of one type, the
    label-level key held out together: the type's count breaks the ties, so every type with two
    runs or more is in every training set; the label-level folds, given explicitly, are reported
    as not balanced."""
    bars = "bars(0,90,180,270)"
    cases = [  # (labels, k, the folds the label-level key gave, the folds now)
        (["wedges(+1)", "rings(+1)", "wedges(-1)", "rings(-1)"] + [bars] * 4, 2,
         [[1, 3, 5, 7], [2, 4, 6, 8]], [[1, 4, 5, 7], [2, 3, 6, 8]]),
        (["wedges(+1)", "rings(+1)", "rings(-1)", "wedges(-1)"] + [bars] * 6, 3,
         [[1, 4, 5, 8], [2, 6, 9], [3, 7, 10]], [[1, 5, 8], [2, 4, 6, 9], [3, 7, 10]]),
        (["bars(g0)", "bars(g1)", "bars(g2)", "rings(-1)", "bars(g3)", "bars(g0)", "bars(g2)",
          "wedges(+1)", "bars(g1)", "wedges(-1)", "rings(+1)"], 4,
         [[1, 3, 8], [2, 4, 11], [5, 9], [6, 7, 10]], [[1, 3, 8], [2, 4], [5, 9, 11], [6, 7, 10]])]
    for labels, k, old, new in cases:
        split = CV.stratified_folds(labels, k)
        assert split["folds"] == new, (k, split["folds"])
        rep = split["report"]
        assert rep["balanced"] and rep["even"] and rep["typeComplete"], rep["text"]
        assert _type_gaps(labels, new) == []
        bad = CV.stratified_folds(labels, folds=old)["report"]
        assert _type_gaps(labels, old) and bad["even"] and bad["complete"]
        assert not bad["typeComplete"] and not bad["balanced"]
        assert bad["text"].splitlines()[-1] == ("  not balanced: a stimulus type with two runs "
                                                "or more missing from a training set")


def test_folds_type_level_balance_randomized():
    """Shuffled layouts -- 4 to 16 bar runs in 1, 2 or 4 direction groups, plus wedge/ring
    singletons (two of one type, one of each, or all four) -- at k = 2, 3, 4: every plan balanced
    (each label spread evenly, every label and type with two runs or more in every training set),
    whatever the order of the runs."""
    rng = np.random.default_rng(20261204)
    singles = (["wedges(+1)", "wedges(-1)"], ["wedges(+1)", "rings(+1)"],
               ["wedges(+1)", "wedges(-1)", "rings(+1)", "rings(-1)"])
    for k in (2, 3, 4):
        for _ in range(400):
            n_groups = int(rng.choice([1, 2, 4]))
            labels = ["bars(g%i)" % rng.integers(n_groups) for _ in range(rng.integers(4, 17))]
            labels += list(singles[rng.integers(3)])
            rng.shuffle(labels)
            split = CV.stratified_folds(labels, k)
            rep = split["report"]
            assert rep["balanced"] and _type_gaps(labels, split["folds"]) == [], (k, labels)
            for g in rep["groups"].values():
                assert max(g["perFold"]) - min(g["perFold"]) <= 1


def test_explicit_folds_validated():
    split = CV.stratified_folds(LABELS, folds=[[1, 2, 5, 6], [3, 4, 7, 8]])
    assert split["k"] == 2 and split["train"] == [[3, 4, 7, 8], [1, 2, 5, 6]]
    rep = split["report"]
    assert rep["groups"]["wedges(+1)"]["missingFromTraining"] == [1]
    assert rep["groups"]["bars(0,90,180,270)"]["perFold"] == [2, 2] and rep["complete"]
    # (by label complete -- the singletons are missing from one training set each --, but both
    # wedge runs are held out together: the type is missing from fold 1's training set)
    assert rep["types"]["wedges"]["missingFromTraining"] == [1]
    assert rep["types"]["rings"]["missingFromTraining"] == [2]
    assert not rep["typeComplete"] and not rep["balanced"]
    assert "stimulus types missing from training sets: wedges (fold 1); rings (fold 2)" \
        in rep["text"]
    for bad in ([[1, 2, 3], [3, 4, 5, 6, 7, 8]],             # run 3 twice
                [[1, 2], [3, 4, 5, 6, 7]],                   # run 8 missing
                [[1, 2, 3, 4, 5, 6, 7, 8]],                  # one fold
                [[], [1, 2, 3, 4, 5, 6, 7, 8]],              # an empty test set, a full one
                [[1, 2, 9], [3, 4, 5, 6, 7, 8]],             # run 9 does not exist
                [[1.5, 2], [3, 4, 5, 6, 7, 8]],              # not a run number
                [[1, np.inf], [2, 3, 4, 5, 6, 7, 8]],        # (was an OverflowError)
                [[1, np.nan], [2, 3, 4, 5, 6, 7, 8]],
                [["a", 1], [2, 3, 4, 5, 6, 7, 8]]):
        with pytest.raises(ValueError):
            CV.stratified_folds(LABELS, folds=bad)
    with pytest.raises(ValueError):
        CV.stratified_folds(LABELS, 1)
    with pytest.raises(ValueError):
        CV.stratified_folds(LABELS[:3], 4)
    # leave-one-run-out
    assert CV.stratified_folds(LABELS, 8)["folds"] == [[r] for r in range(1, 9)]


# ----------------------------------------------------------------------------------------------
# 3. sub-concatenations
# ----------------------------------------------------------------------------------------------
def test_sub_concatenation_fields():
    stim, _ci, _labels = experiment()
    ci = concat_info(stim, projection=True, junk=[0, 1, 0, 2, 0, 0, 3, 0])
    op = M.prepare_stim(stim)
    sub = CV.sub_concatenation(op, ci, [7, 2, 4])
    assert sub.runs == (2, 4, 7)
    c = sub.concat_info
    lens = [27, 26, 33]
    assert c.n == 3.0 and c.runTransition.tolist() == [[1, 27], [28, 53], [54, 86]]
    assert c.whichScan.tolist() == [[1.0] * 27 + [2.0] * 26 + [3.0] * 33]
    assert c.whichVolume.ravel().tolist() == [float(v) for m in lens for v in range(1, m + 1)]
    assert c.junkFrames.tolist() == [[1.0, 2.0, 3.0]] and c.totalJunkedFrames.tolist() == \
        [[1.0, 2.0, 3.0]]
    assert list(c.filename.ravel()) == ["run02.nii", "run04.nii", "run07.nii"]
    for j, r in enumerate((2, 4, 7)):
        assert c.hipassfilter[0, j] is ci.hipassfilter[0, r - 1]
        assert c.projection[0, j] is ci.projection[0, r - 1]
        assert np.shares_memory(sub.stim.matrix(j + 1), op.matrix(r))
    assert c.cvRuns.tolist() == [[2.0, 4.0, 7.0]] and c.isConcat is True
    assert c.filterType == ci.filterType
    rt = ci.runTransition
    want = np.concatenate([np.arange(rt[r - 1, 0] - 1, rt[r - 1, 1]) for r in (2, 4, 7)])
    np.testing.assert_array_equal(sub.frames, want)
    assert sub.n_frames == 86 and sub.time_step == TR and sub.same_grid
    # the full concatenation's whichScan and whichVolume give the same frames
    np.testing.assert_array_equal(np.ravel(ci.whichVolume)[sub.frames], np.ravel(c.whichVolume))
    # a double operator on single frames: the double copies shared too
    opd = M.prepare_stim(stim, double=True)
    subd = CV.sub_concatenation(opd, ci, [3])
    assert subd.stim.double and np.shares_memory(subd.stim.matrix(1), opd.matrix(3))
    for bad in ([], [0], [9], [2, 2]):
        with pytest.raises(ValueError):
            CV.sub_concatenation(op, ci, bad)


CONSISTENCY = [(rf, hrf, alg) for rf in M.RF_TYPES for hrf in ("canonical", LIB)
               for alg in (NM, LM) if not (rf == "gaussian-hdr" and hrf == LIB)]


def test_sub_concatenation_model_is_the_full_one_restricted():
    """The full concatenation's model time course restricted to the runs S equals S's
    sub-concatenation's bit for bit -- every rfType, both hrfTypes, single (nelder-mead) and
    double (levenberg-marquardt) stimulus products, a concatenation whose runs have junk frames
    (the models drop totalJunkedFrames(i); with matlab=True their files' own junkFrames(i) or
    totalJunkedFrames(i), equal here), high-pass filters and
    projections: each run's piece is computed alone, from the same arrays (the runs share the
    grid and the time step here). The full concatenation's model is pinned to pRFFit's own
    getModelResponse (its scaleAndOffset to a series, bit for bit), so that the comparison is not
    of the module with itself only (the sub-concatenations are pinned to pRFFit on the runs
    alone by test_folds_against_prffit_on_the_runs_alone)."""
    stim, _ci, _labels = experiment()
    junk = [0, 1, 0, 2, 0, 0, 3, 0]
    ci = concat_info(stim, projection=True, junk=junk)
    subsets = ([2, 3, 4, 6, 7, 8], [4, 8], [1], [5, 6, 7])
    for rf, hrf, alg in CONSISTENCY:
        plan = CV.prepare_cv(stim, ci, ftp(rfType=rf, hrfType=hrf, algorithm=alg),
                             folds=[[1, 5], [2, 6], [3, 7], [4, 8]], labels=LABELS,
                             frame_period=TR)
        k = 7 if hrf == LIB else None
        full = plan.model_time_course(full_sub(plan), TRUTH[rf], k)
        assert full.size == plan.n_frames and np.all(np.isfinite(full)) and full.std() > 0
        y = 3.0 + full / full.std() + 0.2 * np.random.default_rng(6).standard_normal(full.size)
        ref = prf_response(plan, stim, ci, range(1, 9), TRUTH[rf], y, k)
        np.testing.assert_array_equal(M.scale_and_offset(full, y)[0], np.ravel(ref.modelResponse),
                                      err_msg=(rf, hrf, alg))
        for runs in subsets:
            sub = CV.sub_concatenation(plan.op, ci, runs)
            got = plan.model_time_course(sub, TRUTH[rf], k)
            np.testing.assert_array_equal(got, full[sub.frames], err_msg=(rf, hrf, alg, runs))


def test_folds_against_prffit_on_the_runs_alone():
    """Every fold's training amplitude and each held-out run's prediction against pRFFit's
    getModelResponse on those runs as a concatenation of their own -- the stimulus structs as a
    plain list (pRFFit's own operator) and a concatInfo built here (own_concat_info), not by
    crossval --, bit for bit: beta*m + offset on the training runs, and scaleAndOffset of each
    held-out run's m (as evaluate made it) to its series; each held-out series as pRFFit treats
    it. Runs with junk frames, projections and their own time steps (a held-out run is predicted
    alone, with its own step: pRFFit on that run alone does the same), every rfType (both
    precisions, the library for half of them)."""
    X, Y = grid()
    base, _ci, _labels = experiment()
    stim = [stim_struct(X, Y, np.asarray(s.im), step=TR - 2.4e-6 * (k % 3))
            for k, s in enumerate(base)]
    ci = concat_info(stim, projection=True, junk=[0, 1, 0, 2, 0, 0, 3, 0])
    cases = [("gaussian", "canonical", NM), ("gaussian-css", LIB, LM), ("divNorm", LIB, NM),
             ("gaussian-elliptical", "canonical", LM), ("gaussian-DoG-CSS", LIB, NM),
             ("gaussian-diffs", "canonical", NM), ("gaussian-divs", LIB, LM),
             ("gaussian-hdr", "canonical", LM), ("divNorm-neural", LIB, LM)]
    assert {c[0] for c in cases} == set(M.RF_TYPES)
    for rf, hrf, alg in cases:
        plan = CV.prepare_cv(stim, ci, ftp(rfType=rf, hrfType=hrf, algorithm=alg),
                             folds=[[1, 5], [2, 6], [3, 7], [4, 8]], labels=LABELS,
                             frame_period=TR)
        k = 7 if hrf == LIB else None
        y = voxel(plan, TRUTH[rf], k, noise=0.3, seed=1, offset=3.0)
        for fold in plan.folds:
            res = fold.evaluate(y, TRUTH[rf], k, return_series=True)
            assert res["beta"] > 0
            ref = prf_response(plan, stim, ci, fold.train_runs, TRUTH[rf], y, k)
            m_tr = plan.model_time_course(fold.train, TRUTH[rf], k)
            np.testing.assert_array_equal(
                np.column_stack([m_tr, np.ones(m_tr.size)]) @ np.array([res["beta"],
                                                                        res["offset"]]),
                np.ravel(ref.modelResponse), err_msg=(rf, fold.index))
            for run in res["runs"]:
                ref = prf_response(plan, stim, ci, [run["run"]], TRUTH[rf], y, k)
                np.testing.assert_array_equal(run["y"], np.ravel(ref.tSeries))
                np.testing.assert_array_equal(M.scale_and_offset(run["m"], run["y"])[0],
                                              np.ravel(ref.modelResponse),
                                              err_msg=(rf, run["run"]))
                assert run["flag"] is None and 0 < run["peakRatio"] < 2


def test_sub_concatenation_with_other_time_steps():
    """Runs whose stimulus times step differently (his runs' frame grabs: 1.49996954 to
    1.49997193 s): pRFFit samples the HRF at its first run's step, so a sub-concatenation that
    does not start with run 1 differs from the full concatenation's restricted model at the level
    of the steps' difference -- recorded in its time_step; each held-out run uses its own."""
    X, Y = grid()
    base, _ci, _labels = experiment()
    stim = [stim_struct(X, Y, np.asarray(s.im), step=TR - 2.4e-6 * (k % 3))
            for k, s in enumerate(base)]
    ci = concat_info(stim)
    plan = CV.prepare_cv(stim, ci, ftp(), folds=[[1, 5], [2, 6], [3, 7], [4, 8]], labels=LABELS,
                         frame_period=TR)
    full = plan.model_time_course(full_sub(plan), TRUTH["gaussian"])
    sub = plan.folds[0].train                              # runs 2, 3, 4, 6, 7, 8
    assert sub.time_step == M.median(np.diff(np.ravel(stim[1].t))) != TR
    got = plan.model_time_course(sub, TRUTH["gaussian"])
    diff = np.max(np.abs(got - full[sub.frames])) / np.max(np.abs(full))
    assert 0 < diff < 1e-5, diff
    assert plan.folds[0].tests[0].time_step == TR          # (run 1 alone: its own step)


def test_model_context_defaults_are_prffits_choices(monkeypatch):
    """fit.model_context without ``double`` / ``literal_power`` takes pRFFit's own choices, bit
    for bit: the precision fit.fit_in_double gives -- double for levenberg-marquardt (single with
    fit.MATLAB_LM_SINGLE or matlab), single for nelder-mead -- and pRF_DoG_CSS's power as
    models.DOG_CSS_LITERAL_POWER says; explicit values are taken as given. (Before 2026-12-16
    the defaults were single and the signed power: a levenberg-marquardt time course 3e-8
    relative away from pRFFit's.)"""
    _stim, ci, _labels = experiment()

    def mtc(plan, params, **kw):
        mc = F.model_context(plan.op, ci, plan.fit_type_params, plan.params_info,
                             frame_period=TR, **kw)
        return F.model_time_course(mc, params)
    g = TRUTH["gaussian"]
    lm = plan_for("gaussian", alg=LM)
    double, single = mtc(lm, g, double=True), mtc(lm, g, double=False)
    assert not np.array_equal(double, single)          # (else this would prove nothing)
    np.testing.assert_array_equal(mtc(lm, g), double)
    np.testing.assert_array_equal(mtc(lm, g, matlab=True), mtc(lm, g, matlab=True, double=False))
    monkeypatch.setattr(F, "MATLAB_LM_SINGLE", True)
    np.testing.assert_array_equal(mtc(lm, g), single)
    np.testing.assert_array_equal(mtc(lm, g, double=True), double)
    monkeypatch.setattr(F, "MATLAB_LM_SINGLE", False)
    nm = plan_for("gaussian", alg=NM)
    np.testing.assert_array_equal(mtc(nm, g), mtc(nm, g, double=False))
    dog = plan_for("gaussian-DoG-CSS", alg=NM, diffOfGamma=1.0)
    d = TRUTH["gaussian-DoG-CSS"]
    signed, literal = mtc(dog, d, literal_power=False), mtc(dog, d, literal_power=True)
    assert np.isnan(literal).any() and not np.isnan(signed).any()
    np.testing.assert_array_equal(mtc(dog, d), signed)
    monkeypatch.setattr(M, "DOG_CSS_LITERAL_POWER", True)
    np.testing.assert_array_equal(mtc(dog, d), literal)
    np.testing.assert_array_equal(mtc(dog, d, literal_power=False), signed)


# ----------------------------------------------------------------------------------------------
# 4. the training amplitude
# ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("rf_type,hrf,alg", [("gaussian", "canonical", NM),
                                             ("gaussian-css", LIB, NM),
                                             ("divNorm", LIB, LM)])
def test_beta_is_scale_and_offset_at_the_fit(rf_type, hrf, alg):
    """beta*m + offset on the training runs is pRFFit's getModelResponse there -- getModelResidual's
    scaleAndOffset of the training series at the fitted params and hrfIndex --, bit for bit."""
    plan = plan_for(rf_type, hrf, alg)
    k = 5 if hrf == LIB else None
    y = voxel(plan, TRUTH[rf_type], k, noise=0.3, seed=2, offset=4.0)
    fold = plan.folds[1].prepare()
    got = fold.fit(y)
    res = fold.evaluate(y, got["params"], got["hrfIndex"], got["r2"])
    assert res["trainR2"] == got["r2"] and (got["hrfIndex"] is None) == (hrf != LIB)
    m = plan.model_time_course(fold.train, got["params"], got["hrfIndex"])
    extra = {} if got["hrfIndex"] is None else {"hrfIndex": got["hrfIndex"]}
    ref = F.pRFFit(None, 1, 1.0, 1.0, 1.0, stim=fold.train.stim,
                   concatInfo=fold.first.concatInfo, getModelResponse=1,
                   params=got["params"].reshape(1, -1), fitTypeParams=plan.fit_type_params,
                   tSeries=fold.train_series(y), framePeriod=TR, junkFrames=0.0,
                   paramsInfo=fold.first.paramsInfo, double=plan.double, disp=quiet, warn=quiet,
                   **extra)
    design = np.column_stack([m, np.ones(m.size)])
    np.testing.assert_array_equal(design @ np.array([res["beta"], res["offset"]]),
                                  np.ravel(ref.modelResponse))
    scaled, _resid = M.scale_and_offset(m, fold.train_series(y))
    np.testing.assert_array_equal(scaled, np.ravel(ref.modelResponse))
    assert res["beta"] > 0 and abs(res["offset"] - 4.0) < 0.2


def test_beta_clipped_at_zero():
    """A voxel whose training series anti-correlates with the fold's model: beta 0 (pRFv2's
    max(beta(1),0)), so the prediction is each held-out run's mean: R2 0 there. In every fold:
    cvR2 0 and cvr NaN (a correlation with predictions that are all 0 -- kept so, documented),
    the per-run r (of the unscaled m) still negative."""
    plan = plan_for()
    y = -voxel(plan, TRUTH["gaussian"])
    fold = plan.folds[0]
    res = fold.evaluate(y, TRUTH["gaussian"])
    assert res["beta"] == 0.0
    for run in res["runs"]:
        assert run["SSres"] == run["SStot"] and run["R2"] == 0.0 and run["r"] < -0.99
        assert np.isnan(run["peakRatio"]) and run["flag"] is None
    out = scored(plan, TRUTH["gaussian"], y)
    assert all(f["beta"] == 0.0 for f in out["folds"])
    assert out["cvR2"] == 0.0 and np.isnan(out["cvr"]) and out["nFlagged"] == 0
    assert all(r["r"] < -0.99 for r in out["runs"])


# ----------------------------------------------------------------------------------------------
# 5. no leakage
# ----------------------------------------------------------------------------------------------
def test_no_leakage_of_held_out_runs():
    """With the GLMsingle library (the joint prefit, the HRF chosen on the training runs):
    replacing fold 1's held-out runs' data changes no trained parameter, hrfIndex, beta or
    offset -- only the held-out scores --; replacing their stimulus changes nothing of the
    training prefit or the fit, bit for bit; the prefit has the training frames only."""
    plan = plan_for("gaussian-css", LIB)
    fold = plan.folds[0]                                    # holds out runs 1 and 5
    y = voxel(plan, TRUTH["gaussian-css"], 11, noise=0.4, seed=3)
    fold.prepare()
    pre = fold.first.prefit.modelResponse
    assert pre.shape[0] == HL.LIBRARY_SIZE and pre.shape[2] == fold.train.n_frames
    a = fold.voxel(y)
    y2 = y.copy()
    rng = np.random.default_rng(9)
    for r in fold.test_runs:
        fr = plan.run_frames[r - 1]
        y2[fr] = 5.0 * rng.standard_normal(fr.size)
    b = fold.voxel(y2)
    np.testing.assert_array_equal(a["params"], b["params"])
    for key in ("hrfIndex", "beta", "offset", "trainR2"):
        assert a[key] == b[key], key
    assert all(ra["SSres"] != rb["SSres"] for ra, rb in zip(a["runs"], b["runs"]))
    # the held-out runs' stimulus scrambled: the training prefit and the fit are the same
    stim, ci, _labels = experiment()
    stim2 = list(stim)
    for r in fold.test_runs:
        im = np.asarray(stim[r - 1].im)
        stim2[r - 1] = stim_struct(np.asarray(stim[r - 1].x), np.asarray(stim[r - 1].y),
                                   (rng.random(im.shape) > 0.5))
    plan2 = plan_for("gaussian-css", LIB, stim=stim2, ci=ci)
    fold2 = plan2.folds[0].prepare()
    np.testing.assert_array_equal(fold2.first.prefit.modelResponse, pre)
    c = fold2.voxel(y)
    np.testing.assert_array_equal(c["params"], a["params"])
    assert c["hrfIndex"] == a["hrfIndex"] and c["beta"] == a["beta"]
    # ... while the held-out predictions are the scrambled stimulus' own
    assert c["runs"][0]["SSres"] != a["runs"][0]["SSres"]


def test_no_leakage_through_held_out_concat_info():
    """Fold 1 holds out runs 1 and 5: changing run 1's concatInfo entries -- its hipassfilter,
    projection, junkFrames and totalJunkedFrames (its stimulus given two more frames, which the
    junk frames drop, so that its length in the concatenation stays the same) -- changes nothing
    the fold trains (its training concatInfo, the training prefit, params, hrfIndex, beta,
    offset, trainR2: bit for bit) and changes run 1's prediction (run 5's stays the same)."""
    X, Y = grid()
    stim, _ci, _labels = experiment()
    ci = concat_info(stim, projection=True)
    stim2 = list(stim)
    im1 = np.asarray(stim[0].im)
    stim2[0] = stim_struct(X, Y, np.concatenate([np.ones(im1.shape[:2] + (2,), bool), im1 > 0],
                                                axis=2))
    ci2 = MatStruct({key: value for key, value in ci.items()})
    hp = ci.hipassfilter.copy()
    f1 = np.ravel(hp[0, 0]).copy()
    f1[1:4] = 0.0
    f1[-3:] = 0.0
    hp[0, 0] = f1.reshape(1, -1)
    ci2.hipassfilter = hp
    pj = ci.projection.copy()
    v = np.random.default_rng(11).standard_normal(28)
    pj[0, 0] = MatStruct(sourceName="x", sourceMeanVector=(v / np.linalg.norm(v))[None])
    ci2.projection = pj
    for name in ("junkFrames", "totalJunkedFrames"):
        jf = np.asarray(ci[name], dtype=float).copy()
        jf[0, 0] = 2.0
        ci2[name] = jf
    plans = [CV.prepare_cv(s, c, ftp(rfType="gaussian-css", hrfType=LIB),
                           folds=[[1, 5], [2, 6], [3, 7], [4, 8]], labels=LABELS,
                           frame_period=TR) for s, c in ((stim, ci), (stim2, ci2))]
    a_fold, b_fold = (p.folds[0].prepare() for p in plans)
    for name in CV.PER_RUN_FIELDS:
        if name in a_fold.train.concat_info:
            ta, tb = a_fold.train.concat_info[name], b_fold.train.concat_info[name]
            for x, z in zip(np.ravel(ta), np.ravel(tb)):
                assert x is z or np.array_equal(np.asarray(x), np.asarray(z)), name
    np.testing.assert_array_equal(a_fold.first.prefit.modelResponse,
                                  b_fold.first.prefit.modelResponse)
    y = voxel(plans[0], TRUTH["gaussian-css"], 11, noise=0.4, seed=3)
    a, b = a_fold.voxel(y), b_fold.voxel(y)
    np.testing.assert_array_equal(a["params"], b["params"])
    for key in ("hrfIndex", "beta", "offset", "trainR2"):
        assert a[key] == b[key], key
    assert a["runs"][0]["SSres"] != b["runs"][0]["SSres"]          # run 1: its own entries
    assert a["runs"][1]["SSres"] == b["runs"][1]["SSres"]          # run 5: untouched


# ----------------------------------------------------------------------------------------------
# 6. the scores
# ----------------------------------------------------------------------------------------------
def test_scores_against_a_hand_computation():
    """The scores' arithmetic by hand -- beta, offset, SSres, SStot, R2, r, peakRatio, cvR2, cvr,
    per type -- from the module's model time courses, which
    test_folds_against_prffit_on_the_runs_alone pins to pRFFit's getModelResponse on the runs
    alone."""
    plan = plan_for()
    y = voxel(plan, TRUTH["gaussian"], noise=0.5, seed=4, offset=-2.0)
    P = np.array([2.3, -2.6, 1.9])                          # not the truth: imperfect predictions
    results = [f.evaluate(y, P) for f in plan.folds]
    all_yc, all_m, ss_res, ss_tot = [], [], 0.0, 0.0
    for fold, res in zip(plan.folds, results):
        m_tr = plan.model_time_course(fold.train, P)
        y_tr = y[fold.train.frames]
        coef = np.linalg.lstsq(np.column_stack([m_tr, np.ones(m_tr.size)]), y_tr, rcond=None)[0]
        b = max(coef[0], 0.0)
        assert res["beta"] == pytest.approx(b, rel=1e-10)
        assert res["offset"] == pytest.approx(coef[1], rel=1e-10, abs=1e-12)
        for sub, run in zip(fold.tests, res["runs"]):
            yr = y[sub.frames]
            mr = plan.model_time_course(sub, P)
            yc = yr - yr.mean()
            sr = np.sum((yr - (b * mr + yr.mean())) ** 2)
            st = np.sum(yc ** 2)
            assert run["run"] == sub.runs[0] and run["n"] == yr.size
            assert run["SSres"] == pytest.approx(sr, rel=1e-10)
            assert run["SStot"] == pytest.approx(st, rel=1e-10)
            assert run["R2"] == pytest.approx(1 - sr / st, rel=1e-9)
            assert run["r"] == pytest.approx(np.corrcoef(yr, mr)[0, 1], rel=1e-10)
            assert run["peakRatio"] == pytest.approx(np.abs(mr).max() / np.abs(m_tr).max(),
                                                     rel=1e-9)
            assert run["flag"] is None
            all_yc.append(yc)
            all_m.append(b * mr)                           # (cvr: the folds' predictions)
            ss_res += sr
            ss_tot += st
    out = CV.combine_folds(results)
    assert out["cvR2"] == pytest.approx(1 - ss_res / ss_tot, rel=1e-10)
    assert out["cvr"] == pytest.approx(np.corrcoef(np.concatenate(all_yc),
                                                   np.concatenate(all_m))[0, 1], rel=1e-10)
    assert out["nFrames"] == plan.n_frames and [r["run"] for r in out["runs"]] == list(range(1, 9))
    assert out["nFlagged"] == 0 and out["flaggedRuns"] == out["extremeRuns"] == []
    assert 0.3 < out["cvR2"] < 0.99
    # per stimulus type: that type's runs pooled
    for t, runs in (("wedges", [1, 2]), ("rings", [3, 4]), ("bars", [5, 6, 7, 8])):
        sel = [r for r in out["runs"] if r["run"] in runs]
        want = 1 - sum(r["SSres"] for r in sel) / sum(r["SStot"] for r in sel)
        assert out["byType"][t]["runs"] == runs
        assert out["byType"][t]["cvR2"] == pytest.approx(want, rel=1e-12)
    assert set(out["byLabel"]) == set(LABELS)
    # with the series asked for: y, m and yhat of each held-out run
    one = plan.folds[2].evaluate(y, P, return_series=True)["runs"][1]
    np.testing.assert_array_equal(one["y"], y[plan.run_frames[6]])
    assert one["yhat"].shape == one["m"].shape == one["y"].shape


def test_series_without_hipassfilter_converted_per_frames_given():
    """A concatenation without hipassfilter (pRFFit converts such a series with percentTSeries):
    the held-out run's series is converted alone, as a one-run sub-concatenation's; the training
    amplitude against pRFFit's getModelResponse on the training runs alone (its own percentTSeries
    of the raw training frames), each held-out run against pRFFit on that run alone, bit for
    bit."""
    stim, _ci, _labels = experiment()
    ci = concat_info(stim, filters=False)
    plan = CV.prepare_cv(stim, ci, ftp(), labels=LABELS, frame_period=TR)
    raw = 1000.0 + 10.0 * voxel(plan, TRUTH["gaussian"], noise=0.2)
    fold = plan.folds[3]
    res = fold.evaluate(raw, TRUTH["gaussian"], return_series=True)
    for sub, run in zip(fold.tests, res["runs"]):
        np.testing.assert_array_equal(run["y"], F.percent_tseries_linear(raw[sub.frames]))
    np.testing.assert_array_equal(CV.treated_series(raw[:5], plan.concat_info),
                                  F.percent_tseries_linear(raw[:5]))
    assert res["beta"] > 0 and all(run["R2"] > 0.9 for run in res["runs"])
    ref = prf_response(plan, stim, ci, fold.train_runs, TRUTH["gaussian"], raw)
    m_tr = plan.model_time_course(fold.train, TRUTH["gaussian"])
    np.testing.assert_array_equal(
        np.column_stack([m_tr, np.ones(m_tr.size)]) @ np.array([res["beta"], res["offset"]]),
        np.ravel(ref.modelResponse))
    for run in res["runs"]:
        ref = prf_response(plan, stim, ci, [run["run"]], TRUTH["gaussian"], raw)
        np.testing.assert_array_equal(run["y"], np.ravel(ref.tSeries))
        np.testing.assert_array_equal(M.scale_and_offset(run["m"], run["y"])[0],
                                      np.ravel(ref.modelResponse))


def test_noise_free_true_model_and_a_wrong_one():
    """Noise-free voxels: the true model's cvR2 is 1 to the optimizer's tolerance (the Gaussian on
    Gaussian data, CSS on CSS data); on CSS data with a compressive exponent the linear Gaussian
    -- a wrong model here -- predicts worse on every held-out run."""
    pg = plan_for("gaussian")
    pc = plan_for("gaussian-css")
    g = CV.cv_voxel(pg, voxel(pg, TRUTH["gaussian"]))
    assert g["cvR2"] > 0.9999 and g["cvr"] > 0.9999 and not g["failedFolds"]
    for f in g["folds"]:
        np.testing.assert_allclose(f["params"], TRUTH["gaussian"], atol=2e-3)
    y = voxel(pc, [0.5, 0.5, 3.0, 0.25])
    css = CV.cv_voxel(pc, y)
    lin = CV.cv_voxel(pg, y)
    assert css["cvR2"] > 0.995 and css["cvR2"] - lin["cvR2"] > 0.05, (css["cvR2"], lin["cvR2"])
    assert [r["run"] for r in css["runs"]] == [r["run"] for r in lin["runs"]] == list(range(1, 9))
    assert all(c["R2"] > w["R2"] for c, w in zip(css["runs"], lin["runs"]))
    assert set(css["byType"]) == set(lin["byType"]) == {"wedges", "rings", "bars"}
    assert all(css["byType"][t]["cvR2"] > lin["byType"][t]["cvR2"] for t in css["byType"])


SMOKE = [(rf, hrf) for rf in M.RF_TYPES for hrf in ("canonical", LIB)
         if not (rf == "gaussian-hdr" and hrf == LIB)]


@pytest.mark.parametrize("rf_type,hrf", SMOKE)
def test_every_rftype_and_hrftype_runs(rf_type, hrf):
    """Every rfType with both hrfTypes (gaussian-hdr: canonical only), two folds,
    levenberg-marquardt (a good fit quickly): finite scores, the library's hrfIndex per fold."""
    plan = plan_for(rf_type, hrf, LM, folds=[[1, 2, 5, 6], [3, 4, 7, 8]])
    k = 9 if hrf == LIB else None
    out = CV.cv_voxel(plan, voxel(plan, TRUTH[rf_type], k, noise=0.1))
    assert np.isfinite(out["cvR2"]) and out["cvR2"] > 0.9, out["cvR2"]
    assert np.isfinite(out["cvr"]) and len(out["folds"]) == 2 and len(out["runs"]) == 8
    for f in out["folds"]:
        assert f["params"].size == np.size(plan.params_info.initParams)
        assert (f["hrfIndex"] is not None) == (hrf == LIB)
        if hrf == LIB:
            assert 1 <= f["hrfIndex"] <= 20


def test_failed_fold_gives_nan():
    """A NaN in run 1's frames: the folds that train on run 1 get no fit (pRFFit abandons a
    series with a NaN), the fold that holds it out scores it NaN; the voxel's cvR2 is NaN."""
    plan = plan_for()
    y = voxel(plan, TRUTH["gaussian"])
    y[plan.run_frames[0][3]] = np.nan
    out = CV.cv_voxel(plan, y)
    assert out["failedFolds"] == [2, 3, 4] and not out["folds"][0]["failed"]
    assert np.isnan(out["cvR2"]) and np.isnan(out["cvr"])
    assert [r["run"] for r in out["runs"]] == list(range(1, 9))
    assert np.isnan(out["runs"][0]["SSres"]) and np.isfinite(out["runs"][4]["SSres"])
    assert np.isnan(out["runs"][1]["R2"]) and out["runs"][1]["n"] == 28
    assert all(np.isnan(v["cvR2"]) for v in out["byType"].values())


def test_exploding_prediction_flagged():
    """A held-out run whose prediction explodes (its stimulus driven 100 times harder than any
    training run: the model peaks there at ~100 times its training peak) is flagged 'extreme'
    with its peakRatio, one whose prediction is not finite (a NaN pixel in its stimulus)
    'nonfinite'; combine_folds lists them."""
    X, Y = grid()
    stim, ci, labels = experiment()
    y = voxel(plan_for(), TRUTH["gaussian"], noise=0.3, seed=5)
    hot = list(stim)
    hot[0] = stim_struct(X, Y, 100.0 * np.asarray(stim[0].im))
    plan = CV.prepare_cv(hot, ci, ftp(), labels=labels, frame_period=TR)
    out = scored(plan, TRUTH["gaussian"], y)
    run1 = out["runs"][0]
    assert run1["flag"] == "extreme" and 50 < run1["peakRatio"] < 200 and run1["R2"] < -100
    assert out["flaggedRuns"] == out["extremeRuns"] == [1] and out["nFlagged"] == 1
    assert out["nonFiniteRuns"] == [] and np.isfinite(out["cvR2"]) and out["cvR2"] < -100
    assert all(r["flag"] is None for r in out["runs"][1:])
    im = np.asarray(stim[0].im).copy()
    im[3, 4, 5] = np.nan
    bad = list(stim)
    bad[0] = stim_struct(X, Y, im)
    plan_nan = CV.prepare_cv(bad, ci, ftp(), labels=labels, frame_period=TR)
    res = plan_nan.folds[0].evaluate(y, TRUTH["gaussian"])
    assert res["runs"][0]["flag"] == "nonfinite" and np.isnan(res["runs"][0]["SSres"])
    assert res["runs"][1]["flag"] is None and np.isfinite(res["runs"][1]["R2"])
    # (the other folds train on run 1: its NaN makes their beta NaN, every prediction
    # non-finite -- they are taken from the clean plan here, the same folds)
    clean = plan_for()
    nan_out = CV.combine_folds([res] + [f.evaluate(y, TRUTH["gaussian"])
                                        for f in clean.folds[1:]])
    assert nan_out["nonFiniteRuns"] == [1] and np.isnan(nan_out["cvR2"])
    assert plan_nan.folds[1].evaluate(y, TRUTH["gaussian"])["runs"][0]["flag"] == "nonfinite"


def test_combine_folds_requires_each_run_once():
    """combine_folds refuses what is not one plan's folds each once: a fold given twice (it would
    count its runs twice: 320 frames for a 256-frame concatenation), a fold missing, folds of
    two plans, a result whose runs are not its fold's held-out runs, nothing."""
    plan = plan_for()
    y = voxel(plan, TRUTH["gaussian"], noise=0.3, seed=2)
    rr = [f.evaluate(y, TRUTH["gaussian"]) for f in plan.folds]
    assert CV.combine_folds(rr)["nFrames"] == plan.n_frames
    assert CV.combine_folds(rr[::-1])["cvR2"] == CV.combine_folds(rr)["cvR2"]
    with pytest.raises(ValueError, match="given twice"):
        CV.combine_folds(rr + [rr[0]])
    with pytest.raises(ValueError, match="held out by none"):
        CV.combine_folds(rr[:3])
    other = plan_for(folds=[[1, 5], [2, 6], [3, 8], [4, 7]])
    with pytest.raises(ValueError, match="run 8 is held out twice"):
        CV.combine_folds(rr[:2] + [other.folds[2].evaluate(y, TRUTH["gaussian"]), rr[3]])
    half = plan_for(folds=[[1, 2, 5, 6], [3, 4, 7, 8]])
    with pytest.raises(ValueError, match="given twice"):
        CV.combine_folds(rr[:2] + [half.folds[1].evaluate(y, TRUTH["gaussian"])])
    tampered = dict(rr[0], runs=rr[0]["runs"][:1])
    with pytest.raises(ValueError, match="lists runs"):
        CV.combine_folds([tampered] + rr[1:])
    with pytest.raises(ValueError):
        CV.combine_folds([])
    # a failed fold is a result like any other: listed, its runs NaN
    out = CV.combine_folds([plan.folds[0].failed()] + rr[1:])
    assert out["failedFolds"] == [1] and np.isnan(out["cvR2"]) and len(out["runs"]) == 8


# ----------------------------------------------------------------------------------------------
# 7. the plan
# ----------------------------------------------------------------------------------------------
def test_memory_per_fold_and_release():
    """The prefit's size per fold before it is computed (and once computed: the same), release
    and prepare again (the same fit), evaluate the same after release (it needs no prefit: the
    FitPool loop releases the fold before evaluating); his layout's numbers from a plan of his
    run lengths (4 x 168 + 4 x 143 frames: 933 training frames a fold)."""
    plan = plan_for("gaussian", LIB)
    rep = plan.memory_report()
    T = plan.n_frames - (28 + 36)
    for row in rep["folds"]:
        assert row["trainFrames"] == T and row["gridPoints"] == 196 and row["hrfs"] == 20
        assert row["prefitBytes"] == 20 * 196 * T * 4 and not row["computed"]
    assert rep["maxBytes"] == 20 * 196 * T * 4 and rep["totalBytes"] == 4 * rep["maxBytes"]
    fold = plan.folds[0].prepare()
    got = fold.memory()
    assert got["computed"] and got["actualBytes"] == got["prefitBytes"]
    assert fold.first.prefit.modelResponse.dtype == np.float32
    y = voxel(plan, TRUTH["gaussian"], 3)
    a = fold.voxel(y)
    fold.release()
    assert not fold.prepared and fold.first is None and not fold.memory()["computed"]
    after = fold.evaluate(y, a["params"], a["hrfIndex"], a["trainR2"])
    for key in ("beta", "offset", "hrfIndex"):
        assert after[key] == a[key], key
    for ra, rb in zip(a["runs"], after["runs"]):
        assert ra == rb
    with pytest.raises(RuntimeError):
        fold.fit(y)
    b = fold.prepare().voxel(y)
    np.testing.assert_array_equal(a["params"], b["params"])
    assert a["beta"] == b["beta"]
    canon = plan_for("gaussian").folds[0].memory()
    assert canon["prefitBytes"] == 196 * T * 8 and canon["hrfs"] is None
    full = plan_for("gaussian", LIB, quickPrefit=0).folds[0].memory()
    assert full["gridPoints"] == 7623
    # his session's layout -- wedge/ring runs of 168 frames, bar runs of 143 (a 5 x 5 field
    # here: the prefit's size does not depend on the grid) -- with the library's full prefit:
    # 0.57 GB a fold, 2.28 GB all four; canonical 57 MB; quickPrefit 15 MB
    X5, Y5 = grid(5, 10.0)
    his = [stim_struct(X5, Y5, np.zeros((5, 5, 168), bool)) for _ in range(4)] + \
        [stim_struct(X5, Y5, np.zeros((5, 5, 143), bool)) for _ in range(4)]
    for s in his:
        s.im[2, 2, ::3] = 1.0
    his_ci = concat_info(his)
    rows = {}
    for name, kw in (("library", dict(hrfType=LIB, quickPrefit=0)), ("canonical",
                                                                       dict(quickPrefit=0)),
                     ("quick", dict(hrfType=LIB, quickPrefit=1))):
        his_plan = CV.prepare_cv(his, his_ci, ftp(**kw), labels=LABELS, frame_period=TR)
        assert [list(f.test_runs) for f in his_plan.folds] == [[1, 5], [2, 6], [3, 7], [4, 8]]
        rows[name] = his_plan.memory_report()
    lib = rows["library"]
    assert {r["trainFrames"] for r in lib["folds"]} == {933}
    assert lib["maxBytes"] == 568980720 and lib["totalBytes"] == 4 * 568980720
    assert "one fold at a time: 0.57 GB; all folds at once: 2.28 GB" in lib["text"]
    assert rows["canonical"]["maxBytes"] == 7623 * 933 * 8           # 56.9 MB
    assert "56.9 MB" in rows["canonical"]["text"]
    assert rows["quick"]["maxBytes"] == 20 * 196 * 933 * 4 and "14.6 MB" in rows["quick"]["text"]


def test_prepare_cv_refusals():
    stim, ci, labels = experiment()
    with pytest.raises(ValueError, match="betaEachScan"):
        CV.prepare_cv(stim, ci, ftp(betaEachScan=1), labels=labels, frame_period=TR)
    with pytest.raises(ValueError, match="junk frames"):
        CV.prepare_cv(stim, ci, ftp(), labels=labels, frame_period=TR, junk_frames=2)
    with pytest.raises(ValueError):                         # gaussian-hdr fits its own HRF
        CV.prepare_cv(stim, ci, ftp(rfType="gaussian-hdr", hrfType=LIB), labels=labels,
                      frame_period=TR)
    one = MatStruct(n=1.0, runTransition=np.array([[1.0, 28.0]]), totalJunkedFrames=0.0,
                    junkFrames=0.0, isConcat=False)
    with pytest.raises(ValueError, match="at least 2 runs"):
        CV.prepare_cv(stim[:1], one, ftp(), frame_period=TR)
    no_tjf = MatStruct({k: v for k, v in ci.items() if k != "totalJunkedFrames"})
    with pytest.raises(ValueError, match="totalJunkedFrames"):
        CV.prepare_cv(stim, no_tjf, ftp(), labels=labels, frame_period=TR)
    with pytest.raises(ValueError):
        CV.prepare_cv(stim, ci, ftp(), labels=labels[:5], frame_period=TR)
    with pytest.raises(ValueError):
        CV.prepare_cv(stim[:7], ci, ftp(), frame_period=TR)
    plan = CV.prepare_cv(stim, ci, ftp(), frame_period=TR)  # labels: the image fallback
    assert [list(f.test_runs) for f in plan.folds] == [[1, 5], [2, 6], [3, 7], [4, 8]]
    assert plan.labels[0]["source"] == "images" and plan.fit_type_params.dispFit == 0.0
    with pytest.raises(ValueError):                          # canonical: no hrfIndex
        plan.folds[0].evaluate(np.zeros(plan.n_frames), TRUTH["gaussian"], 3)
    lib = plan_for("gaussian", LIB)
    with pytest.raises(ValueError):                          # the library: hrfIndex needed
        lib.folds[0].evaluate(np.zeros(lib.n_frames), TRUTH["gaussian"])
    # explicit folds, as a stratified_folds dict too
    split = CV.stratified_folds(labels, folds=[[1, 2, 5, 6], [3, 4, 7, 8]])
    plan2 = CV.prepare_cv(stim, ci, ftp(), split, labels=labels, frame_period=TR)
    assert [list(f.train_runs) for f in plan2.folds] == [[3, 4, 7, 8], [1, 2, 5, 6]]


def test_fit_pool_with_the_folds_static():
    """The FitPool (2 spawned worker processes) fits a fold's voxels from fold.static()
    and fold.tasks() as fold.fit does in this process -- the same numbers, as the driver's own
    test_pool_gives_the_same_numbers demands of 1 against N workers --; fit_results turns the
    workers' results into evaluate's arguments."""
    from mrpytools.analysis.prf.driver import FitPool
    plan = plan_for("gaussian", LIB)
    fold = plan.folds[1].prepare()
    series = np.stack([voxel(plan, TRUTH["gaussian"], 4, noise=0.3, seed=s) for s in range(3)])
    with FitPool(fold.static(3), 2, n_tasks_hint=2) as pool:
        assert pool.executor is not None                   # (two processes, not this thread)
        done = pool.run(fold.tasks(series, chunk=2), cancelled=lambda: False)
    got = CV.fit_results(done)
    assert len(got) == 3
    for k in range(3):
        ref = fold.fit(series[k])
        np.testing.assert_array_equal(got[k][0], ref["params"])
        assert got[k][1] == ref["hrfIndex"] and got[k][2] == ref["r2"]
        res = fold.evaluate(series[k], *got[k])
        assert res["trainR2"] == got[k][2] and np.isfinite(res["runs"][0]["R2"])
