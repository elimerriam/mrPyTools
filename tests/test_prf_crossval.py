"""Tests of analysis/prf/crossval.py -- cross-validation of pRF models across runs
(notes/08_prf_model_comparison.md; the user's decisions of 2026-12-04):

1. run labels -- from stimfiles (mglRetinotopy's stimulus type and directions: synthetic
   stimfile structs, and his session's stimfiles when it is connected), the image fallback,
   explicit labels first;
2. stratified folds -- his 4 + 4 layout (the folds {1, 5}, {2, 6}, {3, 7}, {4, 8}), 12 and 16
   bar runs in 4 direction groups with 2 ring and 2 wedge runs, the balance report, explicit
   folds validated;
3. sub-concatenations -- the concatInfo's fields, the shared frames, and the full concatenation's
   model time course restricted to some runs equal to theirs, bit for bit (every rfType, both
   hrfTypes, single and double products, junk frames, high-pass filters and projections per run),
   and to rounding where the runs' time steps differ;
4. the training amplitude: beta*m + offset equals pRFFit's getModelResponse (getModelResidual's
   scaleAndOffset at the fitted parameters), bit for bit; beta clipped at 0;
5. no leakage: changing a held-out run's data -- or its stimulus -- leaves every trained
   parameter, hrfIndex, beta and the training prefit unchanged, bit for bit;
6. the scores against a hand computation; noise-free voxels: cvR2 near 1 for the true model,
   CSS beats the linear Gaussian on CSS data; every rfType and both hrfTypes run (smoke);
7. the statistics helpers: run differences, ROI run means, the exact sign-flip test (its
   enumeration against itertools, known p values);
8. the plan: memory per fold (the prefit's size before and after it is computed, release),
   refusals, the driver's FitPool with the fold's static dict (2 worker processes).

The synthetic experiment: a 21 x 21 pixel field of +-10 deg, TR 1.5 s; wedges (+1, -1) and
rings (+1, -1) of 28 frames, bar runs of 36 frames (4 directions, 8 steps, 4 blank frames each);
quickPrefit. Tolerances: bit for bit where the same computation is compared; 1e-10 relative for
the hand computations (sums in another order).
"""

import itertools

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
         "gaussian-elliptical": [2.0, -3.0, 1.0, 2.0, 0.6]}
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
    runs sweeping 0-315 degrees in 45-degree steps (each with two blanks, in its own order); the
    folds hold out one wedge/ring run and one bar run each. Read only."""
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
    bars = "bars(0,45,90,135,180,225,270,315)"
    assert [lab["key"] for lab in labs] == ["wedges(+1)", "wedges(-1)", "rings(+1)",
                                           "rings(-1)"] + [bars] * 4
    assert all(lab["source"] == "stimfile" for lab in labs)
    assert [lab["stimfile"] for lab in labs] == ["240228_stim%02d.mat" % i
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
    assert rep["balanced"] and rep["even"] and rep["complete"]
    assert rep["groups"]["wedges(+1)"]["missingFromTraining"] == [1]
    assert rep["groups"]["rings(-1)"]["missingFromTraining"] == [4]
    assert rep["groups"]["bars(0,90,180,270)"]["perFold"] == [1, 1, 1, 1]
    assert rep["folds"][2]["testLabels"] == ["rings(+1)", "bars(0,90,180,270)"]
    assert all(t["missingFromTraining"] == [] for t in rep["types"].values())
    assert "fold 1 holds out runs 1, 5: wedges(+1); bars(0,90,180,270)" in rep["text"]
    # by stimulus type only: the same folds
    types = [CV.label_type(lab) for lab in LABELS]
    assert CV.stratified_folds(types, 4)["folds"] == split["folds"]
    # deterministic, whatever the order the labels' runs come in
    mixed = ["bars(a)", "wedges", "bars(a)", "rings", "bars(a)", "wedges", "bars(a)", "rings"]
    f = CV.stratified_folds(mixed, 4)["folds"]
    for fold in f:
        assert sorted(mixed[r - 1][:4] for r in fold) in (["bars", "wedg"], ["bars", "ring"])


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
    assert "stimulus types missing from training sets: wedges (fold 1); rings (fold 2)" \
        in rep["text"]
    for bad in ([[1, 2, 3], [3, 4, 5, 6, 7, 8]],             # run 3 twice
                [[1, 2], [3, 4, 5, 6, 7]],                   # run 8 missing
                [[1, 2, 3, 4, 5, 6, 7, 8]],                  # one fold
                [[], [1, 2, 3, 4, 5, 6, 7, 8]],              # an empty test set, a full one
                [[1, 2, 9], [3, 4, 5, 6, 7, 8]],             # run 9 does not exist
                [[1.5, 2], [3, 4, 5, 6, 7, 8]]):             # not a run number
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
    (the models drop concatInfo.junkFrames(i) or totalJunkedFrames(i)), high-pass filters and
    projections: each run's piece is computed alone, from the same arrays (the runs share the
    grid and the time step here)."""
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
        for runs in subsets:
            sub = CV.sub_concatenation(plan.op, ci, runs)
            got = plan.model_time_course(sub, TRUTH[rf], k)
            np.testing.assert_array_equal(got, full[sub.frames], err_msg=(rf, hrf, alg, runs))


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
    max(beta(1),0)), so the prediction is each held-out run's mean: R2 0 there."""
    plan = plan_for()
    y = -voxel(plan, TRUTH["gaussian"])
    fold = plan.folds[0]
    res = fold.evaluate(y, TRUTH["gaussian"])
    assert res["beta"] == 0.0
    for run in res["runs"]:
        assert run["SSres"] == run["SStot"] and run["R2"] == 0.0 and run["r"] < -0.99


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


# ----------------------------------------------------------------------------------------------
# 6. the scores
# ----------------------------------------------------------------------------------------------
def test_scores_against_a_hand_computation():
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
            all_yc.append(yc)
            all_m.append(b * mr)                           # (cvr: the folds' predictions)
            ss_res += sr
            ss_tot += st
    out = CV.combine_folds(results)
    assert out["cvR2"] == pytest.approx(1 - ss_res / ss_tot, rel=1e-10)
    assert out["cvr"] == pytest.approx(np.corrcoef(np.concatenate(all_yc),
                                                   np.concatenate(all_m))[0, 1], rel=1e-10)
    assert out["nFrames"] == plan.n_frames and [r["run"] for r in out["runs"]] == list(range(1, 9))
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
    the held-out run's series is converted alone, as a one-run sub-concatenation's."""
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
    d = CV.run_differences(css, lin)
    assert d["runs"] == list(range(1, 9)) and all(v > 0 for v in d["dR2"])
    assert d["dcvR2"] == pytest.approx(css["cvR2"] - lin["cvR2"])
    assert set(d["byType"]) == {"wedges", "rings", "bars"} and min(d["byType"].values()) > 0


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
    d = CV.run_differences(out, CV.cv_voxel(plan, voxel(plan, TRUTH["gaussian"])))
    assert np.isnan(d["dR2"][1]) and np.isfinite(d["dR2"][4])


# ----------------------------------------------------------------------------------------------
# 7. statistics
# ----------------------------------------------------------------------------------------------
def _enumerated_p(v):
    """The two-sided sign-flip p by plain enumeration (itertools)."""
    v = np.asarray(v, dtype=float)
    obs = abs(v.sum())
    hits = sum(1 for s in itertools.product((1.0, -1.0), repeat=v.size)
               if abs(np.dot(s, v)) >= obs - 1e-12 * max(1.0, np.abs(v).sum()))
    return hits / 2 ** v.size


def test_sign_flip_test():
    t = CV.sign_flip_test(np.arange(1.0, 9.0) / 100)        # 8 runs all positive
    assert t["nPermutations"] == 256 and t["nAsExtreme"] == 2 and t["p"] == 1 / 128
    assert t["pMin"] == 1 / 128 and t["statistic"] == pytest.approx(0.045)
    assert CV.sign_flip_test([1.0, 2.0, 3.0])["p"] == 0.25
    assert CV.sign_flip_test([1.0, -1.0])["p"] == 1.0
    assert CV.sign_flip_test([0.0, 0.0, 0.0])["p"] == 1.0
    assert CV.sign_flip_test([3.0, 1.0, 1.0, 1.0])["p"] == 2 / 16
    assert CV.sign_flip_test([-0.2] * 8)["p"] == 2 / 256     # (ties of equal values: exact)
    rng = np.random.default_rng(1)
    for n in (1, 4, 7, 10):
        for _ in range(4):
            v = rng.normal(0.02, 0.05, n)
            t = CV.sign_flip_test(v)
            assert t["p"] == _enumerated_p(v) and t["n"] == n
            assert t["p"] * 2 ** n == t["nAsExtreme"]
    with pytest.raises(ValueError):
        CV.sign_flip_test([0.1, np.nan])
    with pytest.raises(ValueError):
        CV.sign_flip_test(np.ones(CV.MAX_SIGN_FLIP_RUNS + 1))
    with pytest.raises(ValueError):
        CV.sign_flip_test([])


def test_run_differences_and_means():
    def result(r2s):
        runs = [{"run": i + 1, "R2": v, "type": "bars"} for i, v in enumerate(r2s)]
        return {"runs": runs, "cvR2": float(np.mean(r2s)), "cvr": 0.5,
                "byType": {"bars": {"cvR2": float(np.mean(r2s))}}}
    a = result([0.5, 0.6, 0.7, 0.4])
    b = result([0.45, 0.62, 0.6, 0.3])
    d = CV.run_differences(a, b)
    np.testing.assert_allclose(d["dR2"], [0.05, -0.02, 0.1, 0.1])
    assert d["dcvR2"] == pytest.approx(0.0575) and d["types"] == ["bars"] * 4
    with pytest.raises(ValueError):
        CV.run_differences(a, result([0.1, 0.2]))
    voxels = [d, CV.run_differences(b, a), dict(d, dR2=[np.nan, 0.1, 0.2, 0.3])]
    m = CV.run_means(voxels)
    assert m["runs"] == [1, 2, 3, 4] and m["n"] == [2, 3, 3, 3]
    np.testing.assert_allclose(m["mean"], [0.0, (-0.02 + 0.02 + 0.1) / 3, 0.2 / 3, 0.3 / 3])
    arr = CV.run_means(np.array([[0.1, 0.2], [0.3, np.nan]]))
    assert arr["runs"] == [1, 2] and arr["n"] == [2, 1]
    np.testing.assert_allclose(arr["mean"], [0.2, 0.2])
    assert CV.sign_flip_test(m["mean"][1:])["n"] == 3


# ----------------------------------------------------------------------------------------------
# 8. the plan
# ----------------------------------------------------------------------------------------------
def test_memory_per_fold_and_release():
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
    with pytest.raises(RuntimeError):
        fold.fit(y)
    b = fold.prepare().voxel(y)
    np.testing.assert_array_equal(a["params"], b["params"])
    assert a["beta"] == b["beta"]
    canon = plan_for("gaussian").folds[0].memory()
    assert canon["prefitBytes"] == 196 * T * 8 and canon["hrfs"] is None
    full = plan_for("gaussian", LIB, quickPrefit=0).folds[0].memory()
    assert full["gridPoints"] == 7623
    # his session's folds (933 of 1244 frames) with the library's full prefit: 0.57 GB a fold
    assert 20 * 7623 * 933 * 4 == 568980720 and 20 * 7623 * 1244 * 4 == 758640960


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
    """The driver's FitPool (2 spawned worker processes) fits a fold's voxels from fold.static()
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
