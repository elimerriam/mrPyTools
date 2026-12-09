"""Synthetic data for the tutorials' end-to-end tests (tests/test_tutorials.py).

One subject's head, as a smooth synthetic brain:

* the canonical volume -- the head sampled on a 2 mm grid in scanner frame A (``qA``), its
  header's qform and sform both ``qA`` with code 1, as Import FreeSurfer subject writes
  ``<subject>_mprage_pp``;
* a session in scanner frame B, the head moved by the rigid transform ``T`` (frame B mm -> frame A
  mm): the session anatomy on a 2.5 mm grid (``qB_anat``) and four EPI runs on a 3 mm grid
  (``qE``), every frame of a run moved again by a known head motion of up to 1.5 mm and 1.5 degrees
  (``motions``; the first two frames still), with noise (SD 1, against a head of 100-140) -- headers as dcm2niix writes them (qform = sform, both code 1).

The sizes keep mrAlign's coarse step working (it needs enough voxels left at 3 mm) and every step
fast. ``T`` and ``motions`` are the truth the tests compare the tutorials' results with.

Tutorial 4 (event-related analysis) has a session of its own, :class:`EventRelatedSubject`: an
event-related experiment with mgl stimfiles, voxels responding to three conditions with known
amplitudes and a known response shape (section at the end). Tutorial 5 (GLM analysis) uses the
same session with a second responsive region (``late=True``): a response 1.5 s later than the
first region's, the same for every condition.

Tutorials 6 (retinotopy with corAnal) and 7 (pRF) continue tutorials 1-3's session with
:class:`RetinotopySubject`: the same head and session position, the four retinotopy runs (168
frames, 8 of them junk) on a slab through the back of the head, mglRetinotopy's stimfiles, and
two blocks of voxels whose population receptive fields form a map (the last section).
"""

import os

import numpy as np

from mrpytools.align import numerics as nm
from mrpytools.io import nifti
from mrpytools.io.matfile import MatStruct, MatStructArray, savemat
from mrpytools.mlab import cell_row

VOLUME_SHAPE, VOLUME_VOXEL = (96, 104, 88), 2.0
ANATOMY_SHAPE, ANATOMY_VOXEL = (72, 80, 56), 2.5
EPI_SHAPE, EPI_VOXEL = (44, 48, 38), 3.0
N_FRAMES = 16          # tutorial 1's script junks 8 of them
TR = 1.5


def _blur(v, n):
    k = np.array([1, 4, 6, 4, 1]) / 16.0
    for _ in range(n):
        v = nm.conv_xyz_sep(v, k, k, k, "repeat", "same")
    return v


def brain(shape, seed=0, noise=3.0, size=0.3):
    """Two tissue classes in a head-shaped region (``size``: its squared radius as a fraction of
    the volume), a dark background, noise everywhere."""
    rng = np.random.default_rng(seed)
    pattern = _blur(rng.random(shape), 3)
    X, Y, Z = np.meshgrid(*[np.linspace(-1, 1, n) for n in shape], indexing="ij")
    head = (X ** 2 + Y ** 2 / 1.1 + Z ** 2 / 0.9) < size
    v = np.where(head, np.where(pattern > np.median(pattern[head]), 140.0, 100.0), 15.0)
    return np.abs(_blur(v, 1) + noise * rng.normal(size=shape))


def rigid(angle_deg, trans, axis=2):
    """A rotation by ``angle_deg`` about ``axis`` followed by a translation (mm)."""
    th = np.deg2rad(angle_deg)
    M = np.eye(4)
    i, j = [a for a in range(3) if a != axis]
    M[i, i], M[i, j], M[j, i], M[j, j] = np.cos(th), -np.sin(th), np.sin(th), np.cos(th)
    Tr = np.eye(4)
    Tr[:3, 3] = trans
    return Tr @ M


def grid(voxel, shape):
    """A voxel (0-based) -> mm matrix with the grid centred on the origin."""
    q = np.diag([voxel] * 3 + [1.0])
    q[:3, 3] = -voxel * (np.array(shape) - 1) / 2
    return q


def write(path, data, q, tr=None):
    """A NIfTI file (or .hdr/.img pair, by the extension) with qform = sform = ``q``, codes 1."""
    pd = np.ones((8, 1))
    pd[1:4, 0] = np.sqrt((q[:3, :3] ** 2).sum(axis=0))
    if tr:
        pd[4, 0] = tr
    h = MatStruct(pixdim=pd, xyzt_units=10.0, qform44=q, qform_code=1.0, sform44=q.copy(),
                  sform_code=1.0)
    nifti.write_nifti(path, np.asarray(data, dtype=np.float32), h, "float32")


class Subject:
    """The truth and the images (see the module docstring)."""

    def __init__(self, seed=0):
        self._make_head(seed)
        rng = np.random.default_rng(seed + 1)
        self.runs, self.motions = [], []
        for _ in range(4):
            frames, motions = [], []
            for f in range(N_FRAMES):
                M = np.eye(4) if f < 2 else rigid(rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5, 3))
                motions.append(M)
                frames.append(self.sample(self.T @ M @ self.qE, EPI_SHAPE)
                              + rng.normal(scale=1.0, size=EPI_SHAPE))
            self.runs.append(np.stack(frames, axis=3))
            self.motions.append(motions)

    def _make_head(self, seed):
        """The head and the session's geometry: the canonical volume (frame A), the session's
        position ``T``, the session anatomy and the EPI grid (``qE``)."""
        self.volume = brain(VOLUME_SHAPE, seed)
        self.qA = grid(VOLUME_VOXEL, VOLUME_SHAPE)
        self.T = rigid(5.0, (3.0, -2.0, 1.5)) @ rigid(3.0, (0.0, 0.0, 0.0), axis=0)
        self.qB_anat = grid(ANATOMY_VOXEL, ANATOMY_SHAPE)
        self.qE = grid(EPI_VOXEL, EPI_SHAPE)
        self.anatomy = self.sample(self.T @ self.qB_anat, ANATOMY_SHAPE)

    def sample(self, vox2mm_A, shape):
        """The head on a grid whose voxels map to frame A mm by ``vox2mm_A``."""
        return nm.interp_volume(self.volume, np.linalg.solve(self.qA, vox2mm_A), shape,
                                badval=0.0)

    def write_scans(self, folder, run_names, anatomy_name):
        """The session's files as the converter wrote them: the runs and the session anatomy."""
        for name, run in zip(run_names, self.runs):
            write(os.path.join(folder, name), run, self.qE, tr=TR)
        write(os.path.join(folder, anatomy_name), self.anatomy, self.qB_anat)

    def write_volume(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        write(path, self.volume, self.qA)


def corner_error(X, Y, shape):
    """The largest coordinate difference between ``X`` and ``Y`` (4 x 4, voxel -> mm) over the
    corners of a grid of ``shape`` (0-based voxels)."""
    c = np.array([[i, j, k, 1.0] for i in (0, shape[0] - 1) for j in (0, shape[1] - 1)
                  for k in (0, shape[2] - 1)]).T
    return float(np.abs(((np.asarray(X, float) - np.asarray(Y, float)) @ c)[:3]).max())


# ----------------------------------------------------------------------------------------------
# tutorial 4: an event-related experiment with mgl stimfiles
# ----------------------------------------------------------------------------------------------
# A contrast experiment: gratings at three contrasts in two orientations, each shown for one
# frame (1.5 s) in random order (mgl's blocks: every contrast x orientation once per block of 6
# trials), a new trial every 3, 4 or 5 frames; four runs of 128 frames, the first 8 junk frames,
# the first trial 4 frames after them and none in the last 23 frames. The EPI is 24 x 24 x 10
# voxels of 3 mm: the synthetic head of tutorials 1-3 with a region of uniform intensity 120
# around a 6 x 6 x 4 block of active voxels -- so that motion compensation's resampling (its
# estimates, from noise alone, move frames by a few hundredths of a voxel) mixes no voxels of
# different intensity or response inside the block --; an active voxel is its intensity times
# (1 + r(t)/100), r(t) the sum over trials of ER_AMPLITUDES[contrast] * ER_HRF[lag] at the
# trial's frame + lag (percent signal change; the orientation does nothing); every voxel gets
# white noise of SD ER_NOISE in every frame. The stimfiles can also be written as by a program that
# runs mgl's fixation task as task 1 (write_mgl_stimfile's fixation_task_first).
ER_SHAPE, ER_VOXEL = (24, 24, 10), 3.0
ER_TR, ER_FRAMES, ER_JUNK = 1.5, 128, 8
ER_CONTRASTS = (25.0, 50.0, 100.0)
ER_ORIENTATIONS = (0.0, 90.0)
ER_AMPLITUDES = {25.0: 1.0, 50.0: 1.5, 100.0: 2.0}             # percent signal change at the peak
ER_HRF = np.array([0.0, 0.2, 0.7, 1.0, 0.85, 0.55, 0.25, 0.05, -0.08, -0.12, -0.08, -0.03])
ER_NOISE = 0.8
ER_UNIFORM = (slice(7, 17), slice(7, 17), slice(2, 8))           # intensity 120 (0-based)
ER_ACTIVE = (slice(9, 15), slice(9, 15), slice(3, 7))            # 6 x 6 x 4 = 144 voxels
ER_INTERIOR = (slice(10, 14), slice(10, 14), slice(4, 6))        # their 32 inner voxels
ER_ROI = (slice(8, 16), slice(8, 16), slice(3, 7))               # the ROI: 8 x 8 x 4 = 256
ER_FIRST_TRIAL = ER_JUNK + 5                                     # (1-based volume)
ER_ISIS = [3] * 7 + [4] * 9 + [5] * 7                            # 23 gaps: the last trial at 105
#: the stimfiles of Etc, in order: (name, volumes counted, start, end); the third is a start
#: that was stopped after 9 volumes, so runs 1-4 are stimfiles 1, 2, 4 and 5
ER_STIMFILES = (("261211_stim01.mat", 128, "11-Dec-2026 10:15:02", "11-Dec-2026 10:18:15"),
                ("261211_stim02.mat", 128, "11-Dec-2026 10:20:31", "11-Dec-2026 10:23:44"),
                ("261211_stim03.mat", 9, "11-Dec-2026 10:24:58", "11-Dec-2026 10:25:12"),
                ("261211_stim04.mat", 128, "11-Dec-2026 10:26:05", "11-Dec-2026 10:29:18"),
                ("261211_stim05.mat", 128, "11-Dec-2026 10:31:40", "11-Dec-2026 10:34:53"))
ER_RUN_STIMFILES = (1, 2, 4, 5)
# Tutorial 5's second region (EventRelatedSubject(late=True)): left of the first one, with its own
# region of uniform intensity 120 (which meets ER_UNIFORM at x = 7), a 4 x 6 x 4 block whose
# response is ER_HRF one frame (1.5 s) later, of the same amplitude for every contrast -- so the
# canonical HRF fits it poorly (its peak 18 % low, noise-free, for the shape alone -- through
# tutorial 5's high-pass filter much lower: docs/mr_disp_overlay.md) and the conditions do not differ
# there. Between the two blocks two voxels respond to nothing (x = 7 and 8; the first ROI starts
# at x = 8).
LATE_UNIFORM = (slice(1, 8), slice(7, 17), slice(2, 8))           # intensity 120 (0-based)
LATE_ACTIVE = (slice(3, 7), slice(9, 15), slice(3, 7))            # 4 x 6 x 4 = 96 voxels
LATE_INTERIOR = (slice(4, 6), slice(10, 14), slice(4, 6))         # their 16 inner voxels
LATE_ROI = (slice(2, 8), slice(8, 16), slice(3, 7))               # 6 x 8 x 4 = 192
LATE_AMPLITUDES = {25.0: 1.5, 50.0: 1.5, 100.0: 1.5}
LATE_DELAY = 1                                                     # frames


def er_box(region):
    """A boolean mask of ER_SHAPE for a region (a tuple of slices)."""
    m = np.zeros(ER_SHAPE, bool)
    m[region] = True
    return m


def er_box_coords(region):
    """The voxels of a region as MATLAB's 4 x n homogeneous, 1-based coordinates."""
    i, j, k = np.nonzero(er_box(region))
    return np.vstack([i + 1.0, j + 1.0, k + 1.0, np.ones(i.size)])


def _trials(rng):
    """One run's trials: the 1-based volumes they start on and their contrast and orientation."""
    onsets = ER_FIRST_TRIAL + np.concatenate([[0], np.cumsum(rng.permutation(ER_ISIS))])
    combos = [(c, o) for c in ER_CONTRASTS for o in ER_ORIENTATIONS]
    order = np.concatenate([rng.permutation(len(combos)) for _ in range(len(onsets) // 6)])
    contrast = np.array([combos[k][0] for k in order])
    orientation = np.array([combos[k][1] for k in order])
    return onsets.astype(float), contrast, orientation


def write_mgl_stimfile(path, onsets, contrast, orientation, n_volumes, start, end,
                       fixation_task_first=False):
    """An mgl stimfile as mgl's task code saves it, for what getTaskParameters reads: myscreen
    with its events -- a volume event (trace 1; volnum the count before it, as tickScreen writes
    it) at the start of every volume, 5 ms after it the trial's segment 1 (trace 2, the
    segmentTrace; volnum the count after), one frame later its segment 2 -- and task{1}, one
    phase: the parameters contrast and orientation (their values), mgl's blocks of 6 trials, no
    randVars. Trials that would start after the last volume are not recorded.

    ``fixation_task_first``: as a program that runs mgl's fixation task beside the stimulus,
    made first (``[task{1} myscreen] = fixStairInitTask(myscreen)``, the stimulus task{2}): task
    1 is a fixation task of six segments (fixStairInitTask's seglen), its trials starting every
    third volume on their own traces (segment 5, response 6, phase 7), and only its placeholder
    parameter ``default``; the stimulus task is task 2."""
    t0 = 1000.0
    events = [(t0 - 0.5, 4.0, 1.0, 0.0)]                         # the phase trace, at initTask
    events += [(t0 + (k - 1) * ER_TR, 1.0, 1.0, k - 1.0) for k in range(1, n_volumes + 1)]
    for v in onsets:
        if v <= n_volumes:
            events.append((t0 + (v - 1) * ER_TR + 0.005, 2.0, 1.0, float(v)))
            if v + 1 <= n_volumes:
                events.append((t0 + v * ER_TR + 0.005, 2.0, 2.0, v + 1.0))
    fixation_trials = np.arange(1, n_volumes + 1, 3) if fixation_task_first else []
    if fixation_task_first:
        events.append((t0 - 0.5, 7.0, 1.0, 0.0))                 # its phase trace
        events += [(t0 + (v - 1) * ER_TR + 0.003, 5.0, 1.0, float(v)) for v in fixation_trials]
    events.sort()
    n = len(events)
    time = np.array([[e[0] for e in events]])
    ticks = np.round((time - t0 + 1.0) * 60.0)
    myscreen = MatStruct(
        volnum=float(n_volumes), starttime=start, endtime=end,
        stimtrace=8.0 if fixation_task_first else 7.0,
        tick=float(ticks.max()), framesPerSecond=60.0,
        events=MatStruct(n=float(n), tracenum=np.array([[e[1] for e in events]]),
                         data=np.array([[e[2] for e in events]]), ticknum=ticks,
                         volnum=np.array([[e[3] for e in events]]), time=time,
                         force=np.ones((1, n))))
    blocks = [MatStruct(parameter=MatStruct(contrast=contrast[b:b + 6].reshape(1, -1),
                                            orientation=orientation[b:b + 6].reshape(1, -1)),
                        trialn=6.0) for b in range(0, len(onsets), 6)]
    no_rand_vars = MatStruct(n_=0.0, names_=cell_row([]), varlen_=np.zeros((1, 0)))
    phase = MatStruct(numTrials=float(len(onsets)), segmentTrace=2.0, responseTrace=3.0,
                      phaseTrace=4.0, segmin=np.array([[ER_TR, 3.0]]),
                      segmax=np.array([[ER_TR, 6.0]]), getResponse=np.array([[0.0, 0.0]]),
                      parameter=MatStruct(contrast=np.array([ER_CONTRASTS]),
                                          orientation=np.array([ER_ORIENTATIONS])),
                      randVars=no_rand_vars, block=MatStructArray(blocks))
    if not fixation_task_first:
        savemat(path, {"myscreen": myscreen, "task": cell_row([phase])})
        return
    seglen = np.array([[0.5, 0.5, 0.5, 0.5, 0.5, 1.5]])
    fixation = MatStruct(numTrials=float(len(fixation_trials)), segmentTrace=5.0,
                         responseTrace=6.0, phaseTrace=7.0, segmin=seglen, segmax=seglen.copy(),
                         getResponse=np.array([[0.0, 0, 0, 0, 0, 1]]),
                         parameter=MatStruct(default=1.0), randVars=no_rand_vars,
                         block=MatStructArray([MatStruct(parameter=MatStruct(default=1.0),
                                                         trialn=1.0)
                                               for _ in fixation_trials]))
    savemat(path, {"myscreen": myscreen,
                   "task": cell_row([cell_row([fixation]), cell_row([phase])])})


class EventRelatedSubject:
    """Tutorial 4's session (the section's comment): the runs, the stimfiles and the truth --
    ``trials[run]`` (onsets, contrast, orientation; the run's 1-based volumes). ``late``: with
    tutorial 5's second region (LATE_*; no other change: the same random numbers)."""

    def __init__(self, seed=4, late=False):
        rng = np.random.default_rng(seed)
        self.base = brain(ER_SHAPE, seed=seed, noise=3.0, size=0.6)
        self.base[ER_UNIFORM] = 120.0
        self.late = bool(late)
        if self.late:
            self.base[LATE_UNIFORM] = 120.0
        self.active = er_box(ER_ACTIVE)
        self.late_active = er_box(LATE_ACTIVE) if self.late else np.zeros(ER_SHAPE, bool)
        self.qE = grid(ER_VOXEL, ER_SHAPE)
        self.trials = [_trials(rng) for _ in ER_RUN_STIMFILES]
        self.aborted = _trials(rng)                         # stimfile 3: stopped at volume 9
        self.runs = []
        for onsets, contrast, _ in self.trials:
            data = np.repeat(self.base[..., None], ER_FRAMES, axis=3)
            data[self.active] *= 1.0 + self.response_course(onsets, contrast) / 100.0
            if self.late:
                data[self.late_active] *= 1.0 + self.response_course(
                    onsets, contrast, amplitudes=LATE_AMPLITUDES, delay=LATE_DELAY) / 100.0
            data += rng.normal(scale=ER_NOISE, size=data.shape)
            self.runs.append(data.astype(np.float32))

    @staticmethod
    def response_course(onsets, contrast, n_frames=ER_FRAMES, amplitudes=None, delay=0):
        """r(t) of a run, in percent: the response of every trial, at its frame + lag
        (``amplitudes``: ER_AMPLITUDES by default; ``delay``: frames before ER_HRF starts)."""
        amplitudes = ER_AMPLITUDES if amplitudes is None else amplitudes
        r = np.zeros(n_frames)
        for v, c in zip(onsets, contrast):
            for lag, h in enumerate(ER_HRF):
                if int(v) - 1 + lag + delay < n_frames:
                    r[int(v) - 1 + lag + delay] += amplitudes[c] * h
        return r

    @staticmethod
    def response(contrast, hdrlen, amplitudes=None, delay=0):
        """The true response to ``contrast`` at lags 0 .. hdrlen-1 (zero after ER_HRF ends;
        ``amplitudes`` and ``delay`` as in :meth:`response_course`)."""
        amplitudes = ER_AMPLITUDES if amplitudes is None else amplitudes
        out = np.zeros(hdrlen)
        n = max(0, min(hdrlen - delay, ER_HRF.size))
        out[delay:delay + n] = amplitudes[contrast] * ER_HRF[:n]
        return out

    def stimvol(self):
        """The trials' frames in the concatenation of the four runs (1-based, junk frames
        dropped), one array per contrast."""
        out = []
        for c in ER_CONTRASTS:
            vols = [onsets[contrast == c] - ER_JUNK + k * (ER_FRAMES - ER_JUNK)
                    for k, (onsets, contrast, _) in enumerate(self.trials)]
            out.append(np.sort(np.concatenate(vols)))
        return out

    def write_runs(self, folder, names):
        """The runs as dcm2niix wrote them (qform = sform, code 1; TR in the header)."""
        for name, run in zip(names, self.runs):
            write(os.path.join(folder, name), run, self.qE, tr=ER_TR)

    def write_stimfiles(self, folder, fixation_task_first=False):
        """The five stimfiles of ER_STIMFILES into ``folder`` (``fixation_task_first``: with mgl's
        fixation task as task 1, :func:`write_mgl_stimfile`)."""
        os.makedirs(folder, exist_ok=True)
        run_trials = iter(self.trials)
        for k, (name, n_volumes, start, end) in enumerate(ER_STIMFILES, start=1):
            onsets, contrast, orientation = (self.aborted if k == 3 else next(run_trials))
            write_mgl_stimfile(os.path.join(folder, name), onsets, contrast, orientation,
                               n_volumes, start, end, fixation_task_first)


# ----------------------------------------------------------------------------------------------
# tutorials 6 and 7: retinotopy -- mglRetinotopy's wedges and rings, and a map of pRFs
# ----------------------------------------------------------------------------------------------
# Tutorial 1's session ('Retinotopy': wedges CW, wedges CCW, rings expanding, rings contracting)
# with real retinotopic responses, for tutorial 6 (averaging, corAnal) and tutorial 7 (pRF).
#
# The runs are those mgl's mglDoRetinotopy makes with its defaults: 16 volumes per cycle (24 s at
# a TR of 1.5 s), 10 cycles plus an initial half cycle, wedges of 90 degrees and rings of the same
# duty cycle (0.25); CW wedges are mglRetinotopy's direction -1, CCW +1, expanding rings +1,
# contracting -1. A run is 168 volumes; its first 8 (the half cycle) are the junk frames of
# tutorial 1, which leaves 10 whole cycles in the 160 frames analysed.
#
# The stimfiles are written as mglRetinotopy's task code writes them (write_retinotopy_stimfile):
# myscreen's events -- a volume event at each scanner trigger, then at the next screen refresh
# the stimulus task's segment, mask-phase (and once blank) traces --, task{1} mgl's fixation task
# (fixStairInitTask, no trials recorded), task{2} mglRetinotopy's one-phase task (11 trials of 16
# one-volume segments, randVars.blank), and the stimulus struct with its masks
# (initRetinotopyStimulus: two semicircles per wedge, inner disc and outer annulus per ring). mgl's
# timing is kept: the first trial stops after 7 segments (its 8th jumps to the end of the trial,
# so its mask shows for one refresh only), every later trial starts with mask 1 (+1) or 16 (-1) at
# volume 8, 24, ..., 152; the stimulus ends at the 168th trigger (fudgeLastVolume). So the frames
# analysed (volumes 9-168) hold 10 whole cycles that start one step into a cycle.
#
# The EPI of these runs is a slab through the back of tutorials 1-3's head -- RET_EPI_SHAPE voxels
# of 3 mm, centred RET_EPI_OFFSET from frame B's origin -- with no head motion, so that tutorial 2's
# motion compensation (its estimates from noise alone move frames by hundredths of a voxel; 18
# slices keep them so in z) and the averaging keep the responses: a region of uniform intensity
# 120 (RET_UNIFORM, blended back into the anatomy over RET_UNIFORM_TAPER voxels: no sharp edge,
# where motion compensation's estimates -- pulled a little by the strong responses -- would add a
# stimulus-locked change) holds two blocks of voxels with pRFs (RET_BLOCKS), the left
# hemisphere's for the right visual field and the right's for the left, polar angle changing
# along x and eccentricity along y (fovea posterior), the same pRF in the block's four slices (so
# that the largest of motion compensation's estimates, in z, mixes equal signals); every other
# voxel responds to nothing (those of the uniform region around the blocks with the same
# baseline). A voxel's response is pRFv2's default model ('gaussian': the pRF times the stimulus
# image -- as the port's pRF reader draws it from the stimfile -- convolved with pRFv2's canonical
# HRF), scaled to a largest response of RET_AMPLITUDE percent; white noise of SD ``noise`` in
# every voxel and frame. Each run's baseline is set so that concatTSeries' processing of the 160
# frames analysed (the linear trend out, the 0.01 Hz high-pass filter, each run divided by its
# mean) gives exactly 1 + the model processed as pRFFit processes it: a noise-free fit of the
# concatenation returns the truth -- the model drops the junk frames, as every model does by
# default (pRF_gaussian.m keeps all 168 stimulus volumes, which the port's matlab=True reproduces:
# on this session its model is then NaN; tests/test_prf_retinotopy_subject.py).
RET_FRAMES, RET_JUNK, RET_TR = 168, 8, 1.5
RET_STEPS, RET_CYCLES, RET_DUTY = 16, 10, 0.25        # volumesPerCycle, numCycles, dutyCycle
#: (stimulus type, mglRetinotopy direction, the scan's description), in mglDoRetinotopy's order
RET_RUNS = (("wedges", -1, "wedges CW"), ("wedges", 1, "wedges CCW"),
            ("rings", 1, "rings expanding"), ("rings", -1, "rings contracting"))
#: the four runs' stimfiles: (name, start, end) -- tutorial 1's 261204_stim01.mat first
RET_STIMFILES = (("261204_stim01.mat", "04-Dec-2026 15:02:11", "04-Dec-2026 15:06:24"),
                 ("261204_stim02.mat", "04-Dec-2026 15:08:40", "04-Dec-2026 15:12:53"),
                 ("261204_stim03.mat", "04-Dec-2026 15:15:02", "04-Dec-2026 15:19:15"),
                 ("261204_stim04.mat", "04-Dec-2026 15:21:30", "04-Dec-2026 15:25:43"))
#: the display (myscreen): pixels, distance and size in cm, refresh rate
RET_SCREEN = dict(screenWidth=800.0, screenHeight=600.0, displayDistance=57.0,
                  displaySize=(31.0, 23.25), framesPerSecond=60.0)
RET_EPI_SHAPE = (28, 24, 18)
RET_EPI_OFFSET = (0.0, -30.0, 3.0)                    # mm, the slab's centre in frame B
#: intensity 120 (0-based), inside the head; around it the anatomy comes back over
#: RET_UNIFORM_TAPER voxels (no sharp edge at its border)
RET_UNIFORM = (slice(4, 24), slice(7, 17), slice(6, 12))
RET_UNIFORM_TAPER = 2
#: the two blocks of voxels with pRFs: (x, y, z) slices; left hemisphere (x < the slab's centre)
#: for the right visual field, right hemisphere for the left one
RET_BLOCKS = {"left": (slice(6, 12), slice(9, 15), slice(7, 11)),
              "right": (slice(16, 22), slice(9, 15), slice(7, 11))}
#: polar angle (degrees, counter-clockwise from the right horizontal meridian) along x, from the
#: block's first column; eccentricity (degrees) along y, posterior (foveal) first; the same pRF
#: in the block's four slices; sigma = RET_SIGMA0 + RET_SIGMA_SLOPE * eccentricity
RET_ANGLES = {"left": (75.0, 45.0, 15.0, -15.0, -45.0, -75.0),
              "right": (105.0, 135.0, 165.0, 195.0, 225.0, 255.0)}
RET_ECCENTRICITIES = tuple(1.5 * 1.4 ** k for k in range(6))     # 1.5 to 8.07 deg
RET_SIGMA0, RET_SIGMA_SLOPE = 0.5, 0.2
RET_AMPLITUDE = 2.0                                    # percent: each voxel's largest response
RET_NOISE = 1.0                                        # SD, against the baseline of 120
#: mgl's trace numbers in a stimfile of mglRetinotopy (initScreen's six, then addTraces': the
#: fixation task's segment/phase/response/fixStair, mglRetinotopy's maskPhase and blank, then
#: its task's segment/response/phase by initTask)
RET_TRACES = dict(volume=1, fix_segment=8, fix_phase=9, fix_response=10, fix_stair=11,
                  maskPhase=12, blank=13, segment=14, response=15, phase=16)
RET_TRACE_NAMES = ("volume", "segmentTime", "responseTime", "taskPhase", "fixationTask",
                   "ignoredVolumes", None, "segment", "phase", "response", "fixStair",
                   "maskPhase", "blank", "segment", "response", "phase")


def retinotopy_image_size(screen=None):
    """myscreen.imageWidth / imageHeight (degrees) of RET_SCREEN: mglVisualAngleCoordinates with
    mgl's defaults (calibration proportion 0.5, square pixels) -- the coordinates the port's pRF
    reader draws the masks in, on its screen of a tenth of the pixels (the same proportions)."""
    s = dict(RET_SCREEN, **(screen or {}))
    w, h = (np.degrees(2 * np.arctan(0.5 * d / s["displayDistance"])) for d in s["displaySize"])
    nx, ny = round(s["screenWidth"] / 10), round(s["screenHeight"] / 10)
    xpix, ypix = w / nx, h / ny
    if xpix != ypix:
        pix = (xpix + ypix) / 2
        w, h = pix * nx, pix * ny
    return float(w), float(h)


def retinotopy_stimulus(stim_type, direction, image_width, image_height):
    """mglRetinotopy's ``stimulus`` struct for wedges or rings (initRetinotopyStimulus: the radii,
    the 16 wedge masks -- two semicircles each, today's mglRetinotopy -- and the 16 ring masks,
    inner disc and outer annulus), with the run's settings as mglDoRetinotopy passes them."""
    from mrpytools.mlab import mcolon
    steps, duty = RET_STEPS, RET_DUTY
    min_r = 0.5
    max_r = np.floor(min(image_width / 2, image_height / 2) / 0.25) * 0.25
    wedge_angle = 360 * duty
    wedge_step = 360 / steps
    dc = duty * steps / (steps - 2)
    ring_size = (dc * (max_r - min_r)) / (1 - dc)
    lo, hi = min_r - ring_size, max_r + ring_size
    eps = 0.1
    ring_min = np.maximum(0, mcolon(lo, (eps + max_r - lo) / (steps - 1), max_r + eps).ravel())
    ring_max = mcolon(min_r, (hi - min_r) / (steps - 1), hi).ravel()
    angles = mcolon(0, wedge_step, 360 - wedge_step).ravel() + 90 + wedge_angle / 2
    mask_r = max_r + 1
    wx, wy = [], []
    for a in angles:
        top = np.radians(mcolon(a, 1, a + 180).ravel())
        bottom_angle = a - wedge_angle
        bottom = np.radians(mcolon(bottom_angle - 180, 1, bottom_angle).ravel())
        wx.append(cell_row([(mask_r * np.cos(top))[None, :], (mask_r * np.cos(bottom))[None, :]]))
        wy.append(cell_row([(mask_r * np.sin(top))[None, :], (mask_r * np.sin(bottom))[None, :]]))
    element_angle = 5.0
    a_all = np.radians(mcolon(0, element_angle, 360).ravel())
    ix, iy, ox, oy, oc = [], [], [], [], []
    for k in range(ring_min.size):
        ix.append((ring_min[k] * np.cos(a_all))[:, None])
        iy.append((ring_min[k] * np.sin(a_all))[:, None])
        r = np.array([ring_max[k], max_r + 1, max_r + 1, ring_max[k]])
        quad_x = np.zeros((4, a_all.size))
        quad_y = np.zeros((4, a_all.size))
        for j, ang in enumerate(mcolon(0, element_angle, 360).ravel()):
            a4 = np.radians(np.array([ang, ang, ang + element_angle, ang + element_angle]))
            quad_x[:, j] = r * np.cos(a4)
            quad_y[:, j] = r * np.sin(a4)
        ox.append(quad_x)
        oy.append(quad_y)
        oc.append(np.full((3, a_all.size), 0.5))
    stype = 1.0 if stim_type == "wedges" else 2.0
    first = (0 if direction == 1 else 1) + round(steps / 2)       # currentMask, half cycle
    return MatStruct(
        stimulusType=stype, direction=float(direction), dutyCycle=duty, numCycles=float(RET_CYCLES),
        initialHalfCycle=1.0, volumesPerCycle=float(steps), stepsPerCycle=float(steps),
        xOffset=0.0, yOffset=0.0, imageWidth=float(image_width), imageHeight=float(image_height),
        minRadius=min_r, maxRadius=float(max_r), elementAngleSize=element_angle,
        elementRadiusSize=2.0, elementRadialVelocity=7.5, wedgeAngle=wedge_angle,
        wedgeStepSize=wedge_step, ringSize=float(ring_size), ringRadiusMin=ring_min[None, :],
        ringRadiusMax=ring_max[None, :], maskWedgeX=cell_row(wx), maskWedgeY=cell_row(wy),
        wedgeN=float(len(wx)), maskInnerX=cell_row(ix), maskInnerY=cell_row(iy),
        maskOuterX=cell_row(ox), maskOuterY=cell_row(oy), maskOuterC=cell_row(oc),
        ringN=float(ring_min.size), blanks=0.0, fixedRandom=0.0, backgroundType=1.0,
        barContrast=1.0, currentMask=float(first))


def retinotopy_mask_sequence(direction, n_volumes=RET_FRAMES):
    """The mask each volume shows (1-based), as mglRetinotopy's timing gives them and the pRF
    reader takes them (a volume shows the mask set one refresh after its trigger; for volume 8,
    where trial 1's 8th segment jumps to trial 2, trial 2's first): volumes 1-7 the half cycle's
    7 masks, volumes 8-167 10 whole cycles of 16, volume 168 (the stimulus ended at its trigger)
    the last mask again."""
    mask = (0 if direction == 1 else 1) + round(RET_STEPS / 2)
    seq = []
    for vol in range(1, n_volumes + 1):
        steps = 0 if vol >= 8 + RET_CYCLES * RET_STEPS else (2 if vol == 8 else 1)
        for _ in range(steps):
            mask = 1 + (mask + direction - 1) % RET_STEPS
        seq.append(mask)
    return np.array(seq)


def write_retinotopy_stimfile(path, stim_type, direction, start, end, n_volumes=RET_FRAMES,
                              screen=None):
    """An mgl stimfile of mglRetinotopy (the section's comment): myscreen with its events, task
    (fixation task, then mglRetinotopy's), stimulus. ``n_volumes`` scanner triggers, 1.5 s apart,
    the first 2.3 s after the program started; screen refreshes at 60 Hz."""
    s = dict(RET_SCREEN, **(screen or {}))
    fps = s["framesPerSecond"]
    t0, t1, tr = 1000.0, 1002.3, RET_TR
    tr_ = RET_TRACES

    def tick_of(t):                       # the refresh during which t falls (tick 1 starts at t0)
        return int(np.floor((t - t0) * fps)) + 1

    def frame_time(tick, k=0):            # mglGetSecs early in a refresh (k-th call)
        return t0 + (tick - 1) / fps + 0.0004 + 0.0001 * k

    events = [(1, frame_time(1), tr_["fix_phase"], 1.0, 0.0, 0.0),
              (1, frame_time(1, 1), tr_["phase"], 1.0, 0.0, 0.0)]
    vol_t = t1 + tr * np.arange(n_volumes)
    for k, t in enumerate(vol_t, start=1):                    # tickScreen: volnum before the +1
        events.append((tick_of(t), float(t), tr_["volume"], 1.0, k - 1.0, 1.0))
    mask = (0 if direction == 1 else 1) + round(RET_STEPS / 2)
    last = {}

    def write(tick, k, trace, value, volnum, force=0.0):
        if force or last.get(trace) != value:
            events.append((tick, frame_time(tick, k), trace, float(value), float(volnum), force))
            last[trace] = value

    def segment(tick, seg, volnum):
        nonlocal mask
        write(tick, 0, tr_["segment"], seg, volnum, 1.0)
        mask = 1 + (mask + direction - 1) % RET_STEPS
        write(tick, 1, tr_["blank"], 0.0, volnum)
        write(tick, 2, tr_["maskPhase"], mask, volnum)

    n_trials = RET_CYCLES + 1
    for vol in range(1, min(n_volumes, 8 + RET_CYCLES * RET_STEPS - 1) + 1):
        tick = tick_of(vol_t[vol - 1]) + 1                    # the refresh after the trigger
        if vol <= 7:
            segment(tick, vol, vol)
        elif vol == 8:
            segment(tick, 8, vol)                             # (then jumpSegment(task, inf))
            segment(tick + 1, 1, vol)                         # trial 2, the next refresh
        else:
            segment(tick, 1 + (vol - 8) % RET_STEPS, vol)
    end_tick = tick_of(vol_t[-1]) + 1                         # the trial ends: phase 2
    write(end_tick, 0, tr_["phase"], 2.0, n_volumes)
    events.sort(key=lambda e: (e[0], e[1]))
    n = len(events)
    row = lambda i: np.array([[e[i] for e in events]], dtype=float)  # noqa: E731
    image_width, image_height = retinotopy_image_size(screen)
    names = [np.zeros((0, 0)) if nm is None else nm for nm in RET_TRACE_NAMES]
    myscreen = MatStruct(
        stimfile=os.path.abspath(path), displayname="projector", screenNumber=1.0,
        screenWidth=s["screenWidth"], screenHeight=s["screenHeight"],
        displayDistance=s["displayDistance"], displaySize=np.array([s["displaySize"]]),
        framesPerSecond=fps, frametime=1.0 / fps, imageWidth=image_width,
        imageHeight=image_height, background="gray", volnum=float(n_volumes),
        starttime=start, endtime=end, time=t0, endtimeSecs=frame_time(end_tick + 1) + 0.05,
        tick=float(end_tick + 1), numTraces=16.0, stimtrace=16.0, traceNames=cell_row(names),
        ignoreInitialVols=0.0, makeTraces=0.0, saveData=1.0,
        events=MatStruct(n=float(n), tracenum=row(2), data=row(3), ticknum=row(0),
                         volnum=row(4), time=row(1), force=row(5)))
    seglen = np.array([[0.8, 0.8, 0.8, 0.8, 0.8, 2.0]])          # (easyFixTask 1)
    no_rand = MatStruct(n_=0.0, calculated_n_=0.0, names_=cell_row([]), varlen_=np.zeros((1, 0)))
    fixation = MatStruct(
        taskFilename="fixStairInitTask.m", taskID=1.0, numTrials=np.inf, numBlocks=np.inf,
        seglen=seglen, segmin=seglen.copy(), segmax=seglen.copy(),
        getResponse=np.array([[0.0, 0, 0, 0, 0, 1]]), timeInVols=0.0, timeInTicks=0.0,
        waitForBacktick=0.0, segmentTrace=float(tr_["fix_segment"]),
        phaseTrace=float(tr_["fix_phase"]), responseTrace=float(tr_["fix_response"]),
        fixStairTrace=float(tr_["fix_stair"]), parameter=MatStruct(default=1.0),
        randVars=no_rand, block=MatStructArray([MatStruct(parameter=MatStruct(default=1.0),
                                                          trialn=1.0)]))
    ones = np.ones((1, RET_STEPS))
    retinotopy = MatStruct(
        taskFilename="mglRetinotopy.m", taskID=2.0, numTrials=float(n_trials), numBlocks=np.inf,
        seglen=ones.copy(), segmin=ones.copy(), segmax=ones.copy(),
        synchToVol=np.zeros((1, RET_STEPS)), getResponse=np.zeros((1, RET_STEPS)),
        timeInVols=1.0, timeInTicks=0.0, waitForBacktick=1.0, fudgeLastVolume=1.0,
        maskPhaseTrace=float(tr_["maskPhase"]), blankTrace=float(tr_["blank"]),
        segmentTrace=float(tr_["segment"]), responseTrace=float(tr_["response"]),
        phaseTrace=float(tr_["phase"]), parameter=MatStruct(default=1.0),
        randVars=MatStruct(blank=np.zeros((1, n_trials)), n_=1.0, calculated_n_=0.0,
                           names_=cell_row(["blank"]), varlen_=np.array([[float(n_trials)]])),
        block=MatStructArray([MatStruct(parameter=MatStruct(default=1.0), trialn=1.0)
                              for _ in range(n_trials)]))
    stimulus = retinotopy_stimulus(stim_type, direction, image_width, image_height)
    stimulus.currentMask = float(mask)
    savemat(path, {"myscreen": myscreen,
                   "task": cell_row([cell_row([fixation]), cell_row([retinotopy])]),
                   "stimulus": stimulus})


def _quiet(*_args, **_kwargs):
    pass


class RetinotopySubject(Subject):
    """Tutorials 6-7's session (the section's comment): tutorials 1-3's head and session
    position, the retinotopy runs on the slab ``qE`` (RET_EPI_SHAPE), their stimfiles and the
    truth -- ``voxels`` (n x 3, 0-based indices of the voxels with a pRF), ``truth`` (n x 3: x, y,
    sigma in degrees, in the coordinates of the pRF reader's stim.x / stim.y: by default the
    drawn pixels' centres), ``gain`` (n: the
    response per unit of the model), ``model[run]`` (n x 168: pRFv2's 'gaussian' model of each
    voxel, the stimulus image of every volume times its pRF, convolved with the canonical HRF),
    ``offset[run]`` (n: the model's mean that each run's baseline takes out), ``stim[run]`` (the
    pRF reader's stim struct). ``noise``: the SD of the white noise (RET_NOISE; 0 for noise-free
    runs). ``stimfile_dir``: where the stimfiles are written and read back (a temporary folder,
    deleted afterwards, by default)."""

    def __init__(self, seed=0, noise=RET_NOISE, stimfile_dir=None):
        import tempfile
        self._make_head(seed)
        self.qE = grid(EPI_VOXEL, RET_EPI_SHAPE)
        self.qE[:3, 3] += RET_EPI_OFFSET
        self.base = self.sample(self.T @ self.qE, RET_EPI_SHAPE)
        self.base = uniform_region(self.base, RET_UNIFORM, 120.0, RET_UNIFORM_TAPER)
        self.noise = float(noise)
        # the truth: one pRF per voxel of the blocks
        voxels, truth = [], []
        for side, (sx, sy, sz) in RET_BLOCKS.items():
            for i in range(sx.start, sx.stop):
                for j in range(sy.start, sy.stop):
                    for k in range(sz.start, sz.stop):
                        ecc = RET_ECCENTRICITIES[j - sy.start]
                        ang = np.radians(RET_ANGLES[side][i - sx.start])
                        voxels.append((i, j, k))
                        truth.append((ecc * np.cos(ang), ecc * np.sin(ang),
                                      RET_SIGMA0 + RET_SIGMA_SLOPE * ecc))
        self.voxels = np.array(voxels, dtype=int)
        self.truth = np.array(truth, dtype=float)
        self.responding = np.zeros(RET_EPI_SHAPE, bool)
        self.responding[tuple(self.voxels.T)] = True
        # the stimfiles, read back by the port's pRF reader, and the model of every voxel
        if stimfile_dir is None:
            with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as folder:
                self._models(folder)
        else:
            self._models(stimfile_dir)
        # the runs
        rng = np.random.default_rng(seed + 6)
        self.runs = []
        for run in range(len(RET_RUNS)):
            data = np.repeat(self.base[..., None], RET_FRAMES, axis=3)
            data[tuple(self.voxels.T)] *= 1.0 + self.response(run) / 100.0
            if self.noise:
                data += rng.normal(scale=self.noise, size=data.shape)
            self.runs.append(data.astype(np.float32))

    def write_stimfiles(self, folder):
        """The four runs' stimfiles (RET_STIMFILES) into ``folder``; returns their paths."""
        os.makedirs(folder, exist_ok=True)
        paths = []
        for (stim_type, direction, _), (name, start, end) in zip(RET_RUNS, RET_STIMFILES):
            paths.append(os.path.join(folder, name))
            write_retinotopy_stimfile(paths[-1], stim_type, direction, start, end)
        return paths

    def _models(self, folder):
        from mrpytools.analysis.prf import hrf as prf_hrf
        from mrpytools.analysis.prf import models as M
        from mrpytools.analysis.prf.stimulus import pRFGetStimImageFromStimfile
        paths = self.write_stimfiles(folder)
        self.stim = [pRFGetStimImageFromStimfile(p, verbose=0, disp=_quiet) for p in paths]
        fp = MatStruct(rfType="gaussian", stimX=self.stim[0].x, stimY=self.stim[0].y,
                       timelag=1.0, tau=0.6, exponent=6.0, diffOfGamma=0.0, amplitudeRatio=0.3,
                       timelag2=2.0, tau2=1.2, exponent2=6.0,
                       concatInfo=MatStruct(isConcat=False, n=1.0))
        model = M.model_by_name("pRF_gaussian")
        p = model.get_fit_params(fp, self.truth)
        rf = model.rf(fp, p)
        op = M.prepare_stim(self.stim)
        self.hrf = prf_hrf.get_canonical_hrf(p.canonical,
                                             M.median(np.diff(np.ravel(self.stim[0].t))))
        self.model = [model.get_model_response(fp, rf, self.hrf, p, i, op)
                      for i in range(1, len(self.stim) + 1)]
        # each run's baseline: concatTSeries' processing of B (1 + c (m - offset)) is
        # 1 + c (processed m) exactly when offset is the mean of the kept frames' m after the
        # linear trend is taken out (eventRelatedDetrend; the filter keeps the mean)
        self.offset = [_detrended_mean(m[:, RET_JUNK:]) for m in self.model]
        peak = np.max([m[:, RET_JUNK:].max(axis=1) for m in self.model], axis=0)
        self.gain = RET_AMPLITUDE / 100.0 / peak

    def response(self, run):
        """The responding voxels' signal in run ``run`` (0-based), percent of the baseline: n x
        168, ``100 gain (model - offset)``."""
        return 100.0 * self.gain[:, None] * (self.model[run] - self.offset[run][:, None])

    def truth_map(self, field):
        """A map of RET_EPI_SHAPE: 'x', 'y', 'sigma', 'eccentricity' or 'polarAngle' (degrees,
        0-360) of the voxels with a pRF, NaN elsewhere."""
        x, y, s = self.truth.T
        values = {"x": x, "y": y, "sigma": s, "eccentricity": np.hypot(x, y),
                  "polarAngle": np.degrees(np.arctan2(y, x)) % 360}[field]
        out = np.full(RET_EPI_SHAPE, np.nan)
        out[tuple(self.voxels.T)] = values
        return out


def _detrended_mean(m):
    """The mean of each row of ``m`` after eventRelatedDetrend (the slope of a fit of [t/(n-1),
    1], t = 0 .. n-1, taken out; the intercept kept)."""
    m = np.asarray(m, dtype=float)
    n = m.shape[-1]
    t = np.arange(n) / (n - 1)
    A = np.column_stack([t, np.ones(n)])
    slope = (np.linalg.pinv(A) @ m.reshape(-1, n).T)[0]
    return m.mean(axis=-1) - slope * t.mean()


def uniform_region(image, region, value, taper):
    """``image`` with ``value`` in ``region`` (a tuple of slices) and, over ``taper`` voxels
    around it, a linear blend back to the image: a voxel d voxels away (Chebyshev distance) gets
    the weight 1 - d / (taper + 1) on ``value``."""
    out = np.array(image, dtype=float)
    idx = np.indices(out.shape)
    d = np.zeros(out.shape)
    for axis, sl in enumerate(region):
        d = np.maximum(d, np.maximum(sl.start - idx[axis], idx[axis] - (sl.stop - 1)))
    w = np.clip(1 - d / (taper + 1), 0, 1)
    return w * value + (1 - w) * out
