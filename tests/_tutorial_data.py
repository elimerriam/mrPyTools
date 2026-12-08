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
        self.volume = brain(VOLUME_SHAPE, seed)
        self.qA = grid(VOLUME_VOXEL, VOLUME_SHAPE)
        self.T = rigid(5.0, (3.0, -2.0, 1.5)) @ rigid(3.0, (0.0, 0.0, 0.0), axis=0)
        self.qB_anat = grid(ANATOMY_VOXEL, ANATOMY_SHAPE)
        self.qE = grid(EPI_VOXEL, EPI_SHAPE)
        self.anatomy = self.sample(self.T @ self.qB_anat, ANATOMY_SHAPE)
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
