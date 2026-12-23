# Differences from MATLAB mrTools: pRF (v2): the fitting core and the application side

Part of [the index of differences from MATLAB](../differences.md).

## pRF analysis (v2) (2026-12-01 / 12-02): the port of the gru plugin pRFv2

Analysis > pRF Analysis (v2), from gru/plugins/pRFv2 (not mrTools' own Plugin/pRF: the user's decision). Two parts: the fitting core (analysis/prf/fit.py, models.py, hrf.py, optim.py) and the application side (analysis/prf/stimulus.py, driver.py, merge.py, gui.py, plot/prfplot.py, plugins/pRFv2.py). MATLAB check scripts: validation/prffit_check.m and prf_check.m (README), on the user's 7T retinotopy session, read only.

### pRF (v2): the fitting core -- differences from MATLAB

(Part F of the pRFv2 port, 2026-12-01: `src/mrpytools/analysis/prf/fit.py`, `models.py`,
`hrf.py`, `optim.py`. To be merged into docs/differences.md by the main session.)

What is ported: gru/plugins/pRFv2's `pRFFit.m` except its stimulus part (getStim,
checkStimForAverages, pRFGetStimImageFromStimfile: analysis/prf/stimulus.py) -- parseArgs (both
calling conventions), setFitParams with the constraint dialog, the prefit, getModelResidual, the
three algorithms, the outputs, dispModelFit, the interrogator form -- the seven model files
(`models/pRF_*.m`), the HRFs (getCanonicalHRF, getGammaHRF, thisGamma, rmHrfTwogammas),
scaleAndOffset, applyConcatFiltering, `fminsearch/fminsearchbnd.m` (transcribed on top of
mlab.fminsearch) and the lsqnonlin that 'levenberg-marquardt' runs. Not ported:
`fminsearch/fminsearchcon.m` (nothing in pRFv2 calls it). Not in MATLAB: the port's own rfType
'gaussian-elliptical' (model pRF_elliptical, 2026-12-03: the next subsection), the port's own
HRF option 'GLMsingle library' (fitParams.hrfType, 2026-12-03: the subsection after it) and the
port's own rfType 'divNorm-neural' (model pRF_divNormNeural, 2026-12-04: the subsection after
the HRF option's).

API: `pRFFit(v, scanNum, x, y, z, **kw)` with MATLAB's varargin names as keywords (`prf_fit` is
the same function), returning MATLAB's fit struct as a MatStruct or None; `pRFFit(v, overlayNum,
scan, x, y, s, roi, fitTypeParams=..., shift_down=...)` is the interrogator form, and
`prf_fit_interrogator(v, overlayNum, scan, x, y, s, roi, shift_down=False)` the function to
register as the 'pRFFit' interrogator (it returns None: the figure is shown by dispModelFit).
Python-only keywords: `matlab=True` (MATLAB's behaviour where the port fixes something, below),
`disp=` / `warn=` (message sinks; default `mlr.disp` / `mlr.warn` with a view, the logging module
without one), `progress=` (`progress(fraction, text)` while the prefit is computed: MATLAB's
disppercent), `optim_info=` (a dict filled with the optimizer's other outputs, which pRFFit
drops: fval or resnorm, exitflag, output), `concatInfoIsOwn=` (below), `model=` (the model file
to fit, one of `models.model_candidates(rfType)` -- for 'gaussian-DoG-CSS' 'pRF_DoG_CSS' or
'pRF_divNorm' --; the driver and pRFPlot pass an analysis' own: "An analysis keeps its model"
below), `literal_power=` (pRF_DoG_CSS's power as its file writes it, NaN where MATLAB's is
complex; None: `models.DOG_CSS_LITERAL_POWER`), `double=` (the fit's model with double stimulus
products; None: `fit.fit_in_double`). `stim` may also be a
`models.StimOperator` (below). A MATLAB-style argument of the port's own: `hrfIndex=` (a
GLMsingle library HRF, 1-based: the HRF option's subsection below). For the driver:
`fit.prepare_fit_constraints` (also with
`model=`), `fit.fit_in_double`, `fit.check_hrf_type`, `fit.SCAN_LENGTH_WARNING`,
`models.prepare_stim`,
`models.clear_caches`, `models.analysis_model`, `models.dog_css_power`; switches
`fit.MATLAB_LM_SINGLE`, `fit.MATLAB_INTERROGATOR_PREFIT`, `models.DOG_CSS_MODEL`,
`models.DOG_CSS_LITERAL_POWER`.

#### Worker calls

Given `stim`, `concatInfo`, `prefit`, `tSeries`, `framePeriod`, `junkFrames` and `paramsInfo` --
pRF.m's per-voxel call -- pRFFit touches neither `mlr` nor a view (`v` may be None), and imports
nothing of `mrpytools.core` (tests/test_prf_fit.py runs such a call in a spawned process). All
inputs and outputs are picklable. The module switches that change the numbers
(`fit.MATLAB_LM_SINGLE`, `models.DOG_CSS_MODEL`, `models.DOG_CSS_LITERAL_POWER`) are read only
where the call is not given the choice -- `double=`, `model=` (or paramsInfo), `literal_power=`
--, and the driver gives all three to its worker processes: a switch set in the GUI process does
not reach a spawned process (until 2026-12-02 `MATLAB_LM_SINGLE` did not reach them: with it on,
a run in worker processes fitted 'levenberg-marquardt' in double, one in the computing thread in
single).

* A call without a view never asks and never draws: where setFitParams would show the
  'Set parameter constraints' dialog (defaultConstraints off, 'levenberg-marquardt' or
  'nelder-mead-bnd', no initParams given) it raises RuntimeError, and dispFit draws nothing.
  The driver asks first, on the GUI thread, with
  `fit.prepare_fit_constraints(v, scanNum, fitTypeParams, stim, concatInfo=None)`: setFitParams
  up to and including the model's setParams, the dialog and MATLAB's printed '(pRFFit)
  Parameter x [min:... max:...] (1:...)' lines (or the constraints-ignored message) -- what
  MATLAB's first pRFFit call does inside pRF.m --; it returns the paramsInfo (minParams,
  maxParams, initParams, paramNames, paramDescriptions) to pass to every later call, which
  then neither asks nor prints them again (MATLAB's setFitParams skips the block when
  initParams is given). Cancel keeps the default constraints, as MATLAB ('(pRFFit) Using
  default constraints'); None only without a stimulus (MATLAB's pRFFit returns [] before
  setFitParams then).
* `concatInfoIsOwn=True` (a Python-only keyword): the concatInfo given is the one pRFFit would
  have made itself -- the driver builds it in its prepare stage, MATLAB's first call (which
  passes none) makes it --, so its isConcat is kept (false for a plain scan); without it a
  concatInfo passed in is marked isConcat true, as MATLAB marks the one pRF.m passes to the
  voxels' calls (kept below).
* MATLAB's global `gpRFFitStimImage` (getStim's stimulus cache) is analysis/prf/stimulus.py's.
* MATLAB's global `gpRFFitTypeParams` -- the interrogator's parameters, and the last prefit -- is
  kept for the interrogator form only, in a registered memo cache ("pRFFit interrogator",
  cleared by close_session; MATLAB keeps it until `clear global`).
* The stimulus as matrices: `models.prepare_stim(stim, double=False)` returns a
  `StimOperator` -- the stim cell with each `im` Fortran-ordered (single kept single) and its
  frames as pixels x frames matrices (views of the images; with `double=True` double copies,
  made there, once) -- which pRFFit takes as its `stim`. `StimOperator.arrays()` gives the
  operator as named arrays ('x1', 'y1', 't1', 'im1', ..., 'mat1', ... for a double operator
  on single frames, and 'keep1', 'pmat1', ... the pruned frames of the lean objective, below)
  and `StimOperator.from_arrays(d)` rebuilds it, also from np.memmap
  arrays without a copy: the driver writes them once per job to .npy files and the workers
  memory-map them. For 'levenberg-marquardt' the driver prepares a double operator
  (`prepare_stim(stim, double=fit.fit_in_double(fitTypeParams, matlab))`); given a plain stim
  cell, pRFFit converts the frames to double for each call (the right numbers, only slower).
  There is no process-wide cache of double copies any more (until 2026-12-02 a registered memo
  cache kept them per process: up to ~1.7 GB in the GUI process, ~210 MB in each worker);
  `models.clear_caches()`, which the driver calls when a job ends, empties any cache the core
  registers (none now).
* The scan-length warning (pRFFit's mrWarnDlg "Data length of ... does not match stimfile
  length ...") is given by every call with the mismatch -- the first call and each voxel's
  (MATLAB's parfor workers print it once per voxel) -- with the same text for every voxel of a
  scan (`fit.SCAN_LENGTH_WARNING` is its start): a driver relays each warning text once per
  scan.
* The prefit-only result keeps MATLAB's `fit.modelResponse` = the whole prefit matrix (7623 x
  frames: 76 MB for the concatenation) -- a driver should not send it back from a worker.

#### Numerics

* `stim.im` is single in MATLAB (pRFGetStimImageFromStimfile saves it so) and MATLAB's `double
  .* single` is single: `sum(sum(rfModel.*stim.im(:,:,k)))` rounds the RF to single and sums in
  single. The port does the same -- the RF rounded to float32, the products and sums float32 in
  a BLAS matrix product -- so a model time course agrees with MATLAB's to single-precision
  rounding (the order of the sums differs), not bit for bit; everything after the stimulus
  products is double in MATLAB's order of operations. A double stimulus (synthetic tests) is
  computed in double. The prefit's 7623 model responses are computed as matrix products in
  batches of 256 (`PREFIT_BATCH`; MATLAB's parfor over getModelResidual).
* `median` is MATLAB's (an even count: `a + (b-a)/2`); colons (`0:sampleRate:25`, the prefit
  grid, eventRelatedDetrend's `0:1/(n-1):1`) are MATLAB's bit for bit (`mlab.mcolon`); `pinv`
  keeps MATLAB's rank rule `max(size)*eps(norm)`; `corr` is the Statistics Toolbox's Pearson
  (centred by `sum/n`, NaN for a constant series); applyConcatFiltering is transcribed
  (signalproc's eventRelatedDetrend computes the same regression another way).
* **Models that run off say no RuntimeWarning** (2026-12-08; found by tutorial 7): gaussian-css
  fitted with nelder-mead (unbounded) on a voxel without a response can drive its exponent to
  hundreds -- of the 56 voxels without a response in tutorial 7's ROI, 7 ended between 166 and
  536 --;
  the model's values then square beyond float64 (corr's `x'*x`) or reach Inf, and the filter's
  FFT, its product with the filter and the mean taken out give Inf / NaN. numpy said up to eight
  kinds of RuntimeWarning for it (overflow in matmul, fft, ifft; invalid values in fft, ifft,
  multiply, the mean's sum and subtract), once per process -- in every worker process of a run.
  The results are handled where they arrive (scaleAndOffset leaves a model holding Inf / NaN and
  returns the series as the residual; corr's NaN is the nelder-mead objective; MATLAB's arithmetic
  gives the same numbers without a word), so `models.corr` and `models.apply_concat_filtering`
  now compute with these floating-point exceptions quiet, as gaussian_rf, the css power,
  convolveModelResponseWithHRF and the lean objective already did. No number changes (an
  errstate changes none: 13 runaway and ordinary fits of null voxels and the 56 of tutorial 7's,
  bit for bit; tests/test_prf_retinotopy_subject.py, tests/test_prf_models.py).
* getCanonicalHRF is computed again for every run of every evaluation in MATLAB; the port keeps
  the last one per call (the same arguments give the same HRF).
* Subnormal singles: on Raw scan 1, 8 of the 7623 prefit grid points (narrow RFs far from every
  stimulated pixel) have stimulus products that are all subnormal singles (nonzero, below
  2^-126). A BLAS that flushes subnormals to zero (Apple's Accelerate may, MATLAB's may) makes
  such a row 0 -- NaN after the normalisation, never the prefit's choice --, one that does not
  (OpenBLAS in the sandbox) a finite row. The reference test counts these rows and allows
  exactly them to differ.
* **The lean objective of the nonlinear fits** (2026-12-03; `analysis/prf/lean.py`,
  `fit.LEAN_OBJECTIVE`, pRFFit's `lean=`): the optimizers (nelder-mead, nelder-mead-bnd,
  levenberg-marquardt) evaluate the model's own formula -- models.Model's pieces, which
  getModelResponse runs too -- with separable Gaussian RFs (pRF_elliptical, whose RF is not
  separable: its own elliptical_rf at the kept pixels -- the next subsection), the stimulus
  pixels that are zero in
  every frame dropped (`StimOperator.pruned`: made at the lean objective's first use and kept on
  the operator; arrays() adds 'keep{i}' and 'pmat{i}' for the workers, made for the files
  without being kept, `arrays(pruned=False)` leaves them out), the HRF convolution, junk frames
  and filtering as matrices built by pushing impulses through the existing functions, and
  scaleAndOffset / corr in closed form where they provably agree with pinv / corr to rounding --
  elsewhere getModelResidual itself (a slope clipped at 0 or of uncertain sign, within a factor
  1024 of pinv's rank cut, NaN / Inf, subnormal products that change the model; a resampled
  model, a hipass filter of another length or a fitParams value of a type the per-fit cache's
  fingerprint cannot take exactly: the whole fit; 30 evaluations in a row left to it: the rest
  of the fit). Its floating-point exceptions are quiet (as gaussian_rf's and
  convolveModelResponseWithHRF's), so it adds no RuntimeWarning. **Not changed**: every number
  pRFFit reports for given parameters (r2, r, modelResponse, rfModel, canonicalModel), the
  prefit, getModelResponse, pRFPlot and the interrogator (which draws every evaluation, so
  keeps getModelResidual) -- getModelResidual's, bit for bit the code before (23,516 arrays
  compared, every model, precision, matlab, single scan and concatenation with junk frames;
  after the review fixes again 28,004 values -- getModelResidual, the prefit, getModelResponse
  and whole fits with `lean=False` --, also with a blank run).
  **May differ: the optimizer's path, and so a fit's ends** -- its params and with them r2,
  polarAngle, eccentricity, std --, within the optimizer's tolerance. In double
  ('levenberg-marquardt') the lean objective equals getModelResidual's to rounding (-corr
  within 2e-14; the residual vector within ~5 eps of the series' norm, which is up to 1.4e-12
  of the residual's own norm for a near-perfect fit); in single (nelder-mead's, MATLAB's
  precision) the products over the kept pixels are the same dot products in another blocking
  (~1e-7 of their scale; equal where no pixel is dropped). An end moves where a comparison of
  objective values is decided by that rounding: in single precision with an aperture almost
  every nelder-mead end moves (for pRF_gaussian by ~1e-4 of the parameters), within the
  optimizer's tolerance (test_prf_fit_reference.py's criterion; the MATLAB reference tests
  pass); along a flat direction of a model the series hardly determines (gaussian-divs'
  gain, divNorm's constants, pRF_DoG_CSS's surround and amplitudes under levenberg-marquardt)
  the parameters can move by factors at nearly the same r2 (within ~1e-3 on synthetic voxels);
  for voxels that the unbounded nelder-mead drives far off the screen, whether the end's scaled
  model is constant -- r2 0 by default, NaN or a rounding value with `matlab=True` ("The r2 of a
  scaled model that is constant") -- may change. Synthetic voxels (143 x 192 pixels, 108 frames,
  single-threaded, tests/test_prf_lean.py and the benchmark of 2026-12-03): with a disc
  aperture (58 % of the pixels kept) nelder-mead(-bnd) 2.4-3.5 x faster per voxel,
  levenberg-marquardt 2.0-2.4 x, 1 of 84 nelder-mead ends identical; with full-field bars
  (nothing dropped) 1.5-2.2 x and 1.2-1.4 x, 78 of 84 identical; levenberg-marquardt's
  finite-difference Jacobian magnifies any rounding difference, so its ends differ within its
  tolerances. A fit where every evaluation falls back (betaEachScan with a blank run) costs ~2 %
  more than getModelResidual alone (15-20 % before the 30-in-a-row rule). Memory: the pruned
  copy of the frames (the kept part of the stimulus; none when nothing is dropped), only where
  the lean objective runs -- in the computing thread (one worker) on the scan's operator, in a
  worker process memory-mapped from the job's files; the GUI process of a run in worker
  processes makes it only while it writes those files, and a prefit-only run or LEAN_OBJECTIVE
  off in the computing thread never.

#### Fixes by default (`matlab=True` gives MATLAB's)

| what | MATLAB | port |
|---|---|---|
| **'gaussian-DoG-CSS' fits pRF_DoG_CSS.m** (the user's decision of 2026-12-02) | prfModel's `otherwise` runs `@pRF_divNorm` -- its comment says `% 'gaussian-DoG-CSS'`, but "Only need to change this line to specify a new model" was changed to divNorm when divNorm was added --, so pRF_DoG_CSS.m is never run: every analysis MATLAB made with this rfType holds divNorm fits (eight parameters named as divNorm's) | the model its name says, models/pRF_DoG_CSS.m (seven parameters: x, y, rfWidth, surroundWidth, centerAmplitude, surroundAmplitude, exponent), with that file's two bugs fixed (rows below: the frame count on a concatenation; the power of a negative drive sign-preserving, not complex); its constraints, initParams, constraint dialog (its file sets paramMin / paramMax), prefit (initParams(4:end) = [4 1 0 1]: no surround, exponent 1 -- the gaussian's prefit, bit for bit, whichever power), overlays (polarAngle and eccentricity of its centre, rfHalfWidth its rfWidth), canonical and pRFPlot follow. A run that fits it says once "(pRF) 'gaussian-DoG-CSS' fits pRF_DoG_CSS.m; MATLAB's pRFv2 fits the divNorm model for this rfType (its prfModel's catch-all), so analyses made by MATLAB with it are divNorm fits (models.DOG_CSS_MODEL = 'pRF_divNorm' reproduces MATLAB)" (`models.DOG_CSS_WARNING`; prepare, before the constraint dialog; the pRFFit interrogator once per parameters asked) -- and when the run saves its analysis, ". MATLAB's pRFPlot and its Continue cannot use the analysis this run saves (its pRFPlot computes divNorm from these seven parameters and stops; its Continue fits divNorm and stops at the merge)" (`models.DOG_CSS_SAVE_NOTE`; "What MATLAB does with the port's 'gaussian-DoG-CSS' analyses", below). `models.DOG_CSS_MODEL = "pRF_divNorm"` or `matlab=True` (pRFFit's, pRF's) fit MATLAB's divNorm. An analysis that already holds fits keeps its model ("An analysis keeps its model", below) |
| **'levenberg-marquardt' with a single stimulus** | lsqnonlin's forward finite-difference Jacobian (step `sqrt(eps)*|x|`) of a model computed in single precision is rounding noise: measured with the port computing in single as MATLAB (`matlab=True`) on his concatenation, the Jacobian's columns are off by 245-570 %, and the fits stop early (step tolerance) at worse points -- e.g. voxel [68 19 16] rfHalfWidth 0.74 against the optimum's 1.06, r2 0.801 against 0.810 (MATLAB's own fits: the check script) | the fit's model (every evaluation of the nonlinear fit, the final r2, getModelResponse) is computed with the stimulus products in double for 'levenberg-marquardt'; the fits then reach the optimum: on his concatenation the three algorithms agree (parameters within ~2e-3 on the voxels with signal, r2 within 1e-5); on Raw scan 1 'nelder-mead', unconstrained, leaves the screen (x = 87-148 deg on three of four voxels tried, r2 NaN on one), while 'levenberg-marquardt' and 'nelder-mead-bnd' end at the same bound (x = 14.3 or y = 8.1: the stimulus extent rounded) and agree with each other. The prefit stays single (it only picks the start). The other algorithms stay single as MATLAB: their tolerances (1e-4) are far above single rounding. pRFGUI's help says "Levenberg-marquardt seems to get stuck in local minimum": this is probably why. MATLAB's single precision alone (without matlab=True's crashes): `fit.MATLAB_LM_SINGLE = True`. **Open to his decision** (below) |
| gaussian-hdr (pRF_gaussianhdr.m) and pRF_DoG_CSS.m on a concatenation | the model of run i is given `runTransition(i,2)` frames -- the run's END in the concatenation -- so from run 2 on its length is not the run's, and getModelResidual's resample indexes stimT past its end: MATLAB stops ("Index exceeds the number of array elements"). pRF_DoG_CSS.m has the same line (`nFrames = fitParams.concatInfo.runTransition(i,2)`) | the run's own frame count (the same for a single scan: one run's runTransition is [1 nFrames]) |
| **The junk frames the models drop** (2026-12-08; found by tutorial 6, the bug policy: a data error) | the stimulus images cover every volume of a run's stimfile, the junk ones too, while the data of a run lack its junk frames (a concatenation's runs: `concatInfo.junkFrames(i)` / `totalJunkedFrames(i)`; a scan's own junkFrames, which pRFFit adds to totalJunkedFrames once). The model files disagree on what they drop from run i's response: pRF_gaussian.m none (its line is commented out: "Maybe uncomment this later"), pRF_css.m / pRF_diffGaussian.m / pRF_divGaussian.m `junkFrames(i)` when isConcat, pRF_gaussianhdr.m / pRF_DoG_CSS.m / pRF_divNorm.m (and pRFModelTemplate.m) `totalJunkedFrames(i)`. pRF_gaussian's model of a run with junk frames -- 168 frames for a run of 160 on tutorial 6's session (8 junk frames, mglRetinotopy's half cycle) -- is resampled from t = 0, before the stimulus' first time (NaN there), and shifted by the junk frames; on a concatenation the filter spreads the NaN over the run, so the model is NaN in every frame and every voxel's fit fails (r2 NaN): MATLAB's default model cannot fit a concatenation of runs with junk frames. The junkFrames rule drops none on a concatenation of averages (averageTSeries dropped the junk frames: junkFrames 0, totalJunkedFrames 8), whose models are then shifted and resampled. pRFFit's scan-length warning ('(pRFFit) Data length of 160 for scan 1 (concatNum:1) does not match stimfile length 168') comes for every run with junk frames | every model -- MATLAB's files and the port's own 'gaussian-elliptical' and 'divNorm-neural' -- drops the run's `totalJunkedFrames(i)` (`models.Model.junk`, `models.total_junked_frames`; 0 where concatInfo has none). Checked to be the stimfile's volumes before the run's first frame of data in every case (tests/test_prf_retinotopy_subject.py): a scan with junk frames (pRFFit's own concatInfo: its totalJunkedFrames, 0 for a raw scan, plus its junkFrames), a concatenation of raw runs with junk frames (junkFrames plus the frames junked before, per run), a concatenation of averages (averageTSeries' count, the averaged scans' junkFrames), runs without junk frames (0) -- mrTools' convention, which getStimvol uses too (it takes the same count off each run's events). Every model's response then has the run's frames (pRF_gaussianhdr's and pRF_DoG_CSS's allocation, the run's frames, padded to the stimulus'): on tutorial 6's noise-free concatenation of four runs the driver's Gaussian fit returns the truth (2e-3 deg, r2 1 - 1e-7, levenberg-marquardt and nelder-mead-bnd), and every model that contains the Gaussian has the noise-free data as its model at its nested point (within 2e-5 of the range: the data are float32) and returns the truth from its nested start -- which MATLAB's rules made unavailable on runs with junk frames (models.nests_gaussian_in: the model must drop pRF_gaussian's frames). The lean objective, the prefit, the nested start, the GLMsingle library's path and crossval.py's held-out predictions use the same pieces (`matlab` passed to `Model.after` / `drop_junk`). The scan-length warning compares the run's frames with the stimulus' less the junk frames the model drops -- it says when the model will be resampled, stimulus and run not pairing -- with "less its N junk frames" after MATLAB's text where there are some. `matlab=True` keeps each file's own rule (`Model.file_junk`: pRF_elliptical pRF_gaussian's, none; pRF_divNormNeural pRF_divNorm's) and MATLAB's warning. MATLAB's analyses: pRF_gaussian's on runs with junk frames were NaN; the junkFrames models' on a concatenation of averages were shifted (refit them). The user's 7T session has no junk frames: its MATLAB comparisons are unaffected |
| betaEachScan with applyFiltering off and a model that is resampled (its length not the run's) | resample gives the run's model as a column (squeeze of the timeseries' Data; the check script records the orientation, misc.resampleRowData), scaleAndOffset gets `thisModelResponse'` -- a row -- and `pinv(designMatrix)*tSeries` stops (incorrect dimensions) | every run's model and series are columns: it fits |
| **A prefit-only fit's r2 and r** (2026-12-08; found by tutorial 7, the bug policy: a data error) | pRFFit.m reports the prefit's inner product: `tSeriesNorm = (tSeries-mean(tSeries))/sqrt(sum(tSeries.^2))` (line 192), `r = fitParams.prefit.modelResponse*tSeriesNorm`, `fit.r2 = maxr^2`, `fit.r = maxr` (lines 194-208; pRF.m's `r(i,:) = fit.r` puts maxr into every run's column of d.r). The prefit's rows are unit vectors -- each run's model is centred (applyConcatFiltering, line 1076, or line 410 without filtering) before the row is divided by its norm (lines 163/173) --, but the series is divided by the norm of the series before its mean is taken out. A single scan's series has been made mean 0 (percentTSeries with subtractMean, line 70), so maxr is the correlation -- smaller by under 1 % for a scan with junk frames: percentTSeries takes out the mean over the file's frames, before the junk frames are dropped (lines 84-92) --; a concatenation filtered with 'Detrend and highpass' carries concatInfo.hipassfilter (concatTSeries.m lines 416-418), so pRFFit skips percentTSeries (line 69, "not necessary for concats"), and its series is concatTSeries' percent signal: divided by its mean, the mean not subtracted (values around 1: concatTSeries.m lines 69 and 340-355); maxr is then the correlation times sqrt(sum((t-mean(t)).^2)/sum(t.^2)) -- about the series' SD in units of its mean --, and r2 some ten thousand times smaller than the fit's: on tutorial 7's concatenation (1 % noise) 3.2e-5 to 5.5e-5 against the full fits' 0.34-0.52 on the responding voxels (the factor 1/11,000), on his 7T concatenation 0.0012 against 0.81 for voxel [68 19 16] (1/660). (A concatenation made with 'Detrend only' or 'None' carries no hipassfilter: pRFFit's percentTSeries makes its series mean 0, and maxr is the correlation.) The grid point it picks is unaffected (the factor is the same for every grid point), but the r2 overlay of a prefit-only analysis -- and any threshold on it -- means nothing on a concatenation | what the nonlinear fit reports, at the prefit's point: getModelResidual at the prefit's parameters (the best grid point's x, y and rfHalfWidth with the model's initParams(4:end); with the GLMsingle library the joint prefit's HRF) in the fit's precision, r2 by the algorithm's formula -- levenberg-marquardt `1-sum((residual-mean(residual)).^2)/sum((tSeries-mean(tSeries)).^2)`, nelder-mead(-bnd) `corr(modelResponse,tSeries)^2`: the full fit's own code (fit.py `_fit_r2`, `_prefit_only_r2`) -- and r its per-run correlations (1 x runs, as a fit's). On tutorial 7's responding voxels 0.335-0.519 (the full fits 0.339-0.525), on [68 19 16] 0.797 (0.810). The point, bestFitVoxel, the parameters, polarAngle, eccentricity and rfHalfWidth are MATLAB's; a single scan's r2 is MATLAB's to rounding (but for the < 1 % above). A voxel whose best grid point correlates negatively gets what a fit ending there reports -- 0 (scaleAndOffset clips the amplitude at 0: a constant model, the next row) --, where MATLAB squares the negative correlation. The evaluation draws nothing (MATLAB's prefit-only interrogator click draws no fit). Cost: one model evaluation per voxel -- on his 7T concatenation (7623 grid points, 1,244 frames) 2.7 ms per voxel became 9.2 ms (nelder-mead) or 12.4 ms (levenberg-marquardt, in double); a full fit takes 100-400 ms. `matlab=True` (pRFFit's, pRF's): MATLAB's maxr^2 and maxr. Analyses made before -- MATLAB's, the port's before 2026-12-08 -- keep their prefit-only r2 (run them again: a prefit-only run is quick); a continued prefit-only analysis made before would join its new voxels' r2 to the old voxels' MATLAB r2 |
| **The r2 of a scaled model that is constant** (2026-12-11; found by tutorial 7's tests on his Mac) | where scaleAndOffset makes the model a constant -- it clips the amplitude at 0 (`max(beta(1),0)`: the model correlates negatively with the series), or pinv drops the model's column (its rank rule: a model tiny against sqrt(T), an RF the stimulus does not reach -- a voxel without a response can end there, or start there: the prefit normalises each grid point's response, so the tail of an RF off the stimulus competes with the others) -- the fit's r2 is 0/0 up to rounding: NaN where the constant's mean comes out exact, a rounding value where it does not, which one depending on the arithmetic (the reference runs: MATLAB's correlations a few 1e-18 to 1e-17; the port NaN on his Mac's numpy 2.5 where the sandbox's numpy 2.2 gave ~1e-15). maskOverlay lets a NaN through a clip (`| isnan(overlayData)`), so such a voxel shows through a threshold on r2 with its polar angle on one computer and not on another: tutorial 7's voxel (5, 9, 8), without a response, had r2 3e-29 in the sandbox and NaN on his Mac, where it showed in step 5's thresholded map and step 8 counted 127 voxels fitted instead of 128 | r2 0 -- the model explains nothing --, whatever the algorithm, for the fit's r2 and a prefit-only fit's (fit.py `_constant_scaled`: the scaled model constant to 8 ulps; with betaEachScan every run's part): the same on every computer, and hidden by any threshold on r2. The optimizer's objective is unchanged (the fit's path, its parameters, polarAngle, eccentricity, rfHalfWidth and r are as before), and so is a model with a NaN or Inf (r2 NaN). `matlab=True`: the computation's own value |
| the interrogator's prefit | MATLAB's global keeps the last prefit and reuses it for any scan of any group while quickPrefit matches: wrong start points between scans of the same length, an error between scans of different lengths (Raw 168 frames, the concatenation 1244) | reused only for the same group, scan, rfType, model file (and pRF_DoG_CSS's power), flips, time shift, filtering, HRF parameters (canonicalFunction and canonicalParams too) and junk frames (`fit.MATLAB_INTERROGATOR_PREFIT = True` gives MATLAB's reuse for any scan and group -- but never another model's prefit: MATLAB has one model per rfType, while the port's 'gaussian-DoG-CSS' runs pRF_DoG_CSS and, for an analysis MATLAB made, divNorm; until 2026-12-02 the switch reused a divNorm prefit for a pRF_DoG_CSS click) |
| pRF.m's prefit in the interrogator's global | every pRFFit call with a prefit stores it in `gpRFFitTypeParams.prefit`, pRF.m's calls too: after a pRF run with the global empty, the next pRFFit interrogator click took that struct (holding only a prefit) for its parameters and failed (no diffOfGamma field) | not ported: only the interrogator stores its prefit |
| pRFFit's progress display in a fresh MATLAB session | the serial prefit loop calls `disppercent(i/n)`, and `disppercent(inf)` after it, but starts a disppercent (`disppercent(-inf,...)`) only when fitParams.verbose is 1 (pRFFit.m lines 147-180): in a MATLAB session in which nothing has started one yet the global gDisppercent has no field verbose, and pRFFit stops ('Unrecognized field name "verbose"'). Inside mrLoadRet an earlier call has always started one; prffit_check and prf_check, which call pRFFit directly, stopped there in his run of 2026-12-02 (they start one first now) | no global display state: the prefit's progress goes to the job runner's progress bar (or nowhere) |
| setFitParams' constraint dialog for divNorm (rfType 'divNorm'; 'gaussian-DoG-CSS' with `matlab=True` or `models.DOG_CSS_MODEL = "pRF_divNorm"`) | the model sets no paramMin / paramMax (its lines are commented out): MATLAB stops when defaultConstraints is off | the dialog shows no limits (minmax -Inf..Inf). pRF_DoG_CSS.m -- what 'gaussian-DoG-CSS' runs by default -- sets them (`[-inf -inf 0 0 -inf -inf -inf]` to `inf`): its dialog shows them, with its constraints (`[ext(1) ext(2) 0 0 0 -inf -5]` to `[ext(3) ext(4) inf inf inf 0 5]`) |
| no 'algorithm' field (an API call) | setFitParams reads it before setting its default: MATLAB stops (only in the setParams block: a call given initParams -- the voxels' calls -- does not stop; an empty 'algorithm' does not stop either: the constraints-ignored message names no algorithm, then the default is set) | the default 'nelder-mead-bnd' is used. `matlab=True` stops where MATLAB stops, and only there |
| a model longer than the stimulus times (resample) | resamples run i's model on `stim{1}.t`, the first run's times | run i's own `stim{i}.t`; an index error past their end as MATLAB |
| a run's time series and model of different lengths | `keyboard` (the debugger) | ValueError with MATLAB's message |
| an unknown rfType | prints a header, then fails inside the model with an empty RF | ValueError after the header |
| **pRF_DoG_CSS.m's power** (what 'gaussian-DoG-CSS' runs; the user's decision of 2026-12-02) | `power(pPlus*p.B1 + pMinus*p.B2, p.exp)`, after the HRF convolution: wherever that drive is negative -- a surround that outweighs the centre (Gaussians of unit height, so a surround 3 times as wide sums 9 times as much stimulus: on his Raw scan 1 a surround amplitude of -0.1 makes 70 of 168 frames negative, centre 1.5, surround 4 deg), the undershoot of a difference-of-gammas HRF (diffOfGamma: even without a surround) -- a non-integer exponent gives a complex number (the principal value), and the rest of pRFFit gets complex numbers (MATLAB never runs the file, so what follows is not known) | **the sign-preserving power** `sign(drive)*abs(drive)^exponent`, still after the HRF as in the file (`models.dog_css_power`: `|drive|^exponent` negated where the drive is negative, so a drive of exactly 0 keeps the file's `0^exponent`). Equal to the file's wherever MATLAB's is real with an odd integer exponent (1 included) and wherever the drive is not negative; different for a negative drive to an even integer exponent (MATLAB's `|drive|^exponent`, the port's minus that) and where MATLAB's is complex (the port's value is minus its magnitude). `models.DOG_CSS_LITERAL_POWER = True`, pRFFit's `literal_power=True` or `matlab=True` give the file's formula: NaN where MATLAB's is complex (the rest of pRFFit is real), the behaviour until 2026-12-02. With it a run's model is all NaN, once its mean is removed, as soon as one of its frames is: with diffOfGamma every model was NaN at every frame, so every fit failed (on a synthetic bar experiment: levenberg-marquardt never left its start, the prefit's point, nelder-mead stayed next to it, r2 0.96-0.97 for a series the model fits exactly; nelder-mead-bnd ended with r2 NaN); 'levenberg-marquardt' stopped early even without a surround (surroundAmplitude starts on its bound 0, and trial points beyond it were NaN models: exitflag 2 after 18 iterations at r2 0.9989, exponent 0.59 for a true 0.7); a negative surround was never fitted (with a true surroundAmplitude of -0.05 and exponent 0.7, levenberg-marquardt ended at surroundAmplitude 0, r2 0.992). (Until 2026-12-02 this row said that lsqnonlin rejects such a trial point: that holds for the nelder-mead objective, `-corr`, which is NaN; for 'levenberg-marquardt' scaleAndOffset returns a NaN model's time series itself as the residual -- finite, so snls' fault tolerance never sees it: the step is refused by the ratio test, and the Jacobian's finite differences among such points are 0.) With the sign-preserving power the same experiments fit: levenberg-marquardt recovers that true model (x, y, both widths and the exponent to 1e-6, the amplitudes' ratio -0.05 to 3e-7, r2 1 - 1e-13), also with diffOfGamma; nelder-mead fits diffOfGamma models (r2 1 - 4e-13). nelder-mead-bnd keeps surroundAmplitude at its start, which is its bound (the file's maxParams 0): fminsearchbnd's transformation there (x = ub - z^2, z = 0) is flat, so its simplex does not leave it (r2 0.992 for the true -0.05) -- as it would in MATLAB; pRFGUI's default algorithm, nelder-mead, is unbounded. The driver reads the switch when a run is prepared and passes it to its worker processes |

#### An analysis keeps its model (mrPyTools' own, with the 'gaussian-DoG-CSS' decision)

Since 'gaussian-DoG-CSS' fits another model in the port (pRF_DoG_CSS) than in MATLAB (divNorm),
an analysis' rfType no longer tells which model its voxels hold. Every scan's `d` tells it
already: `d.paramsInfo.paramNames` (and the rows of `d.params`) are the model's own --
divNorm's eight names for a MATLAB-made 'gaussian-DoG-CSS' analysis, DoG-CSS's seven for one the
port made (`models.analysis_model(rfType, d)`: the names, else the parameter count, else
nothing). No field is added to the analysis: MATLAB-made analyses have none, and MATLAB reads the
port's analyses back -- its pRFMergeParams handles `d` as a cell (no struct concatenation),
pRFPlot reads fields by name, so an extra field would most likely be harmless, but nothing needs
it. The rule: nothing computes an analysis' voxels with another model than theirs.

* **pRFPlot** (plot/prfplot.py) computes a stored voxel's model time course with the analysis'
  model (pRFFit's `model=`), and fits a voxel the analysis did not fit with it too; it says once
  per analysis "(pRFPlot) The voxels of analysis 'pRF' (rfType 'gaussian-DoG-CSS') were fitted
  with pRF_divNorm.m (MATLAB's pRFv2 fits the divNorm model for 'gaussian-DoG-CSS'): its model time
  courses and fits are computed with it" when that is not what the rfType runs now (which
  analyses it has named is a registered memo cache, emptied with the others when the session
  closes; until 2026-12-02 a module-level set that was never emptied). A shift-click
  fits with the parameters asked again (the dialog's rfType and today's dispatch). `matlab=True`
  does not change a stored analysis' model either. (The analysis does not record pRF_DoG_CSS's
  power: its model time courses follow today's `models.DOG_CSS_LITERAL_POWER` / `matlab=True`.)
  pRFFit itself does the same with parameters
  given: a call given paramsInfo fits the model its paramNames name (getModelResponse without
  paramsInfo: the count of its params -- an old analysis without d.paramsInfo); a `model=` that
  disagrees with them is refused (ValueError).
* **Continue existing analysis** (pRFGUI's dialog: `params.mergeAnalysis`): the new voxels are
  fitted with the model the analysis' voxels were fitted with -- the analysis saveAnalysis will
  merge into: its file `<group>/pRFAnal/<saveName>.mat` when the run saves and the file exists
  (saveAnalysis' Merge joins the file's analysis, not the view's), else the group's analysis of
  that name in the view, else its file --, and prepare says
  "(pRF) Continuing analysis 'pRF': its voxels were fitted with pRF_divNorm.m (MATLAB's pRFv2 fits
  the divNorm model for 'gaussian-DoG-CSS': its prfModel's catch-all), so the new voxels are
  fitted with it too -- one analysis holds the fits of one model (a new analysis with these
  settings would fit pRF_DoG_CSS.m)". Chosen over refusing: Continue means "with the same
  parameters" (pRFGUI's help), and it keeps his MATLAB analyses continuable in the port (MATLAB
  continuing its own analysis fits divNorm too); refusing would leave only a new analysis.
  prepare refuses before anything is computed -- every case where the merge would refuse after
  hours of fitting (until 2026-12-02 only the first was checked, and only on the view's
  analysis): the analysis holds a model the settings cannot run at all (another rfType's: a
  script's params; "(pRF) Analysis 'pRF' cannot be continued with these settings: ..."); the
  view's analysis and its file hold different fits (a view's analysis not saved, a file another
  window wrote: "(pRF) Analysis 'pRF' cannot be continued: the analysis in the view holds fits of
  ..., its file ... holds fits of ... (Save the view's analysis under another name ... or load
  the file's, and continue that one.)") -- before the stimulus is read or the constraint dialog
  asked; the analysis' scans already hold two models or parameter sets (likewise); the settings'
  parameters (prepare_fit_constraints' paramsInfo.paramNames, else their count) are not the
  analysis' -- gaussian-hdr with diffOfGamma switched, 8 parameters against 5 ("... these
  settings would add fits of ... -- saveAnalysis' Merge would not join them"), after the
  constraint dialog, before any voxel. A run that does not save (no merge) continues the view's
  analysis. Also with `matlab=True` (MATLAB would fit its own dispatch and its pRFMergeParams
  then stop at the horzcat of 7- and 8-row params, after the computation).
* **saveAnalysis' Merge** (pRFMergeParams): two analyses whose scans hold fits of different
  models (or parameter sets: gaussian-hdr with and without diffOfGamma) are not merged --
  `merge.ModelMismatch` with both models named (every pair of scans compared), a
  `filesave.MergeRefused`, which saveAnalysis reports as its other refusals: the message said
  (mlr.warn), nothing written, the new analysis kept in the view, None returned; Save All goes
  on with the other analyses; pRF's install (a file changed between prepare and install) says it
  and returns its d. (Until 2026-12-02 the error was raised: out of File > Save, stopping Save
  All at the pRF analysis -- the later ones unsaved -- and out of the install after it had
  installed.) MATLAB's horzcat of the params stops when their lengths differ (7 against 8:
  "Dimensions of arrays being concatenated are not consistent") and mixes silently when they
  agree (e.g. gaussian-hdr's 5 and gaussian-divs' 5) -- and whatever the models when they are
  on different scans (a scan only the old analysis holds is copied over unchecked).
* What MATLAB does with the port's 'gaussian-DoG-CSS' analyses (the run says so when it saves
  one: `models.DOG_CSS_SAVE_NOTE`): its overlays display as any; pRFPlot and its pRFFit compute
  divNorm with seven parameters and stop ("Index exceeds the number of array elements": divNorm's
  getFitParams reads `params(8)`); Continue fits divNorm -- after the whole computation -- and
  its merge stops at the horzcat of 8 and 7 rows, inside saveAnalysis, which leaves two things
  behind: pRF.m's overwritePolicy preference stays 'Merge' (pRF.m sets it before saveAnalysis
  and puts the old value back only after it returns; the preference is saved), and the file's
  analysis stays loaded in the view as 'tmpAnalysis' (saveAnalysis loads it so to merge, and
  deletes it after the merge). Merged with another scan's divNorm fits, MATLAB mixes the two
  models in one analysis without a word.

#### Kept as MATLAB

* **'levenberg-marquardt' is lsqnonlin's default algorithm, trust-region-reflective**: pRFFit
  passes `optimset('MaxIter',inf,'Display',...)` with no 'Algorithm'. The port reconstructs it
  in numpy (optim.py: definev scaling, the 2-D subspace of the scaled Newton step and gradient
  solved exactly by trust/seceqn/rfzero, truncation by `theta = max(.95,1-optnrm)` and the
  reflection, perturb, the ratio test and radius update, forward differences, TolFun = TolX =
  1e-6, MaxFunEvals 100*n). Taken from MATLAB itself (snls.m of R2013a, whose lines a public
  profiler report shows, and the iterative display of lsqnonlin's documentation, where
  Func-count grows by n+1 at every iteration, rejected ones too: funcCount =
  (n+1)*(iterations+1) in its examples): **the Jacobian is computed at every trial point,
  accepted or not** -- so MaxFunEvals (100*n) stops MATLAB after about 100*n/(n+1) iterations,
  and the port counts and stops alike (until 2026-12-02 the port computed it only at accepted
  points: more iterations before MaxFunEvals, a smaller funcCount) --; **a trial residual with
  an Inf, NaN or complex element** (snls' "fault tolerance") is rejected and shrinks the
  region, `delta = min(nrmsx/20,delta/20)`, keeping the last ratio (the port had shrunk it
  4 x more and set the ratio to -Inf); LAMBDA is the gradient at the bounds within
  ActiveConstrTol (sqrt(eps)) of x, lower `g`, upper `-g` (the port had |g| within 1e-6).
  Assumed, not visible in what is public: **the scaled Newton direction is the minimum-norm
  least-squares solution** of `(D*J'*J*D + DG) v = -D*J'*f` (the least-squares problem
  `[J*D; sqrt(DG)] v = -[f; 0]`: what MATLAB's full-bandwidth preconditioner factorises --
  lsqnonlin's default PrecondBandWidth Inf, SubproblemAlgorithm 'factorization' --; MATLAB
  regularises that preconditioner when the matrix is singular, and its conjugate gradients
  stay in the range), with posdef from the matrix's smallest eigenvalue (0 only for negative
  curvature beyond rounding, which a sum of squares cannot have). Until 2026-12-02 the port
  used a Cholesky factorisation: a singular matrix -- a parameter the residual does not depend
  on, a zero Jacobian column -- set posdef 0, which also switched off the first-order exit, and
  the step went along the null direction (an exponential fit with an unused fourth parameter
  stopped with exitflag 3 at a sum of squares of 2.9e-7 instead of 6e-23, the unused parameter
  drifting to 1008); now that parameter stays at its start and the fit is the 3-parameter one,
  iteration for iteration. Also uncertain: the start point's shift into the bounds (the port
  replaces an infeasible start by the box centre, startx) and whether the step test is
  relative in R2025b (its message says "relative size of the current step"; the port tests
  the absolute step against TolX). The check script settles what it can: it records
  output.algorithm, iterations, funcCount (the reference test asserts MATLAB's =
  (n+1)*(iterations+1)), exitflag, firstorderopt, message, resnorm and the solution on clean
  test problems, and one call in pRFFit's own seven-argument form (the objective's extra
  arguments after the options, which R2023a+ could also read as linear constraints); the voxel
  fits are compared at their ends.
* A concatInfo passed in is marked `isConcat = true`, also pRF.m's own single-scan concatInfo
  returned by the first call: with `matlab=True` (the model files' own junk frames) pRF_css /
  pRF_diffGaussian / pRF_divGaussian then drop `concatInfo.junkFrames(i)` frames in the
  per-voxel calls, in the first call (the prefit) not; by default every model drops
  totalJunkedFrames(i), isConcat or not (the row "The junk frames the models drop" above).
  Invisible on his data (no junk frames). (The driver's first call passes its own concatInfo
  with `concatInfoIsOwn=True`, which keeps MATLAB's first-call value.)
* The nelder-mead fits get `(tSeries-mean(tSeries))/var(tSeries.^2)` (a scale: correlation does
  not see it); r2 is then `corr(model, tSeries)^2` with the unscaled series. For an RF run so far
  off the screen that its model is ~1e-14, pinv drops the model (MATLAB's rank rule) and the
  sign of its weight is rounding noise: a negative one is clipped to 0 -- as in MATLAB, though
  not necessarily for the same voxels. (Its r2, 0/0 up to rounding, is reported as 0 since
  2026-12-11: the table above, "The r2 of a scaled model that is constant".)
* 'nelder-mead' is unconstrained: fits can leave the screen (the port's fit of Raw scan 1
  voxel [68 19 16] ends at x = 147 deg).
* The prefit normalises each response by the norm of the response before its mean is taken out
  (`./sqrt(sum(modelResponse.^2))`); the time series likewise -- the grid point it picks is
  MATLAB's (each run's model is centred, and the series' factor is the same for every grid
  point); what a prefit-only fit reports as its r2 and r is fixed by default (the table above,
  "A prefit-only fit's r2 and r").
* parseArgs reads a 'quickPrefit' argument but uses only fitTypeParams' field; setFitParams'
  flip defaults are fields 'xFlip' / 'yFlip' (unused); the scan-length warning prints
  `runTransition(i,2)` where it says "Data length"; the prefit message says "using 1
  processors" (the port's batches run in one process).
* pRFGUI's HRF fields contingent on diffOfGamma (amplitudeRatio, timelag2, tau2, exponent2) are
  [] while it is off: the model files copy them into `p.canonical` as they are and getGammaHRF
  never reads them (until 2026-12-02 the port raised KeyError for them: every run from the
  dialog with its defaults failed). Only a missing field is MATLAB's error. pRF.m's
  `rawParams(:,1)` (a column) is read as the row it equals.
* dispModelFit (the interrogator's live figure, 'pRFFit_getModelResidual') is redrawn at every
  evaluation in MATLAB; the port redraws at most 20 times a second and always shows the last
  evaluation; without a GUI only the last figure is kept; a call without a view draws nothing.
  Its RF panel uses MATLAB's default colormap (plot/prfplot.py's parula). **Fixed by default
  (2026-12-09), `matlab=True` keeps MATLAB's:** the RF is drawn right side up with the
  stimulus' y as the y axis' labels (the RF unflipped, ydir 'normal', MATLAB's `axis xy`);
  MATLAB's `imagesc(stimX(:,1), stimY(1,:), flipud(rfModel'))` (pRFFit.m:487) leaves the axes'
  YDir 'reverse', so its picture is right side up but its y axis is labelled from -h/2 at the
  top to +h/2 at the bottom -- pRFPlot's error, below ("pRFPlot"). The call's `matlab`
  (pRFFit's, the context's) decides; `disp_model_fit(..., matlab=...)` for a direct call.
* The interrogator's parameters are asked through pRFGUI (`analysis/prf/gui.py`:
  `pRFGUI(pRFFitParamsOnly=1, v=v)`, with the call's `matlab`, which reaches the dialog's Display
  stimulus button); a shift-click asks again (MATLAB: CurrentModifier).
* **lsqnonlin's "Square root error in trdog/quad1d"** (found 2026-12-02, open: optim.py, for
  the main session): quad1d finds the step to the trust region's boundary from
  `b = 2*ss'*x` with `sign(b)`, and `sign(0) = 0` loses the positive root -- so when the
  reflected step starts from a step of length 0 (a parameter exactly on its bound whose step
  points out of it: `mmdis = 0`), tau is 0 and quad1d raises, in MATLAB (optim:quad1d:SqrtErr)
  as in the port; nothing catches it, so MATLAB's whole pRF run stops (parfor), and so does
  the port's (the worker's error ends the run). With the sign-preserving power,
  'levenberg-marquardt' fits of 'gaussian-DoG-CSS' reach it: on a synthetic voxel with
  diffOfGamma, surroundWidth at its bound 0 with a step component of -6e-16. (The file's power
  never got that far: its fits stopped at once.) Since 2026-12-15 `optim.MATLAB_QUAD1D`, like
  every module switch a fit reads (`pool.FIT_SWITCHES`), reaches the worker processes through
  `pool.FitStatic`'s snapshot; before, set alone, worker processes took the reflected step while
  one worker (and the interrogator) raised, so the result depended on the number of workers. Since
  2026-12-16 one worker -- which fits in the computing process, reading its switches -- refuses
  to fit, naming the switch, where one changed after the scan's snapshot was taken.

#### Open to his decision (behaviour unchanged until he answers)

* (Answered 2026-12-02: pRF_DoG_CSS.m's power keeps the drive's sign -- the row in the table
  above; `models.DOG_CSS_LITERAL_POWER` gives the file's formula.)
* **'levenberg-marquardt' in double**: keep the fix as the default (the fit's model with double
  stimulus products: the fits reach the optimum), or MATLAB's single precision (its
  finite-difference Jacobian is rounding noise and the fits stop early at worse points;
  `fit.MATLAB_LM_SINGLE = True` gives it now, without matlab=True's other behaviour)?

#### Validation

* 'gaussian-DoG-CSS' (2026-12-02): tests/test_prf_models.py -- the dispatch (default, matlab,
  DOG_CSS_MODEL), the model of stored parameters, pRF_DoG_CSS against a literal transcription of
  the file, with MATLAB's power (complex for a negative drive to a non-integer exponent) and with
  the sign-preserving one: the default minus MATLAB's magnitude at exactly those frames, the
  transcription's values elsewhere -- but minus them for a negative drive to an even exponent;
  the literal power (the switch, `literal_power=True`, matlab=True) NaN at exactly those frames;
  `models.dog_css_power` (odd exponents as numpy's power, a drive of 0, NaN, rows of their own
  exponents); the frame count on a concatenation (MATLAB's with matlab=True, and
  its index error in getModelResidual; the run's own by default); tests/test_prf_fit.py -- the
  first call's paramsInfo, constraints and prefit (the gaussian's, bit for bit), matlab=True and
  DOG_CSS_MODEL give divNorm, the warning once per run (and the interrogator's once per
  parameters asked), `model=` and parameters given (divNorm's paramsInfo fits divNorm, a
  disagreeing model refused), the constraint dialog's limits, noise-free recovery (no surround:
  centre, width and exponent), the interrogator's prefit kept per model (also under
  MATLAB_INTERROGATOR_PREFIT, which reuses across scans), the sign-preserving power's fits
  (levenberg-marquardt recovers surroundAmplitude -0.05 / exponent 0.7, with and without
  diffOfGamma; nelder-mead fits a diffOfGamma model) and the literal power's old failures (the
  switch and the keyword: diffOfGamma models NaN at every frame, the fits at the prefit's point,
  the surround stuck at 0; `literal_power=False` wins over the switch);
  tests/test_prf_driver.py on synthetic sessions -- the run (seven parameters, the overlays from
  them, one warning -- with DOG_CSS_SAVE_NOTE when it saves --, also in two worker processes that
  really start -- one voxel a task, the pool's start spied on --: the warning said once, by
  prepare, never by a worker; the workers fit the job's model whatever the module switch says
  there), the workers' precision and power (MATLAB_LM_SINGLE, DOG_CSS_LITERAL_POWER: two workers
  give one worker's numbers, and the switches change them), a MATLAB-like
  divNorm-under-'gaussian-DoG-CSS' analysis continued
  (divNorm for the new voxels, the message, the merge: every voxel divNorm), plotted (divNorm
  computed, the note once and its memo emptied by close_session, an unfitted voxel fitted with
  divNorm; a port-made analysis with pRF_DoG_CSS) and merged with a pRF_DoG_CSS analysis
  (reported, None, the file unchanged, the analysis kept), a continue refused before computing --
  another rfType's model, the view's analysis against its file (and continued without saving),
  gaussian-hdr's diffOfGamma switched, two parameter sets in the file --, an install whose merge
  is refused (said, d returned); tests/test_edit_filesave.py -- a merge function's MergeRefused
  reported, Save All going on; validation/prffit_check.m part B's
  `dogCss` (MATLAB's pRF_DoG_CSS.m called directly on Raw scan 1's stimulus, six parameter
  vectors, the complex output as real and imaginary parts) and test_prf_fit_reference.py's
  test_dog_css_model_file and part A's pRF_DoG_CSS case (skip until his run; both compare the
  literal power -- NaN where MATLAB is complex -- and the default -- sign(drive) times MATLAB's
  magnitude hypot(real, imag) -- with frames whose drive is within the single products' rounding
  of 0 left out of the sign tests; checked here on records simulated with perturbed single
  products and complex powers on the synthetic and on Raw scan 1's stimulus: they pass, and a
  record with a complex frame made real, a real frame changed by 1 % or a complex frame's
  magnitude changed by 1 % fails).
* tests/test_prf_models.py: every model file's setParams / getFitParams / getModelResponse
  against literal transcriptions written in the tests (loops over frames, as MATLAB), runs 1
  and 2, isConcat on and off, both frame-count rules; batches equal single evaluations; single
  precision within its bound; the HRFs, scaleAndOffset, applyConcatFiltering, corr, median,
  pinv, resample; pRFGUI's [] HRF fields copied, a missing field MATLAB's error; params as a
  row, a column or a vector; prepare_stim and the StimOperator (views, the double copies made
  once, arrays() / from_arrays() through memory-mapped .npy files without a copy, no
  process-wide cache).
* tests/test_prf_optim.py: fminsearchbnd's transformation transcribed, every bound class, fixed
  and infeasible variables, unbounded = fminsearch exactly; lsqnonlin on linear and nonlinear,
  bounded and unbounded problems (stationarity and KKT signs), counts and limits (funcCount =
  (n+1)*(iterations+1), MaxFunEvals), a parameter the residual ignores (the minimum-norm Newton
  direction: it stays put, the fit is the 3-parameter one iteration for iteration), an
  undefined trial point, the helpers (definev, trust against brute force on the disk, quad1d,
  perturb, startx, the Newton direction); scipy's 'trf' as a cross-check when installed.
* tests/test_prf_fit.py: parameter recovery on a synthetic bar experiment for every rfType
  (noise-free: r2 = 1, centre and width -- and css's exponent, the hdr's lag and width --
  recovered) and every algorithm (with and without noise, a two-run concatenation); the prefit
  picks the true grid point; worker calls (v None, and in a spawned process) equal the view
  calls on his session; the constraint dialog; prepare_fit_constraints (asked once on the GUI
  thread, Cancel = defaults, no dialog with its paramsInfo, RuntimeError without a view);
  concatInfoIsOwn; a StimOperator as stim (also memory-mapped) fits exactly as the stim cell;
  pRFGUI's [] HRF fields; the single-precision Jacobian's columns off by more than 50 %, the
  double one's within 1e-5, MATLAB_LM_SINGLE = matlab=True's fit; the scan-length warning's
  text the same for every voxel; betaEachScan without filtering on a resampled model; the other
  call forms; the interrogator (asked once, kept, shift, the keyed prefit); dispModelFit's
  figure (with a view only).
* validation/prffit_check.m (suite 'prffit') and tests/test_prf_fit_reference.py: the module
  docstring of the test gives the tolerances and why. The check script never writes anything
  but the reference (pRFFit calls only; every fitTypeParams has saveStimImage = 0 and
  recomputeStimImage = 0).

#### Speed and memory (the sandbox: 4 cores, one process, multithreaded BLAS)

| scan | prefit (7623 models) | nelder-mead | nelder-mead-bnd | levenberg-marquardt |
|---|---|---|---|---|
| Raw scan 1 (168 frames) | 1.7 s | 0.35 s / voxel (413 evaluations) | 0.24 s (266) | 0.06 s (45; double) |
| Concatenation scan 1 (1244 frames, 8 runs) | 6.7 s | 0.55 s / voxel (104) | 0.55 s (105) | 0.22 s (23; double) |

(top 10 pRFNext voxels; MATLAB's times come from the check script's tic/toc; the
levenberg-marquardt evaluations counted as MATLAB counts them, the Jacobian at every trial
point, measured again 2026-12-02.) Memory of one process fitting the concatenation: the
stimulus 103 MB (single), the prefit matrix 76 MB, a double StimOperator for
'levenberg-marquardt' 206 MB (the caller's: the driver's workers memory-map one file of it);
peak RSS 485 MB (770 MB with the double operator and the first call's prefit in one process).

### pRF analysis (v2): the application side -- differences from MATLAB

The port of gru/plugins/pRFv2's stimulus images (helpers/pRFGetStimImageFromStimfile.m and
pRFFit.m's getStim / checkStimForAverages: `analysis/prf/stimulus.py`), the driver (pRF.m:
`analysis/prf/driver.py`), pRFMergeParams (`analysis/prf/merge.py`), pRFGUI
(`analysis/prf/gui.py`), pRFPlot (`plot/prfplot.py`) and the plugin (pRFv2Plugin.m:
`plugins/pRFv2.py`). The fitting core (pRFFit.m, the models, the optimizers) has its own
document (the fitting core above). Validation: tests/test_prf_stimulus.py,
test_prf_driver.py, test_prf_gui_logic.py (Qt-free), the five pRF GUI tests near the end of
tests/test_gui.py (test_prf_*, Mac), and validation/prf_check.m (suite 'prf', tests/test_prf_reference.py:
a part MATLAB could not run fails its test, but for the two errors MATLAB is known to make --
the bar stimfiles' redraw and a restriction to a base that is not loaded --, which are checked
as such).

#### Stimulus images

##### What the saved images are, and how the port draws them

The 7T retinotopy session's eight runs (Raw scans 1-8, stimfiles 4-7 and 9-12 in its Etc folder)
hold a `pRFStimImage` MATLAB saved into them after the scan: 192 x 108 x 168 (wedges, rings) or
x 143 (bars) single, the stimulus at one time per volume, images as mglFrameGrab returns them (row 1 =
the top of the screen), not yet flipped. Measured against those images, MATLAB drew them with
**mgl 2 (OpenGL)**:

* the stimfiles are from an older mglRetinotopy: a wedge mask is one 270-degree pie (centre,
  271 arc points, centre); filled as OpenGL's GL_POLYGON -- a fan of triangles from the first
  vertex -- it leaves the 90-degree wedge. mgl 3's mglPolygon (Metal) zips the vertices into a
  triangle strip, right only for convex polygons: the pie becomes its arc's convex hull and the
  visible wedge a small cap of the disk. The saved wedges are whole 90-degree sectors;
* the stimulus disk (createMaskImage's mglFillOval) is gluDisk's 60-sided polygon (mgl 2's
  mglFillOval.c: 60 slices), not mgl 3's exact circle;
* the screen's visual angle is mglVisualAngleCoordinates with mgl's defaults --
  visualAngleCalibProportion 0.5, square pixels: 0.148732 degrees per pixel in x and y --
  not the display's own settings the stimfile records (calibration proportion 0.36, no square
  pixels: imageWidth 28.636 x imageHeight 16.228 degrees), with which MATLAB makes stim.x /
  stim.y. (A MATLAB inconsistency: the images are drawn at 28.557 x 16.063 degrees, the grid that
  labels them spans 28.636 x 16.228, edge to edge. Kept until 2026-12-08; since, by default, the
  port labels them with the drawn pixels' centres across 28.557 x 16.063 -- "Fixed by default",
  below, "The stimulus' coordinates" --, MATLAB's grid with `matlab=True`.)
* a pixel is covered when its centre is inside a polygon or on its edge, with the vertices on
  OpenGL's 1/256-pixel grid.

`MglScreen(renderer='opengl')` (the default) draws so. Drawn again from the stimfiles (the mask
phase and blank traces, the trials, mglRetinotopy's stored masks and bar centres), the images
agree with the saved ones -- t, x and y bit for bit:

| run | stimulus | pixels that differ | of | share |
|---|---|---|---|---|
| `*_stim04` | wedges | 252 | 3,483,648 | 0.007 % |
| `*_stim05` | wedges | 252 | 3,483,648 | 0.007 % |
| `*_stim06` | rings | 1118 | 3,483,648 | 0.032 % |
| `*_stim07` | rings | 1066 | 3,483,648 | 0.031 % |
| `*_stim09` | bars | 1200 | 2,965,248 | 0.040 % |
| `*_stim10` | bars | 1200 | 2,965,248 | 0.040 % |
| `*_stim11` | bars | 1200 | 2,965,248 | 0.040 % |
| `*_stim12` | bars | 1200 | 2,965,248 | 0.040 % |

What remains are single lines of pixels whose centres lie within a few hundredths of a pixel of
an edge: the wedges' radial edges at multiples of 22.5 degrees (3 pixels a mask), the ring masks'
73-gon near the pixel centres on it, and in 8 frames of each bar run the line next to the screen's
centre when a bar edge is at +-0.375 degrees (0.021 pixel from a pixel centre: the saved images
cover it, the geometry does not). No snapping or tie rule tried (none, 1/16, 1/256 pixel;
inclusive, top-left; a dilation of the masks) removes all of them at once: they come from how
that GPU rounded, which is not recorded. `renderer='metal'` draws as mgl 3 would (strip
polygons, exact circles, the top-left rule); validation/prf_check.m records what MATLAB draws now
(part A) so that the reference test can tell how close it is. Measured on his MATLAB R2025b with
mgl 3 (2026-12-02): the 'metal' renderer equals MATLAB's redraw **bit for bit** on all four wedge
and ring runs, stim04-07 -- no pixel differs; stim04's and stim05's wedges are mgl 3's small caps,
82,614 pixels set where the saved images have 379,176 -- (in the first run stim04's redraw
stopped, the session's first mgl window grabbing frames of another size: prf_check now draws
once before the runs, and in the run of 16:04 every redraw went through), and the bar
runs MATLAB cannot draw again (no stimulus.backgroundType: "Fixed by default", below).

One image costs 192 x 108 x frames x 4 bytes: 13.9 MB a 168-volume run, 103 MB for the
concatenation's eight runs (single, as MATLAB's).

The class of a drawn image is MATLAB's: ``stim.im(1:w,1:h,iImage) = im'`` makes stim.im at the
first image, of that image's class, and casts the later ones to it -- single (mglFrameGrab's)
when the first volume is drawn, double when it is a blank (createMaskImage's
``zeros(size(maskImage))``) or missing from the stimfile (``zeros(screenWidth,screenHeight)``).
The wedge and ring runs come out single; the bar runs, whose first trial is a blank (barAngle
-1), double when drawn again -- their saved images are single all the same: an earlier version
of the code made them. (Only the products' precision in the models follows: 0 and 1 either way.)

##### Fixed by default (`matlab=True` reproduces MATLAB where it does not stop)

* The bar stimfiles (an older mglRetinotopy) have no `stimulus.backgroundType` and no
  `myscreen.backgroundColor`: MATLAB's redraw (updateRetinotopyStimulus2) stops ('Unrecognized
  field name'); the port takes backgroundType 1 (nothing drawn behind the bars) and myscreen.gray.
* A stimfile of today's mglRetinotopy keeps a wedge mask as two semicircles ({topX, bottomX}):
  MATLAB adds xOffset to the cell and stops; the port draws both.
* checkStimfile reads task 2's name before it checks that there is a task 2 (a barsTask run has
  one task): MATLAB stops; and pRFGetStimImageFromStimfile.m:70 then uses task 2 whatever
  checkStimfile found -- the port uses the task found.
* Blank trials of wedges and rings: MATLAB prints 'Blank trials not yet coded here' and stops
  in the debugger (keyboard); the port draws the volume blank when the stimfile's blank trace
  (stimulus.blank at every segment) says so.
* A volume missing from the stimfile is drawn blank as `zeros(screenWidth,screenHeight)`, which
  MATLAB then transposes into the screenWidth x screenHeight image: it stops unless the screen is
  square; the port draws the blank image of the right shape.
* createMaskImage draws the stimulus disk at (0,0) also when mglRetinotopy's masks are offset
  (xOffset / yOffset): the disk follows the offset.
* The stimfile's own tick times are used when makeTraces made them before (myscreen.makeTraces
  = 1): MATLAB's makeTraces run again starts its ramp at 0 (plot/editstimfile.py, as Edit
  Stimfile).
* barsTask / barsFix frames: MATLAB draws the bars' random dots (and a fixation cross), which
  cannot be drawn again (and its threshold turns the whole screen into stimulus); the port
  draws the bar's aperture.
* getStim's cache (MATLAB's global gpRFFitStimImage) is keyed by scan, group, flips and time
  shift only: another session's scan of the same numbers got the old images; the key holds the
  session's folder too -- and (2026-12-08, the review of tutorial 7) the stimfiles the images are
  drawn from, each with its size and modification time: after a link was changed in the open
  window (Edit > Scan > Set Stimfiles..., Link Stimfile) or a stimfile was replaced, MATLAB's
  next fit used the old images until mrLoadRet restarted (``matlab=True`` keeps MATLAB's key).
  It is a registered memo cache (core/memo.py): closing the session or deleting a view empties
  it.
* checkStimForAverages stops in the debugger for an average with a shiftList / reverseList and
  for an average of concatenations (keyboard): the port raises an error with MATLAB's message
  (shiftList / reverseList) or returns nothing after it (the concatenation cases, as MATLAB
  returns [] after its keyboard).
* **The stimulus' coordinates** (2026-12-08, found by tutorial 6; the user's decision, "Fix by
  default" -- Claude's recommendation had been to keep MATLAB's): MATLAB labels the pixels
  `[stim.x stim.y] = ndgrid(-imageWidth/2:imageWidth/(screenWidth-1):imageWidth/2, ...)`
  (pRFGetStimImageFromStimfile.m:139) -- the first and the last pixel AT the edges of the
  stimfile's imageWidth x imageHeight --, while mgl draws the masks, in degrees, on a screen of N
  pixels whose pixel k covers `[-w/2 + k*w/N, -w/2 + (k+1)*w/N]` (mglVisualAngleCoordinates: w
  the device width of the reader's screen). So every position and size fitted on MATLAB's labels
  is stretched by `N/(N-1) * imageWidth/w` against where the stimulus was drawn: N/(N-1) where the
  stimfile's imageWidth is the drawing's width -- an experiment run with mgl's default
  visual-angle settings on a screen whose tenth keeps its proportions; tutorial 6's session: 80/79
  = 1.0127 in x, 60/59 = 1.0169 in y --, and on the user's 7T session, whose display's settings
  were not the drawing's (the paragraph above), 192/191 x 28.636/28.557 = 1.0080 in x and 108/107
  x 16.228/16.063 = 1.0197 in y. The port by default: x / y at the drawn pixels' centres,
  `(k + 1/2 - N/2)*w/N` across the drawing screen's extent (stimulus.py `to_pixel_centres`,
  `device_size`: the stimfile's displayDistance and displaySize with mgl's defaults, or the
  reader's `visual_angle` -- the numbers MglScreen draws with), for a drawn image and a loaded one
  alike; the struct says so (`stim.coordinates = 'pixel centres'`; kept in an analysis' d.stim,
  which MATLAB reads as its own). What derives from the grid follows it: pRFFit's stimX / stimY,
  stimExtents -- the outermost pixel centres -- and the x / y constraints taken from them, the
  prefit grid (fractions of stimWidth / stimHeight), pRF_elliptical's floor of one stimulus pixel
  (w/N: 0.148732 deg on the 7T images, MATLAB's grid 0.14993). Stimfiles keep MATLAB's grid:
  saveStimImage writes the drawn image with it, as MATLAB does (a struct at the centres given to
  `saveStimImageToStimfile` is put back on the stimfile's grid first), so MATLAB reads every
  stimfile as before, and the port reads every saved pRFStimImage -- MATLAB's, an older port's,
  its own -- as MATLAB's grid and moves it to the drawn centres (one that says 'pixel centres',
  written so by another program, is taken at its word). An analysis keeps its stimulus in d.stim
  (pRFPlot draws a stored voxel's RF and model on it); a continued analysis fits its new voxels
  on its own grid -- MATLAB's for an analysis MATLAB made or the port made before 2026-12-08 --,
  said once per scan, and is refused when the view's analysis and its file hold fits on two
  grids; saveAnalysis' Merge refuses to join fits on two grids (`merge.StimGridMismatch`).
  getStim's cache keys the grid. pRFFit takes `pixel_centres=` for the stimulus it reads itself
  (pRFPlot's fit of a voxel the analysis does not hold uses the reader's default: on an analysis
  made on MATLAB's grid its values, written into the overlays, are then on the drawn grid -- plot/
  prfplot.py would pass the analysis' grid). Tutorial 6's quoted corAnal numbers moved (its
  synthetic responses are made on the reader's default grid). `matlab=True` (the reader's,
  get_stim's, pRF's), `pixel_centres=False` or `stimulus.MATLAB_STIM_COORDINATES = True` give
  MATLAB's grid; the MATLAB reference tests (prffit, prf) set the switch.

Kept as MATLAB's error, with a message that says it: a concatenation's volTrigRatio that is a
number, or a cell with fewer values than stimfiles (MATLAB's ``volTrigRatio{i}``: 'Brace indexing
is not supported' / 'Index exceeds ...'): a StimError.

Kept: the y flip MATLAB makes by default (fliplr of each image unless yFlip -- 'yFlipStimulus'
ticked means *no* flip); xFlip flips x (flipud of each x-by-y image); timeShift is circshift
along time; the stimulus disk has no hole at minRadius and no fixation disk (MATLAB's model of the
aperture, which the subject saw with both: a question for the user). (stim.x / stim.y: MATLAB's
grid with `matlab=True` only since 2026-12-08, the bullet above.)

##### saveStimImage

MATLAB loads the stimfile and saves it again whole (`save(filename,'-struct','s')`, its default
MAT format). The port adds or replaces only the variable `pRFStimImage` (compressed, before the
subsystem element), keeps every other variable's bytes, writes a temporary file, reads it back
and compares before it replaces the stimfile -- through a symbolic link, the file it points to
(as MATLAB's save; the link stays). It does not save -- MATLAB's 'Could not load stimfile ...
Unable to save stim image back to stimfile' message with the reason, and the analysis goes on --
when the file is not writable or cannot be rewritten so (a v7.3 (HDF5) or big-endian MAT file,
which MATLAB would save again as v7). In a window opened read-only (``--read-only``) the save is
refused before anything is drawn (status bar: "The session is open read-only: saveStimImage
refused ..."); the stimulus is drawn and used (Display stimulus, pRFFit's interrogator) all the
same. As MATLAB, a stimfile given by name (not a loaded stimfile with `filename`) is not saved.

#### pRF driver (pRF.m)

* **A read-only window refuses the analysis** (mrPyTools' own: MATLAB has no read-only mode).
  Since 2026-12-02 the GUI's `--read-only` means that nothing is written into the session
  (section "Window > New Window", its last row): every analysis -- Correlation analysis, the
  GLMs, event-related, Time Series Statistics and pRF Analysis (v2) alike -- refuses before any
  dialog, with "pRF analysis (v2): not run -- the session is open read-only (--read-only), and it
  writes into the session. Open the session without --read-only to run it." in the status bar
  (the window's refusal, plugins/registry.py `read_only_refusal`; the driver keeps the same check
  as a second line, `READ_ONLY_MESSAGE`): refusing the save is the safer reading of read-only,
  and a run that cannot be saved would waste its hours. `justGetParams` and `save=False`
  (scripts; nothing written) run. View/Modify Params & Recompute of a pRF analysis, which only
  shows its parameters, runs there. The stimulus' saveStimImage is refused the same way
  (above).
* **Prepare / compute / install** (core/jobs.py): the dialog and the reconciliation, then the
  stages; compute runs in a worker thread in the GUI with progress and Cancel. prepare changes
  nothing in the view: MATLAB's pRF sets the view's group first (viewSet curGroup) -- install
  does here -- and getStim / framePeriod read the view's current group and scan; the port names
  the group (`get_stim(..., group_num=)`) and takes the analysed scan's frame period and, for
  pRFFit's concatInfo of a scan that is no concatenation, its junk frames (MATLAB: the view's
  current scan's -- after its viewSet curGroup, the scan that group was left on; `matlab=True`).
* **The constraint dialog in prepare**: MATLAB asks 'Set parameter constraints'
  (defaultConstraints off with 'levenberg-marquardt' / 'nelder-mead-bnd') inside pRFFit's first
  call of each scan, and prints the '(pRFFit) Parameter ... [min max]' lines there; here prepare
  does both (fit.py prepare_fit_constraints, on the GUI thread), and every pRFFit call of the
  computation -- the first one too -- gets those parameters: compute never asks anything or
  draws (dispFit, which params from a script may ask for, is turned off for the computation's
  calls). Cancel in the dialog keeps the default constraints, as MATLAB.
* **The fits in a process pool** (MATLAB's parfor): a concurrent.futures ProcessPoolExecutor of
  'spawn' processes, used for all the blocks of a scan; the stimulus -- models.prepare_stim's
  operator, made once per scan, its frames in double for 'levenberg-marquardt' (fit.py
  fit_in_double) -- and the prefit's model responses go to them as memory-mapped .npy files in a
  temporary folder (written once; removed afterwards, also when the pool fails to start); each
  voxel is fitted alone, so any number of workers gives the same numbers (tested: 1 against 2
  and 3, every value and message equal; and under the switches below) -- with one caveat: one
  worker fits in the GUI process' computing thread, with that process' BLAS threads (see
  **BLAS threads** below). The workers get every choice that changes the numbers as a value --
  the scan's model file, pRF_DoG_CSS's power (`models.DOG_CSS_LITERAL_POWER`, read when the run
  is prepared), the fit's precision (`fit.fit_in_double`, which reads `fit.MATLAB_LM_SINGLE`)
  and the objective (`fit.LEAN_OBJECTIVE`, read when the run is prepared: the job's `lean`) --,
  since a module switch set in the GUI process does not reach a spawned process. A worker
  never touches mlr, a view or Qt; its messages
  come back and are said in voxel order -- pRFFit's scan-length warning, which every voxel's call
  gives (MATLAB prints it per voxel too), once per scan; pRFFit's NaN message with the group's
  name, which a worker's call (no view) cannot ask for. Only each voxel's six results come back
  (a prefit-only fit's modelResponse, the whole prefit, stays in the worker). **Workers**: pRF's
  `n_workers`, else the params' `numWorkers` (pRFGUI's row of mrPyTools' own, below), else the
  preference `pRFNumWorkers` (mrPyTools' own; the dialog sets it for the session, unsaved), else
  every CPU this process may use (core/cpus.py: `os.process_cpu_count()`, else the CPU
  affinity, else `os.cpu_count()`; on Linux at most the CPU quota of the process' cgroup -- a
  container's CPU limit, rounded up --, which none of those counts; on an Apple-silicon Mac all
  of its cores, efficiency cores included: a process there fits fewer voxels, and none waits
  for it). No cap: the old default of at most 8 is gone (it was set while each process' BLAS
  library ran its own threads).
  `numWorkers` says how a run is computed, not what it computes: prepare reads it and the
  analysis never keeps it -- neither the field nor its paramInfo row, in the view or in pRF.mat
  (driver.py `_analysis_params`) --, so MATLAB's pRF, pRFPlot and Continue read a port-made
  analysis' params as their own (and defaultReconcileParams finds no row without its field).
  A run says once, just before MATLAB's first '(pRF) Scan ... running on %i processor(s)'
  (which stays as it is, with the same number): '(pRF) This computer has 16 cores (12
  performance, 4 efficiency); fitting with up to 16 processes' (macOS'
  hw.perflevel0/1.physicalcpu name the two kinds of core; elsewhere '4 cores', or '4 cores
  usable of 8' under a CPU affinity or quota) -- 'up to': a scan starts at most one process per
  task of its first block (4 voxels a task: 16 processes from 61 voxels on, none for 4 voxels
  or fewer, which fit in the computing thread); one worker: '... fitting with 1 process'.
  **BLAS threads**: each worker process sets OPENBLAS_NUM_THREADS, OMP_NUM_THREADS,
  MKL_NUM_THREADS, VECLIB_MAXIMUM_THREADS (macOS Accelerate) and NUMEXPR_NUM_THREADS to 1 in
  its own environment (`FitPool(..., blas_threads=1)`; 0 leaves what it inherits), before numpy
  -- and so its BLAS library -- is loaded there: the pool's initializer is core/cpus.py
  `worker_start`, whose module imports no numpy, and which imports the driver only afterwards
  (named as a string: a function among the initializer's arguments would be unpickled, and
  numpy imported, first); with the parent's main script hidden (below) nothing else imports
  numpy in the child before it (tested in real workers). The GUI process' environment is never
  touched (nothing it starts meanwhile inherits the variables, no other thread sees them). The
  processes are the parallelism: with OpenBLAS (Linux; measured in the Claude sandbox) BLAS
  threads on top of them made 4 workers about 10x slower on synthetic data, while on the
  user's Mac (Apple M1 Ultra, Accelerate) pinned and default threads were within ~5 % for 1 to
  20 workers (tools/prf_bench.py, 2026-12-03, the objective validated against MATLAB,
  nelder-mead). The numbers do not change (each voxel is fitted alone; tools/prf_bench.py
  compares every configuration's parameters) -- but one worker fits in the GUI process'
  computing thread with that process' own BLAS threads (several by default on Linux: OpenBLAS
  starts one per CPU; the prefit always runs there), so 1 against N workers could differ at
  rounding level wherever a BLAS result depends on its thread count: OpenBLAS' float64 dot of
  27,456 elements differs between 1 and 4 threads, its gemv and gemm at the fits' sizes did
  not, and the fits of 1, 2 and 3 workers on the 7T session's voxels
  (test_pool_gives_the_same_numbers) came out equal with OpenBLAS unpinned in the test process
  too (2026-12-03); the sandbox's test runs pin OPENBLAS_NUM_THREADS=1 in every process and
  cannot show such a difference. **The next block
  read ahead**: the block of 240 voxels after the one being fitted is queued -- its coordinates
  sorted into copies, its time series read -- before that block's results are collected, so the
  processes never wait at a block's end (the wait cost 3-14 % at 4 workers, more with more);
  everything that shows keeps its order -- a block's results put in, the workers' messages in
  task order, 'Fitting %i voxels took', the canonical model after the block (whose search reads
  x, y, z and the time series of voxels of later blocks, in their order before sorting), and
  only then the next block's reordering, linearCoords, NaN and '% done' messages --, at most two
  blocks' time series are in memory, and the progress counts every voxel whose fit ended. A
  worker's error in the block read ahead is raised at that block's turn (after the block before
  it, as before) -- when tasks of it failed while the block before was collected, the first of
  them in task order, at once, without waiting for the block's other tasks --; Cancel and a
  dead worker end the run at once (tested: one and 3 processes against a transcription of the
  loop before the read-ahead, every value and message equal in its place -- the times and
  process counts normalized --, also when the canonical search runs past failing voxels into
  the next block and with NaN voxels in the blocks read ahead; Cancel and a killed worker while
  a worker is in a task of the first block, held there by the test, and the next block is
  queued). Cancel -- also while the
  prefit computes (polled every 256 grid points) and before the processes start -- terminates
  the processes; nothing is installed. A worker that dies (killed, out of memory) ends the run
  with an error ('A worker process of the pRF fits ended unexpectedly ...'), the other processes
  terminated, nothing installed (a multiprocessing.Pool waited for ever). The parent's main
  script is hidden from the children while they start (an unguarded script would run again in
  each, and a script that imports numpy would load it there before the BLAS threads are set).
* **Blocks of 240 voxels, as loadROITSeries orders them**: getROICoordinates' unique rows sort
  each block by x, y, z, and the analysis' linearCoords, params and r follow that order -- the
  port sorts the same way. MATLAB reads each block's whole bounding box (up to the whole time
  series); the port reads only the block's voxels (the same double values with the file's
  scaling). MATLAB's getROICoordinates installs each block ROI ('ROI<n>') in its own copy of the
  view, which pRF.m's next viewSet replaces with pRF's copy: no block ROI should stay
  (prf_check records the ROI names after the run; the test accepts only such ROIs there); the
  port installs none.
* **pRFFit's first call**: MATLAB's passes no concatInfo, so pRFFit makes its own (isConcat
  false for a scan that is no concatenation); compute passes the concatInfo prepared the same way
  with ``concatInfoIsOwn`` (fit.py), so it keeps that isConcat -- the prefit (and the stored
  d.concatInfo) as MATLAB's; the voxels' calls get it back and mark it isConcat true, as
  MATLAB's do (which, with matlab=True, changes which junk frames gaussian-css / diffs / divs
  drop; by default every model drops totalJunkedFrames whatever isConcat says).
* **The canonical model** (MATLAB's `global canonIdx`, cleared at the start of a run): after
  each block, pRFFit's getModelResponse on voxel canonIdx, the next voxels when that gives no
  fit. MATLAB passes the first voxel's params whatever voxel it tries (NaN params when that fit
  failed), prints the voxel after the one found, keeps canonIdx past the end of a later scan's
  voxels (an index error), and stops when no voxel gives a fit: fixed (the found voxel's params,
  canonIdx back to 1 for a scan with fewer voxels, an empty canonicalModel with a warning);
  `matlab=True` reproduces MATLAB.
* **Cross-validation: crossval is the port's cross-validated mode** (mrPyTools' own, 2026-12-16;
  notes/08, the user's decisions of 2026-12-04). MATLAB's pRF ignores pRFGUI's crossval box --
  only pRFv2's cluster split runner reads it (pRFSplit.m:73, pRFRunSplits.m:34-40:
  leave-one-run-out; not ported) --; in the port it turns on the cross-validated analysis, with
  two exceptions where the box keeps MATLAB's meaning: with `matlab=True` it is ignored, as MATLAB
  ignores it -- said once, before the run's header line, with the port's warning from before the
  mode, "(pRF) crossval is ignored: leave-one-run-out cross-validation is done only by pRFv2's
  cluster split runner (pRFSplit / pRFRunSplits), which mrPyTools does not port; MATLAB's pRF
  ignores the box too and fits all runs together"; nothing of the mode refused (a single scan,
  prefitOnly, betaEachScan), the run an ordinary `matlab=True` run, bit for bit --; and a
  continued run whose params have no crossvalFolds of their own -- MATLAB's (pRFGUI.m:148 saves
  the box), or the port's before the mode, which ignored the box; pRFGUI's Continue copies the
  analysis' params, so the box cannot be unticked there -- follows the analysis: where it holds
  fits without cross-validation the box is ignored, said with the same warning and why ("... --
  analysis 'pRF', which this run continues, holds fits without cross-validation, and these params
  have no crossvalFolds of their own (MATLAB's, or mrPyTools' before its cross-validated mode;
  pRFGUI's Continue copies the analysis'), so the new voxels are fitted without it too: one
  analysis holds the fits of one fold plan"), where it is cross-validated its plan is followed
  (its number of folds and crossvalFullFit, then written into the params). The concatenation's
  runs are split into crossvalFolds folds (the port's own row, 4 by default; a script may give the
  folds themselves -- a list of lists of the runs each holds out, a cell, or a matrix whose rows
  are the folds; a flat list or a single row of numbers is refused as ambiguous: [1, 2, 3, 4]
  could be four folds of one run or one fold of four -- kept in params.pRFFit.crossvalFolds as a k
  x m matrix, NaN after a fold's runs, which MATLAB's dialogs show), stratified by each run's
  label (mglRetinotopy's stimulus type and directions from its stimfile, else the images' frame
  count: every training set holds every stimulus type with two runs or more). A bar run's label
  also carries its bar width where the stimfile records one (stimulus.barWidth: 'bars(0,90;
  width 1.25)'), so runs of bars of different widths are different labels and the default folds
  spread each width over the folds (explicit folds -- the crossvalFolds row -- can hold out a
  whole width per fold instead). Each fold fits every
  voxel on its training runs -- their prefit, the fit, with the GLMsingle library the HRF chosen
  there, with the nested start the Gaussian's fold fit first (its prefit let go before the model's
  is computed: one prefit in memory at a time) -- and predicts the runs it holds out with the
  training amplitude (crossval.py). With crossvalFullFit (the port's own row, on by default) the
  fit of all runs comes first, exactly an ordinary run's (numbers, messages, d, overlays, record:
  tested bit for bit); without it d holds no fit (params, r and the four overlays NaN; pRFPlot
  says so). Each scan's d keeps the plan and the voxels' results in d.crossValidation
  (crossval.cv_store's layout, written block by block as the folds' voxels come in --
  crossval.CVStore: about 1 KB per voxel with 8 runs, 4 folds and 8 parameters, where the voxels'
  results kept as dicts until the end took about 20 KB --; plain arrays and cells: planVersion, k,
  folds, labels, runType, foldOfRun, fullDataFit, then per voxel cvR2, cvr, SSres, SStot, R2, r,
  flagged, foldParams, foldHrfIndex, foldBeta, foldOffset, foldTrainR2, foldFailed,
  foldNestedStartWon; crossval.cv_load reads it back -- given the scan's d, with each voxel's
  linear coordinate --), and the analysis has two more overlays, cvR2 (drawn as r2: clip [0 1],
  hot(312)'s last 256 rows, setRangeToMax -- a voxel predicted worse than by its runs' means is
  not drawn by default --, but range [-1 1]: mrLoadRet's clip sliders run over the overlay's
  range, viewSet.m:1724-1729, so the slider can go below 0 and show such voxels, down to -1) and
  cvr ([-1 1], jet: every correlation drawn). prepare refuses, before anything is computed, a scan
  that is not a concatenation of at least 2 runs, more folds than runs, explicit folds that are no
  partition of the runs, and crossval with prefitOnly (not built) or betaEachScan; it says the
  plan, each fold's prefit memory and how often the voxels will be fitted before the run. The
  results equal crossval.cv_voxel's and cross_validate's for the same voxels and plan, bit for bit
  (also in blocks of 4 voxels, tasks of 1 voxel, a shuffled restriction, 1 and 2 workers); the
  folds run one at a time through the driver's blocks and worker pool, their pRFFit lines not
  repeated, their warnings once each after the fold's name; Cancel -- between blocks and folds,
  during a fold's prefit -- installs nothing. A continued run follows the analysis' fold plan
  (said; the analysis' params then say the plan followed -- crossvalFolds k where its folds are
  the stratified ones, else their matrix, and crossvalFullFit -- not the run's own settings); an
  ordinary run continuing a cross-validated analysis, or a cross-validated run continuing fits
  without cross-validation, is refused before the stimulus is read (nothing drawn, nothing written
  into the stimfiles with saveStimImage) -- also a port analysis after MATLAB's Continue, whose
  merged d has no d.crossValidation while its params keep crossvalFolds (to continue it, untick
  crossval in a script's params); saveAnalysis' Merge joins the record's per-voxel arrays along
  the voxels (merge.py, fields.py CV_VOXEL_FIELDS) where the plans are equal and refuses two
  plans. MATLAB with such an analysis: its pRFPlot and Continue use the fit of all runs
  (pRFPlot.m:29-88 reads d.linearCoords, d.r, d.params, d.paramsInfo, d.stim, d.concatInfo and the
  four overlays by name; pRF.m:153 and 234 pass params.pRFFit, whose unknown fields
  pRFFit.m:836-841 copies and never reads); MATLAB's Continue fits its new voxels without
  cross-validation and its pRFMergeParams keeps the new d's other fields (pRFMergeParams.m:25-26,
  97-107), so the merged d has no d.crossValidation, while saveAnalysis keeps the cvR2 and cvr
  overlays with the old voxels' values (saveAnalysis.m:138-139). Two cross-validated analyses of
  the same voxels and folds can be compared from their records (crossval.cv_load gives back each
  voxel's per-run SSres, SStot, R2 and r, its cvR2 and cvr, and cvR2 per stimulus type and label,
  bit for bit); mrPyTools itself does not compare models (crossval.py's docstring, "Comparing
  models").
* **saveAnalysis**: a continued analysis (`params.mergeAnalysis`) saves with Merge without
  touching the overwritePolicy preference (MATLAB sets it to 'Merge' and back -- and leaves it
  'Merge' when the merge stops: "What MATLAB does with the port's 'gaussian-DoG-CSS' analyses",
  in the fitting core above); pRFMergeParams
  is registered for saveAnalysis' Merge (edit/filesave.py refuses a merge function it does not
  have, and reports a merge pRFMergeParams refuses: the install says it and goes on) -- by the
  plugin, and since 2026-12-08 (found by tutorial 7) also by the driver itself when it installs
  an analysis and nothing has registered the name (`driver.ensure_merge_function`, the plugin's
  reference; a function registered under the name is kept): a script that ran pRF without
  `load_plugins(["pRFv2"])` saw its second run with the same saveName stop, after computing
  everything, with "(saveAnalysis) Merge function pRFMergeParams is not available, so the old
  and new analyses cannot be merged. Save analysis aborted." -- nothing saved. Now it merges, as
  in the window and as in MATLAB, where pRFMergeParams is on the path with pRFv2's folder whether
  mrLoadRet selected the plugin or not (no difference from MATLAB left there). A pRF analysis
  loaded from a file and saved over it by a process that neither loaded the plugin nor ran pRF
  still meets the refusal (edit/filesave.py; MATLAB merges).
* **pRFMergeParams' overlay rule on a scan of one slice -- a port bug, fixed 2026-12-16 (MATLAB
  merges them; no switch)**: for a scan both analyses hold, pRFMergeParams fills the new overlay's
  NaN voxels from the file's (pRFMergeParams.m:42-51), on MATLAB arrays, which have no trailing
  singleton dimensions. The port compared numpy's shapes, and the driver installs a scan's overlay
  as nx x ny x 1 while a MAT file gives the file's copy back as nx x ny: on a scan of one slice
  every Continue or saveAnalysis' Merge left the file's voxels without overlay values (r2,
  polarAngle, eccentricity, rfHalfWidth, a model's own, hrfIndex, cvR2, cvr NaN there; d's
  linearCoords, params and r were joined). Now the two arrays are matched by MATLAB's sizes
  (trailing singleton dimensions beyond the second ignored, the file's reshaped); arrays whose
  shapes agree merge as before, arrays of other sizes are still left out (merge.py;
  tests/test_prf_cv_continue_app.py).
* **The returned d**: MATLAB adds each scan's r2 in a loop over `length(d)` of the still-empty
  `d`, so it never does; the port adds it (`matlab=True`: without). As MATLAB, d is the new
  analysis' -- before saveAnalysis merged it with the file's.
* **Messages**: the elapsed times as mlrDispElapsedTime writes them ('1 min 5 sec 230 ms');
  '(pRF) Running on scans Raw:1 2 (restrict ...)' without the blank num2str's format leaves
  (num2str trims it).
* **A restriction to a base that is not loaded** ('Base: <name>' of a continued analysis whose
  base is gone): MATLAB's getVoxelRestriction indexes the empty scanCoords and stops ('Index in
  position 1 exceeds array bounds', prf_check part E); the port says '(pRF) Could not find base
  to restrict to: ...' and finds no voxels ('No voxels to analyze ...'): fixed, no switch.
* Kept: 'No voxels to analyze with current restriction' ends the whole run, also after scans
  that were fitted (nothing installed); 'Base: ALL' needs two flat or surface bases; the
  restriction 'None' fits every voxel in x-fastest order; computedVoxels dropped by setdiff
  (then in linear order); the 'Base:' restrictions -- every flat and surface base at the cortical
  depths 0:0.1:1, unique, in linear order -- as pRF.m's (prf_check part E on the session's
  surface base and a flat made from it; synthetic flats and surfaces against a transcription in
  tests/test_prf_driver.py).
* **'gaussian-elliptical'** (mrPyTools' own rfType): its analysis has seven overlays -- the four
  and sigmaRatio, theta, radialDeviation, from the model's overlay_values --; a run that saves
  says once that MATLAB's pRFPlot and Continue cannot use the analysis (MATLAB loads it and shows
  its overlays), and a run that fits, with any algorithm, that noise elongates the fits (small
  pRFs often end as needles: threshold sigmaRatio with tools/prf_elliptical_recovery.py);
  Continue / Merge carry the model's overlays; the other rfTypes are unchanged (four overlays,
  the same values): "the port's own rfType 'gaussian-elliptical'" above, its paragraph "The
  application side".
* **hrfType 'GLMsingle library'** (mrPyTools' own HRF option): such a run's d gets hrfIndex and
  hrfLibrary, its analysis the overlay hrfIndex last; gaussian-hdr with the library and a
  continued run of the other hrfType are refused before anything is computed, saveAnalysis'
  Merge refuses two HRF settings and joins hrfIndex as params; a run that saves says once that
  MATLAB's pRFPlot and Continue would use the canonical HRF; the canonical HRF changes nothing:
  "the port's own HRF option 'GLMsingle library'" above, its part "The application side of the
  HRF option".
* **The stimulus grid of a continued analysis** (2026-12-08, with "The stimulus' coordinates"
  under Stimulus images above): the reader puts x / y at the drawn pixels' centres by default, so
  an analysis MATLAB made -- or the port before 2026-12-08, or with `matlab=True` -- holds fits
  on MATLAB's grid (its d.stim without the port's `coordinates` field). Continue fits the new
  voxels on the grid of the analysis' fits, saying once per scan "(pRF) Continuing analysis
  '<name>': the voxels of its scan <s> were fitted on MATLAB's stimulus grid (x / y from edge to
  edge: N/(N-1) stretched), so the new voxels are fitted on it too -- one analysis holds the fits
  of one stimulus grid (a new analysis with these settings would use the stimulus' pixel centres
  (mrPyTools' default))", and refuses before anything is computed when the view's analysis and
  its file hold fits on two grids; saveAnalysis' Merge refuses to join fits on two grids
  (merge.StimGridMismatch, a ModelMismatch: the file unchanged, the new analysis kept in the
  view). MATLAB continues on its own grid whatever the analysis holds.
* **The junk frames of the models** (2026-12-08): every model drops the run's totalJunkedFrames
  by default ("The junk frames the models drop", the fitting core's fixes above), so the driver's
  default Gaussian fits concatenations of runs with junk frames -- MATLAB's pRF_gaussian.m gives a
  NaN model and fails every voxel there -- and the nested start applies on them; pRFFit's
  scan-length warning, which the driver says once per scan, is no longer given for runs whose
  stimulus is their frames plus their junk frames.
* **Whether fits can be joined, in one place** (2026-12-15; the provenance's policy 2026-12-16):
  the model and its parameters, hrfType, the stimulus grid, the nested start, a cross-validated
  scan's fold plan and the runs' provenance records are read into one record
  (analysis/prf/signature.py `fit_signature`) and compared key by key with an explicit policy
  (`compare`). saveAnalysis' Merge (merge.check_models) raises the first refusal (ModelMismatch,
  HRFMismatch, StimGridMismatch, NestedStartMismatch, and the new CrossValidationMismatch, all
  ModelMismatch); the provenance never refuses. A continued run applies the same policies stage by
  stage where prepare has what they compare (signature.Continuation). The refusals' messages and
  their order are those of the checks it replaced. Two analyses that are not joined -- the view's
  analysis and its file, two models' fits -- are compared alike either way round; a merge's new
  prefit-only fits join either kind of nested start (pRFMergeParams' rule). A fold plan compares
  k, the folds, the plan's version and whether the fit of all runs is included (the runs' labels
  are information only); a continued run follows the analysis' plan, and only an ordinary run
  continuing a cross-validated analysis, or the reverse, is refused. A comparison of two models'
  fits calls `compare(a, b, ignore=("model", "paramNames"))`; the nested start then differs only
  between two models that both have a nested point (2026-12-16): a model fitted with it is
  comparable with the circular Gaussian, which has none and so never records nestedStartWon
  (notes/08's comparison of each model with the Gaussian; merges and continued runs unchanged).
* **The provenance records** (2026-12-16, core/provenance.py; they replace 2026-12-15's params
  record, which was never released): each scan's d keeps `d.mrpytoolsProvenance` as its last
  field, a cell of records -- one per run that fitted voxels of the scan, oldest first (identical
  records listed once); the analysis' params keep none. A record holds plain values only (texts,
  doubles, logicals): recordVersion 2, software, version, commit (read once, when the module is
  imported, from the checkout's .git files; '' for an installed copy; local changes not shown),
  matlab, then the settings that scan's fits used, each only where it acted: fit_LEAN_OBJECTIVE
  (fits that are not prefit-only) with lean_MARGIN and lean_GIVE_UP_AFTER (with the lean
  objective), fit_MATLAB_LM_SINGLE (levenberg-marquardt), optim_MATLAB_QUAD1D
  (levenberg-marquardt fits that are not prefit-only), models_DOG_CSS_LITERAL_POWER
  (pRF_DoG_CSS), fit_PREFIT_BATCH (every run) -- taken from the scan's pool.FitStatic, so that
  matlab=True records MATLAB's precision, quad1d and power whatever the switches say. A continued
  run lists the records of the analysis it continues before its own; saveAnalysis' Merge keeps
  each scan's records (the file's, then the new ones it lacks; the new ones alone where none of
  the file's voxels is left). Records never refuse: where the settings used or matlab differ, a
  continued run says so once before anything is computed, and a merge says so once (not again
  for a continued run's records); a difference of the port's version or commit alone is said by
  neither (it is a note in that warning). MATLAB never displays a d (Edit > Analysis > Info lists
  only which scans have one; View analysis parameters shows the params through mrParamsDisp,
  which fails on a struct whose fields are all structs -- why the record is flat and not in the
  params), and its pRFPlot, Continue and pRFMergeParams read only d's named fields: a MATLAB
  Continue drops the records of the scans it fits (pRFMergeParams.m keeps the new d's fields) and
  keeps the others'.
* **An overlay's colormap is checked in prepare** (2026-12-15): a colormap that is neither one of
  core/colormaps.py's (MATLAB's and mrLoadRet's) nor in driver._COLORMAPS stops prepare with a
  ValueError before anything is computed (it used to raise at install, after the fits); no other
  function of mlab is called.

#### pRFGUI

* **mrPyTools' own rows crossvalFolds and crossvalFullFit** (2026-12-16), right after crossval
  and contingent on it ([] while it is unticked, as MATLAB's dialog leaves a contingent row: an
  ordinary analysis' params keep the two empty fields): the cross-validation's number of folds
  (4; a whole number from 2) and whether the fit of all runs is made too (on). crossval's help
  says what the port does with the box (MATLAB's text, "Check this to run leave-one-run-out
  cross-validation.", describes pRFv2's split runner). pRFFitParamsOnly's dialog (pRFFit's
  interrogator) shows neither, as it shows no nestedStart.
* Kept (visible): the list of analyses to continue puts the current analysis' name on top
  (putOnTopOfList adds it when it is not one of them): with any analysis loaded -- a correlation
  analysis, another plugin's pRFNext -- 'Continue existing analysis?' comes first and lists it.
  Continuing one that is no pRF analysis fails in MATLAB's pRF; the port stops with a message.
* Kept: after OK the view goes to the chosen group (viewSet groupName); the scans are chosen in
  selectScans' list (buttondlg: none ticked); pRFFit's params get an empty paramInfo
  (pRFGUI.m:195-196 truncates params.paramInfo before it copies the rest); with params pRFGUI
  only shows them read-only and returns [] -- so View/Modify Params & Recompute only displays
  (the registry's recompute is that display).
* **Display stimulus shows the images as they were presented -- fixed by default (the user's
  request of 2026-12-09, "please correct the upside-down stimulus"), `matlab=True` keeps
  MATLAB's.** The runs' images concatenated, in mlrVol (plot/mlrvol.py) with imageOrientation 1,
  as MATLAB's -- but not flipped. MATLAB flips y three times on the way: (1)
  pRFGetStimImageFromStimfile.m (helpers/, lines 192-200) flips each image by default ("that
  seems to make everything right in the analysis") -- rightly: mglFrameGrab's rows run from the
  top of the screen, and after the flip stim.im(x, y) is y up, stim.y rising with the second
  index, as mgl drew it (the port's reader does the same; tutorial 6's test checked the wedges
  against mglRetinotopy's geometry and the 7T stimfiles, and the fits recover the truth); (2)
  pRFGUI.m's pRFGUIDispStimulus flips again (`mlrImageXform(im,'flipY')`, "(pRFGUI) Flipping
  image in y dimension so that appears in mlrVol the way it was presented"); (3) mlrVol with
  imageOrientation 1 (updateVolAxisInfo: axisMapping [1 2 3], axisDir [1 1 1]; dispSlice
  transposes and flipuds for axisDir(yDim) == 1) already draws the second index upwards and the
  first to the right. So MATLAB's display is upside down: on tutorial 7's clockwise run the
  wedge the model sees at 45, 22.5, 0, -22.5 degrees (turning clockwise) is drawn at -45, -22.5,
  0, 22.5 (turning counter-clockwise), and a reader checking the runs against what the subject
  saw is misled. The port leaves out flip 2 and says "(pRFGUI) Displaying the stimulus as the fit
  uses it (in mlrVol's Axial view x to the right, y up)" (gui.py DISPLAY_STIMULUS_NOTE);
  `matlab=True` -- pRFGUI's keyword, which reaches the button (fit_params_info binds it), also in
  pRFFitParamsOnly's dialog (pRFFit's ``matlab``) -- flips with MATLAB's message
  (gui.py stimulus_volume, disp_stimulus). The stimulus itself is read as before in both (no
  ``matlab`` for the reader there). Tested: tests/test_prf_gui_logic.py test_stimulus_volume,
  test_display_stimulus_wedges_on_mlrvol_axial (a wedge's angle on the view Axial is its angle in
  the stimulus' coordinates; minus it with `matlab=True`), tests/test_tutorial_prf.py
  test_step4_display_stimulus_in_mlrvol. Display HDR: the named window 'pRFGUIDispHDR'.
* **numWorkers** (mrPyTools' own row, right after restrict; MATLAB's parfor uses the open
  parallel pool and its dialog has no such row): the number of processes that fit the voxels
  at the same time, 1 to this computer's usable cores (minmax, incdec 1, round), by default the
  preference `pRFNumWorkers` within them -- the value chosen last in this session: OK in the
  dialog keeps it as that preference for the session, never written into ~/.mrDefaults.mat
  (MATLAB's) --, else all of them; its help names the computer's cores ('Number of processes
  that fit the voxels at the same time (this computer: 16 cores (12 performance, 4
  efficiency)). Any number gives the same results; fewer keep the computer more responsive.').
  A top-level param (it never reaches pRFFit or the workers' fitTypeParams); the driver reads it
  and leaves it -- the field and its paramInfo row -- out of the analysis (section above), and
  the read-only display (View/Modify Params) does not show it. Not in 'Continue existing
  analysis?' (MATLAB's three rows): a continued run takes the preference, else all the cores.
  tests/test_prf_reference.py compares MATLAB's rows with the port's without this one and
  checks its place. **The row departs from a rule agreed with the user** -- "GUI = mrLoadRet as
  modified by GLM_v2: same controls and rows, Qt layouts, native macOS look" (HANDOFF.md,
  "Decisions agreed with the user") --: it is a row MATLAB's dialog does not have (added
  2026-12-03 with the worker count; without it the count would come from the preference
  `pRFNumWorkers`, set in a script, else every core). Its help's 'Any number gives the same
  results' is what the tests show (1, 2 and 3 workers: every value equal), with the caveat of
  the section above: one worker fits in the GUI process with that process' BLAS threads, so
  1 against N workers could differ at rounding level wherever a BLAS result depends on its
  thread count (OpenBLAS', as on Linux, does for some operations).
* **rfType 'gaussian-elliptical'** (mrPyTools' own: a choice MATLAB's popup does not have, after
  its seven, which keep their order; the default stays 'gaussian'; the row's help adds a
  sentence on it -- what it is, and that noise elongates its fits with every algorithm): "the
  port's own rfType 'gaussian-elliptical'" above, its paragraph "The application side".
* **hrfType** (mrPyTools' own row of pRFFit, just before timelag: 'canonical', the default, or
  'GLMsingle library'; kept with the analysis, unlike numWorkers; the read-only display shows it,
  'canonical' for params without it): "the port's own HRF option 'GLMsingle library'" above, its
  part "The application side of the HRF option".
* **nestedStart** (mrPyTools' own row of pRFFit, right after quickPrefit: 'auto', the default --
  on for 'divNorm-neural' with levenberg-marquardt or nelder-mead-bnd, off with plain nelder-mead
  (said) and for every other rfType --, 'on' or 'off'; kept with the analysis;
  the read-only display shows it, 'auto' for params without it; not in pRFFitParamsOnly's dialog,
  whose interrogator fits from the usual start only): "the port's own option nestedStart" above.
  tests/test_prf_reference.py compares MATLAB's rows with the port's without it and checks its
  place.

#### pRFPlot

* A voxel of a cross-validated analysis without the fit of all runs (crossvalFullFit off: its d
  holds NaN parameters) has no model to draw: pRFPlot says "(pRFPlot) Voxel [x y z] of analysis
  '<name>' has no fit of all runs: the analysis was cross-validated without it (crossvalFullFit
  off), so there is no model to plot -- its folds' results are in the overlays cvR2 and cvr and in
  d.crossValidation" and returns (2026-12-16; before, an empty plot, or with the GLMsingle library
  "its fit failed, or it was added by MATLAB's Continue").
* The figure as MATLAB's subplot(5,5,...) grid: time series with the model and the grey
  rectangle, RF, HRF, five stimulus panels (t = 46..50 at first); the mouse over the time series
  (WindowButtonMotionFcn) is the figure's on_move. The time series' axis is MATLAB's ``axis
  tight`` of the first drawing (around the time series and the rectangle at t = 50, before the
  model is drawn): it stays as the rectangle moves, and the mouse is followed inside it. The
  runs' boundaries and the zero lines are vline / hline's dotted black. MATLAB's imagesc of the
  RF uses the default colormap parula: the port's `parula()` interpolates eleven anchors of
  MATLAB's table (within ~0.01; MathWorks' exact table is not public).
* A voxel the analysis did not fit -- or any voxel with Shift -- is fitted by pRFFit's
  interrogator and the four overlays get its values (overlayDataReplace), as MATLAB does.
* **The RF panel and the five stimulus panels are labelled the right way up -- fixed by default
  (2026-12-09, found with the Display stimulus request), `matlab=True` keeps MATLAB's.** MATLAB
  draws `imagesc(stimX(:,1), stimY(1,:), flipud(rfModel'))` (pRFPlot.m:123) and `image(stimX(:,1),
  stimY(1,:), im)` with `im` = flipud of the transposed stimulus (plotStim, pRFPlot.m:179-183) on
  new axes, where imagesc / image set YDir 'reverse' (axis ij) and nothing sets it back: the
  pictures are right side up (flipud puts the highest y in row 1, drawn at the top), but the y
  ticks run from -h/2 at the top to +h/2 at the bottom, so an RF in the upper field sits next to
  a negative label (the title's [x= y=] is right). His MATLAB's recorded figure
  (validation/reference_prf.mat, part D) has YDir 'reverse' on all six axes with the images'
  YData rising from stimY(1,1) < 0. The port draws the images unflipped with ydir 'normal'
  (MATLAB's `axis xy`): each row at its own y, the picture the same, the labels the stimulus'
  y (plot/prfplot.py stimulus_grid_image); the zero lines and the limits (the image's extent) as
  before; the mouse's redraws of the stimulus panels too. `matlab=True` (prf_plot's keyword,
  PRFPlot's) draws MATLAB's flipud in axis ij. pRFFit's dispModelFit has the same RF panel and
  the same fix (the fitting core's section above). Tested: tests/test_prf_gui_logic.py
  test_prf_plot_panels_right_side_up (an RF at y = 3 drawn in the upper half at the axis' +3.25,
  MATLAB's at -3.25), tests/test_prf_fit.py test_disp_model_fit_rf_right_side_up,
  tests/test_prf_reference.py test_prf_plot_figure (`matlab=True` against MATLAB's CData; the
  default's rows from the top are MATLAB's CData, the same picture on the screen),
  tests/test_tutorial_prf.py step 6.
* pRFPlotROI ('pRFPlotROI' window): drawn again only when the ROIs, the r2 minimum, the analysis,
  the scan or the group changed (MATLAB's global gpRFPlotROI); the analysis is compared by name
  and date (MATLAB compares the whole struct). MATLAB's ``axis square`` -- a square box with the
  stimulus' limits, so the RF circles come out as ellipses -- has no FigureSpec equivalent: the
  coverage and centre panels keep the limits with free units (they take their grid cell's
  shape); the eccentricity panel's limits are equal, so its axis square is axis equal. (A
  'square' panel option in plot/figure.py and gui/graphwindow.py would make it exact.) The
  gaussian-hdr histograms get jgMatlab's plotmean, which pRFPlotROI calls when it is on the path
  (it is on the user's): an arrow at the mean from 2/20 to 5/20 of the height below the top, and
  the mean with two decimals more than its leading zeros; arrow.m sizes the head in pixels, here
  it is 1/20 of the height. The histograms' y limits: 0 to the largest count rounded up to
  MATLAB's ticks (the plotmean positions depend on them).
* **'gaussian-elliptical'** (mrPyTools' own rfType): the title adds sigmaRatio and theta,
  pRFPlotROI draws each RF's 1-SD ellipse from the voxel's overlays instead of the circle (the
  circle where theta is NaN; a voxel refitted with Shift shows its new shape), and a voxel
  fitted now gets the model's seven overlays: "the port's own rfType 'gaussian-elliptical'"
  above, its paragraph "The application side". The other rfTypes as MATLAB's.
* **hrfType 'GLMsingle library'** (mrPyTools' own HRF option): a stored voxel's model is
  computed with its d.hrfIndex, the HRF panel draws that kernel (sampled at the frame period, as
  MATLAB's panel the canonical gamma) titled "HRF k of 20 (GLMsingle)", and a voxel fitted now
  sets the hrfIndex overlay too: "the port's own HRF option 'GLMsingle
  library'" above, its part "The application side of the HRF option". The canonical HRF as
  MATLAB's.

#### The plugin

`plugins/pRFv2.py` (loaded at start when selectedPlugins names 'pRFv2', listed in Edit > Select
Plugins with pRFv2Plugin('help')): Analysis > 'pRF Analysis (v2)' right after Correlation
Analysis (mlrAdjustGUI 'add','menu'), the interrogators pRFFit (pRFv2Plugin's 'add',
'interrogator') and pRFPlot (the overlays'), pRFMergeParams.
