# pRF model comparison: a proposal (2026-12-04)

> **Since 2026-12-22** the model-comparison tools and statistics this note describes
> (tools/prf_compare_cv.py, prf_cv_trio.py, prf_model_comparison_sim.py, prf_v1_truths.py;
> crossval.py's run_differences, run_means, sign_flip_test and corrected_t_test) live in a
> separate repository, by the user's decision. This file stays as the record of the decisions
> behind mrPyTools' cross-validated mode, the rfType 'divNorm-neural' and the option nestedStart.

His request: "propose an approach for doing model comparison to compare the various pRF models
statistically, given the different numbers of parameters across models. For example, I want to
compare the CSS model to the divNorm model, both run with the hrf library (using the particular
hrf that maximizes the fit for that particular model)."

This note proposes the approach and what it would take in mrPyTools; nothing is built yet. The
decisions for him are at the end.

## 1. The problem

The models differ in flexibility: 'gaussian' has 3 RF parameters, 'gaussian-css' 4,
'gaussian-elliptical' 5, 'gaussian-divs' 5, 'gaussian-diffs' 6, 'gaussian-DoG-CSS' 7, 'divNorm' 8
-- each plus the amplitude and offset of scaleAndOffset and, with the GLMsingle library, a choice
of 1 HRF in 20 (a discrete parameter). A model with more freedom fits the data it was fitted to
at least as well, also when the extra freedom only fits noise, so the r2 overlay of a pRF analysis
(in-sample) cannot decide between models.

CSS and divNorm are not nested (neither is a special case of the other); both nest the Gaussian
(CSS at exponent 1; divNorm with a surround gain of 0, where (gc*p + ac)/dc - ac/dc is linear in
the drive p). So a nested test (likelihood ratio, F test) does not apply to the pair the user
names; a criterion for non-nested models is needed.

## 2. Why not plain AIC / BIC

AIC = n log(RSS/n) + 2k and BIC = n log(RSS/n) + k log n assume independent Gaussian residuals,
n of them, and k parameters that each cost one degree of freedom. Here:

* **The noise is autocorrelated** (fMRI; AR(1) coefficients of 0.2-0.5 are common at TR 1.5 s):
  the effective number of independent samples is well below the number of frames T, so the
  penalty is too small relative to the likelihood term and the larger model is favoured.
* **Data and model are filtered**: concatTSeries detrends and high-pass filters each run, and
  pRFv2 filters the model the same way (applyFiltering): the residual lives in fewer than T
  dimensions.
* **Nominal parameter counts misstate complexity**: divNorm's activation and divisive constants
  trade off, surround parameters often end on their bounds, and the HRF choice is discrete --
  the effective number of parameters is not k.

These can be patched (prewhitening with a fitted AR model, n minus the filtered dimensions, a
Laplace approximation of the evidence), and section 6 proposes that as a cross-check, but
cross-validation sidesteps all three.

## 3. Proposed primary approach: cross-validated prediction across runs

The criterion used for exactly these comparisons in the literature: Kay et al. (2013, J
Neurophysiol) compared CSS with the linear model by cross-validated variance explained; Aqil,
Knapen & Dumoulin (2021, PNAS) compared Gaussian, CSS, DoG and divisive-normalization models --
their DN model has pRFv2's divNorm formula, (a*p+ + b)/(c*p- + d) - b/d, but applies it to the
neural drives and convolves the result with the HRF, where pRF_divNorm.m convolves the drives
first (see "divNorm with the HRF library" at the end) -- by cross-validated R2 (fit
on one half of the data, evaluated on the other).

**Folds over runs.** Runs are the natural independent units (their noise is independent; the
detrending and high-pass filtering are per run). His Concatenation has 8 runs: 4 wedge/ring runs
of 168 frames and 4 bar runs of 143. Proposed: 4 folds, each holding out one wedge/ring run and one
bar run, so that every training set (3 + 3 runs) and every test set (1 + 1) has both kinds of
stimulus. Alternatives: split-half (2 folds of 2 + 2 runs, Aqil et al.'s design: half the cost,
less data per fit) or leave-one-run-out (8 folds: most data per fit, unbalanced stimulus, twice
the cost).

**Within each fold, the whole fit on the training runs only** -- the prefit (with the library: the
joint prefit over the 20 HRFs), the shape grid where the model has one, the nonlinear fit, the
HRF re-check -- giving per voxel the parameters and the HRF index of that fold. The HRF is chosen
on training data: it is part of the model, as the user asks ("the particular hrf that maximizes
the fit for that particular model"), and cross-validation charges each model for its HRF
flexibility automatically (both models have the same 20 choices, so that flexibility does not
favour either).

**Prediction of the held-out runs**: the model time course with the fold's parameters and HRF,
the held-out runs' own stimulus and filtering. Two scores per voxel:

* **cvR2** = 1 - sum((y - yhat)^2) / sum((y - mean(y))^2) over the held-out frames, yhat = beta *
  m + offset with the amplitude beta from the training fit (scaleAndOffset on the training runs)
  and each run's own mean: a strict prediction score (it can be negative), which penalizes a
  model whose amplitude does not generalize. The primary score.
* **cvr**, the correlation of y and m over the held-out frames (scale-free; what pRFv2's
  nelder-mead maximizes), as a secondary score.

Per voxel the folds are pooled (summed residual and total sums of squares over all held-out
frames: more stable than a mean of per-fold R2). betaEachScan is off for cross-validation.

**The comparison** per voxel: dcvR2 = cvR2(divNorm) - cvR2(CSS). Positive: divNorm predicts new
data better -- its extra parameters capture structure that generalizes; negative: they overfit
(or CSS's form is closer to the truth).

**Voxel selection** independent of the models compared (otherwise selection favours whichever
model chose the voxels): e.g. voxels where the Gaussian's cvR2, or the split-half reliability of
the data themselves, exceeds a threshold; within ROIs (V1, V2, V3, hV4, LO, ...) drawn on the
session.

**Inference.**

* *Across subjects* (the standard, random effects): per subject and ROI the mean dcvR2, then a
  one-sample test across subjects (t test or Wilcoxon).
* *Within one subject*: per held-out run the ROI's mean difference (each run is held out in
  exactly one fold), then a sign-flip permutation test over the 8 runs (256 permutations:
  smallest two-sided p 1/128). The 8 runs are **not** independent replications, for two reasons:
  the two runs a fold holds out share that fold's fitted parameters, HRF and amplitude
  (within-fold pairing), and the training sets overlap (each run trains 3 of the 4 folds; there
  is no unbiased estimator of a cross-validation score's variance: Bengio & Grandvalet 2004).
  Both make the per-run test anti-conservative: in a toy null of this layout (per-run
  differences = a fold effect + run noise; the review of 2026-12-04) its false-positive rate at
  p <= 0.05 was 0.045 without fold effects, 0.07 / 0.11 / 0.16 with fold-effect SDs of 0.5 / 1 /
  2 times the run noise, 0.16 / 0.33 with fold effects correlated 2/3. **Its nominal p is not to
  be reported as such.** crossval.py also offers the sign flips per fold (a fold's runs flipped
  together: exact over 2^4 = 16 patterns, so p >= 0.125 with 4 folds -- it can never reach 0.05)
  and Nadeau & Bengio's corrected resampled t test of the 4 folds' differences (variance factor
  1/4 + 1/3, 3 df; a heuristic), neither calibrated either (in the same toy with correlated fold
  effects both still rejected too often). The model-recovery simulation (section 5) measures the
  actual error rates of each test at the ROI level through the full pipeline, and the
  across-subject tests remain the primary inference. (The test statistic should be about the
  pooled dcvR2: the per-run R2 differences weighted by each run's SStot -- crossval.py's dR2w,
  whose mean over a voxel's runs is its dcvR2; the unweighted mean can differ from dcvR2 in
  sign.)
* *Maps*: the dcvR2 overlay, and per ROI the fraction of voxels each model wins beyond the null
  spread of dcvR2 (section 5), rather than by any positive difference.

**Noise ceiling** (optional): where stimulus sequences repeat across runs, the split-half
reliability of the data bounds the achievable cvR2; reporting each model's cvR2 as a fraction of
that ceiling says how much of the explainable variance each captures.

## 4. What his stimulus can and cannot distinguish (a caveat to test, not assume)

Aqil et al. used bars of several widths and speeds, because divisive normalization's signatures
(surround suppression, compressive summation, size-dependent responses) need varied stimulation.
With standard bars and wedges/rings, CSS and divNorm may predict nearly the same time courses for
many voxels; then dcvR2 is near 0 and no comparison method can separate them. Section 5 measures
this for his stimulus before the real data are interpreted.

Two model details to keep in mind when comparing with the literature: pRFv2's divNorm divides the
HRF-convolved drives (pRF_divNorm.m convolves before its nonlinearity; the port does the same),
while Aqil et al.'s prfpy divides the neural drives and convolves afterwards (checked 2026-12-04;
with the GLMsingle library this difference matters a great deal: "divNorm with the HRF library"
at the end); pRFv2's CSS raises the drive to its exponent before the HRF (as Kay et al.).

## 5. Model-recovery simulation (before trusting the answer)

With his own stimulus (the Concatenation, read only, as tools/prf_elliptical_recovery.py and
tools/prf_hrf_recovery.py already do): synthetic voxels generated from CSS and from divNorm, their
parameters drawn from his own fits in V1-V3, their HRFs from the library as fitted, the noise
with the AR structure and the signal-to-noise of his residuals; the identical cross-validation
pipeline; then

* the confusion matrix -- P(dcvR2 > 0 | truth divNorm), P(dcvR2 < 0 | truth CSS) -- by SNR and
  pRF size: can his stimulus tell the two apart, and where;
* the null spread of dcvR2 when neither model is better (data from the Gaussian, which both nest),
  for the voxel-wise thresholds of section 3;
* the calibration of the within-subject test (its false-positive rate under the null);
* parameter recovery for divNorm (which of its 8 parameters his stimulus identifies -- at most 6:
  "divNorm with the HRF library" at the end), which decides which parameter maps mean anything.

## 6. Secondary criteria (fast, per voxel; reported next to the cross-validation)

* **AICc / BIC done properly** on the full-data fits: residuals prewhitened with an AR(p) model
  fitted per voxel (or per ROI), the Gaussian log-likelihood of the whitened residuals, n = T
  minus the dimensions the filtering removes, k = the RF parameters + amplitude + offset (+ the
  HRF choice). Cheap (no refits); the simulation shows whether it agrees with cross-validation and
  whether it is calibrated -- if it is, it can screen whole-brain data.
* **Random-effects Bayesian model selection** across the voxels of an ROI (Stephan et al. 2009;
  Rigoux et al. 2014): from per-voxel log-evidence proxies (the cross-validated log predictive
  density, or the whitened BIC), the expected frequency of each model in the ROI and its protected
  exceedance probability -- the question "which model do most V1 voxels follow?" rather than
  "which is better on average", and robust to a mixture of voxel types.
* A full variational-Bayes treatment with free-energy model evidence (BayespRF: Zeidman, Silson,
  Schwarzkopf, Baker & Penny 2018, NeuroImage) would be a separate, much larger project.

## 7. What it would take in mrPyTools

1. **Cross-validated fitting in the driver** -- what pRFGUI's crossval box means (MATLAB's pRFv2
   implements it only in its cluster split runner, which is not ported; the port ignores the box
   with a warning today): the folds as subsets of the concatenation's runs, each fold fitted on a
   sub-concatenation by the existing machinery, the held-out runs predicted, the scores. Per
   voxel: each fold's parameters and HRF index, cvR2 and cvr (overlays), optionally also the
   full-data fit for the parameter maps. Cost about 3 times a full fit for 4 folds (each fold
   fits 6 of 8 runs).
2. **A comparison tool** (a tools/ script first; a menu item later if it proves useful): two or
   more cross-validated analyses -> per-voxel dcvR2, ROI summaries, the tests of section 3, the
   dcvR2 overlay, scatter and histogram plots; optionally section 6's criteria.
3. **The model-recovery simulation** (extending the two existing recovery tools to cross-validation
   and to CSS / divNorm truths).
4. **Tests**: fold bookkeeping, no leakage of held-out data into the fit or the HRF choice (a test
   that changing a held-out run changes no trained parameter), the tests' calibration by
   simulation.

## 8. Decisions for him

1. The primary criterion: cross-validation (recommended), the corrected information criteria, or
   Bayesian model selection.
2. The folds: 4 balanced folds (recommended), split-half (as Aqil et al.), or leave-one-run-out.
3. The score: cvR2 with the training amplitude (recommended), with cvr reported next to it.
4. Inference: within his session per held-out run, and across subjects if there are several; which
   ROIs, and which voxel-selection criterion.
5. Whether to run the model-recovery simulation first (recommended): it answers whether his
   stimulus can tell CSS from divNorm at all.

## References

* Kay KN, Winawer J, Mezer A, Wandell BA (2013) Compressive spatial summation in human visual
  cortex. J Neurophysiol 110:481-494.
* Aqil M, Knapen T, Dumoulin SO (2021) Divisive normalization unifies disparate response
  signatures throughout the human visual hierarchy. PNAS 118:e2108713118.
* Zeidman P, Silson EH, Schwarzkopf DS, Baker CI, Penny W (2018) Bayesian population receptive
  field modelling. NeuroImage 180:173-187.
* Stephan KE, Penny WD, Daunizeau J, Moran RJ, Friston KJ (2009) Bayesian model selection for
  group studies. NeuroImage 46:1004-1017.
* Rigoux L, Stephan KE, Friston KJ, Daunizeau J (2014) Bayesian model selection for group studies
  -- revisited. NeuroImage 84:971-985.
* Bengio Y, Grandvalet Y (2004) No unbiased estimator of the variance of K-fold cross-validation.
  J Mach Learn Res 5:1089-1105.

## Implementation status (2026-12-04, after his decisions)

His decisions: cross-validation across runs (primary), 4 folds, cvR2 with the training amplitude
and cvr next to it, ROIs lV1/rV1, the model-recovery simulation first; folds stratified by
stimulus type and direction, the difference reported per stimulus type as well as pooled.

**Built: src/mrpytools/analysis/prf/crossval.py** (library code; tests/test_prf_crossval.py, 49
tests, ~7 s):

* **Run labels** -- `run_labels`, `scan_run_labels(v, scan, group)`: per run its stimulus type and
  direction group from its stimfile (mglRetinotopy's stimulusType 1-5; wedges/rings
  `stimulus.direction`; bars the directions of the task's barAngle, blanks left out), else from
  the images (the frame count; equal image sequences share a label), labels given by the caller
  first. **His Concatenation 1 (Raw 1-8)**: wedges(+1), wedges(-1), rings(+1), rings(-1) (stim04-07),
  and four bar runs (stim09-12) each sweeping 0, 45, ..., 315 degrees with two blanks, in four
  different orders.
* **Folds** -- `stratified_folds(labels, k=4)` (or explicit folds, validated) with a balance
  report: each label's runs spread evenly, and within that each stimulus type's, so that no type
  with two runs or more is held out whole (wedges(+1) and wedges(-1) never in one fold). His
  session: **{1, 5}, {2, 6}, {3, 7}, {4, 8}** (split-half: {1, 3, 5, 7}, {2, 4, 6, 8}) -- each fold
  holds out one wedge/ring run and one bar run; every stimulus type is in every training set; the
  bars' direction group in every training set; each single wedge/ring direction is missing from
  the one training set that holds it out (unavoidable with one run per direction). 12 or 16 bar
  runs in 4 direction groups plus 2 + 2 wedge/ring runs: every direction group in every training
  set, folds of equal size.
* **Sub-concatenations** -- `sub_concatenation(stim, concatInfo, runs)`: the runs' stimulus
  operator (sharing the frames), their concatInfo (per-run hipassfilter / projection / junkFrames
  / totalJunkedFrames / filename / path / nifti kept, runTransition and whichScan renumbered,
  whichVolume kept, `cvRuns` added) and frame indices. The full concatenation's model time course
  restricted to the runs equals theirs **bit for bit** when the runs share pRFFit's stimulus grid
  and time step (tested for every rfType, both hrfTypes, single and double products, junk frames,
  filters, projections). His runs' stimulus time steps differ slightly (1.49996954 to 1.49997193
  s, from the frame grabs) and pRFFit samples the HRF at the first run's step, so a
  sub-concatenation not starting with run 1 differs from the full concatenation's model
  restricted to its runs -- measured on his stimulus, relative to the model's scale, by 4.7e-7 to
  6.7e-7 for a training sub-concatenation (fold 1's) and by 1.9e-6 to 2.6e-6 for a held-out run
  (each predicted alone, with its own step) -- the order of single-precision rounding.
* **The plan** -- `prepare_cv(stim, concatInfo, fitTypeParams, labels=..., k=4,
  frame_period=...)` -> folds whose training first call (the prefit from the training runs only)
  is computed by `fold.prepare()` and released by `fold.release()`, one fold at a time.
  **Memory per fold** (his folds: 933 of 1244 frames): GLMsingle library, full prefit **0.57 GB**
  (20 x 7623 x 933 float32; all four at once 2.28 GB; the full concatenation's 0.76 GB);
  canonical 57 MB; with quickPrefit 15 MB (library). `plan.memory_report()` says it before
  anything is computed.
* **One voxel** -- `fold.fit(series)` (pRFFit on the training frames: prefit, shape grid,
  nonlinear fit, HRF re-check), `fold.evaluate(series, params, hrfIndex)` (beta = scaleAndOffset's
  clipped slope on the training runs -- equal to pRFFit's getModelResponse at the fit, bit for
  bit --, each held-out run's SSres, SStot, R2, r), `combine_folds` -> cvR2, cvr, per run, per
  stimulus type and label; `cv_voxel(plan, series)` does all folds. Many voxels: a FitPool
  (analysis/prf/pool.py, since 2026-12-15: `FitStatic`, `VoxelFit`, `fit_voxel`, `fit_voxels`)
  fits a fold from `fold.static(n)` and `fold.tasks(series)` unchanged (tested with 2
  worker processes: the same numbers as in-process), and `crossval.cross_validate` runs the
  folds over the pools (the simulation tool's former loop); `fit_results` turns its results into
  evaluate's arguments.
* **Statistics** -- `run_differences(a, b)` (per held-out run dR2 and the SStot-weighted dR2w,
  whose mean is the pooled dcvR2; per fold dR2Fold / dR2wFold; per type), `run_means` (ROI
  summaries per run or fold over voxels: mean, median or trimmed mean), `sign_flip_test` (exact
  over 2^n flips, 8 runs: p >= 1/128; or per fold, 4 folds: p >= 0.125), `corrected_t_test`
  (Nadeau & Bengio's corrected resampled t over the folds), with the caveats of section 3 in the
  docstrings.
* **No leakage** (tested): replacing a held-out run's data, its stimulus, or its concatInfo
  entries (hipassfilter, projection, junkFrames, totalJunkedFrames) changes no trained parameter,
  hrfIndex, beta or the training prefit, bit for bit; each fold's training amplitude and each
  held-out run's prediction equal pRFFit's getModelResponse on those runs alone, bit for bit.

**Calls made here, open to his veto:**

1. **cvr pools the folds' predictions** (beta*m), not the raw model time courses: each fold's
   parameters give its model its own scale (one of his voxels, (68,19,16): CSS models of RMS 1 to
   8.5 across the four folds), so pooling raw models mixed scales -- CSS's cvr 0.74 against 0.89
   pooled as predictions, its per-run r 0.84-0.94. Within one fold it is the pooled within-run
   correlation of the fold's held-out runs (both runs' demeaned frames against their m -- not the
   mean of their r); it ignores a scale error common to all folds, which cvR2 charges, and it is
   NaN where every prediction pooled is 0 (beta 0 in every fold: cvR2 is then 0). (A unit taken
   from the training model's RMS was tried and rejected: identical models then get
   fold-dependent factors -- a noise-free synthetic voxel's cvr fell to 0.9986.)
2. A voxel whose fit fails in any fold (a NaN in its training frames) gets cvR2 = cvr = NaN; its
   held-out runs are listed with NaN scores so that two models' results keep the same runs.
3. Folds stratified by the full label (type and direction group), ties broken by stimulus type;
   by type alone gives the same folds for his session. Labels from images group runs by frame
   count.
4. The constraints (paramsInfo) are made once on the full concatenation (they depend only on the
   stimulus grid), so every fold fits within the same bounds; predictions use pRFFit's
   getModelResponse precision (single products for nelder-mead, double for levenberg-marquardt).
5. betaEachScan is refused (one amplitude across the training runs), as are a scan's own junk
   frames (a concatenation has none).

The pipeline ran end to end on one of his voxels read only ((68,19,16), quickPrefit,
nelder-mead): Gaussian cvR2 0.795 / cvr 0.892; CSS 0.790 / 0.889; CSS with the library 0.787 /
0.887 (hrfIndex 7-8 per fold) -- a smoke test, not a result.

**Review fixes (2026-12-04)**, after an independent review of crossval.py (which confirmed no
leakage and the held-out predictions bit for bit): the per-run sign-flip test's caveat now names
the within-fold pairing as well as the overlap, and its nominal p is not to be reported (section
3); `sign_flip_test(values, blocks=...)` flips per fold (floor 2/2^B: 0.125 with 4 folds) and
`corrected_t_test` is new; the per-run statistic can be dR2w, whose mean is dcvR2 (the
unweighted mean can differ in sign); `sign_flip_test` refuses non-finite values and sums (it
returned p = 0 for an Inf) and always counts the observed signs and their negation; each held-out
run's prediction is flagged 'nonfinite' or 'extreme' (peak above `EXTREME_FACTOR` = 10 times the
training peak: divNorm's poles), `combine_folds` lists the flagged runs and `run_means` offers
median and trimmed means and leaves out voxels with a failed fold or a non-finite prediction by
default; folds are type-balanced (the label-level tie-break had held out every run of a type with
two runs or more -- both wedge or both ring runs -- in 629 / 513 / 79 of 3000 random layouts at k
= 2 / 3 / 4; now in none, his folds unchanged), and 'balanced' requires it; `combine_folds`
requires each run exactly once and `run_differences` the same fold plan and data; clearer errors
for `run_means([])` and non-finite fold runs; the time-step figures corrected; notes for the
simulation in the module docstring (filter synthetic noise per run as concatTSeries did; release
a fold before evaluating it). Tests added for each.

**Not built yet:** the model-recovery simulation (tools/, with the V1 truths of
tools/prf_v1_truths.py), the driver's cross-validated analysis (pRFGUI's crossval box: per fold
the first call on the training sub-concatenation and its FitPool, cvR2 / cvr overlays, each
fold's params and hrfIndex in d), a comparison tool (dcvR2 maps, ROI summaries, the tests), and
section 6's criteria. **Built since** (2026-12-16, session 21): the driver's cross-validated
analysis -- pRFGUI's crossval box with the port's rows crossvalFolds (4) and crossvalFullFit (on),
fold-major fits through the driver's pool, each scan's plan and per-voxel results in
d.crossValidation (crossval.cv_store / CVStore / cv_load), overlays cvR2 and cvr, Merge and
Continue by signature.py's crossValidation key; `matlab=True`, and continuing an analysis whose
params carry no crossvalFolds (MATLAB's), ignore the box as MATLAB does (docs/differences/prf.md,
"Cross-validation: crossval is the port's cross-validated mode") -- and the comparison tool,
tools/prf_compare_cv.py (README, "pRF model comparison: comparing two cross-validated analyses"):
two analyses' voxels matched, selected by a third analysis' cvR2 (independent of the two models),
per ROI dcvR2 and its per-run, per-fold and per-type parts with the tests above and their
caveats printed, across subjects a t test and an exact Wilcoxon (the primary inference), a dcvR2
NIfTI map for `mrpytools disp-overlay`. Still open: section 6's criteria, the noise ceiling, and
running it on his data (lV1/rV1). Suggested change elsewhere: a public `fit.py` function for the unscaled
model time course of given parameters (getModelResidual's justGetModel after pRFFit's own setup) --
crossval.py now mirrors pRFFit's parseArgs / setFitParams for that and uses fit.py's private call
context, pinned to pRFFit's getModelResponse by the tests. (Done 2026-12-15: `fit.model_context`,
`fit.model_time_course`; and the second design review's preparation for the driver's mode:
analysis/prf/pool.py, `crossval.cross_validate`, analysis/prf/signature.py with a
`crossValidation` key -- the fold plan a cross-validated scan keeps in `d.crossValidation` (k,
folds as a cell of run rows, labels), which must be equal to merge or continue --, the per-voxel
field table analysis/prf/fields.py, and the provenance record core/provenance.py.)

**The V1 truths** (tools/prf_v1_truths.py; outputs of the Claude session, not in the repo): his
FreeSurfer V1 labels (V1_exvivo.thresh) mapped into Concatenation 1 in memory -- lh 1933, rh 1571
scan voxels, 96-98 % of those with pRFNext r2 > 0.2 in the contralateral field --, voxels with the
circular Gaussian's prefit r2 >= 0.2 eligible (lh 422, rh 217), 100 per hemisphere drawn, fitted
with the library (levenberg-marquardt, quick prefit). Medians: Gaussian r2 0.41, width 1.2 deg,
eccentricity 3.4 deg, hrfIndex 7 (IQR 5-9); CSS exponent below 1 in 67 % of the voxels; noise SD /
model SD 1.2; residual AR(1) 0.09 after the filtering (0.155 before it). Default divNorm: see below.

## divNorm with the HRF library: the denominator crosses zero (2026-12-04)

The truths run found divNorm's fits more than 0.005 below the nested Gaussian's r2 in 117 of its
200 voxels. Twelve of them (6 lh, 6 rh, drawn at random), fitted again under every setting
(divNorm and the Gaussian with the same HRF type; read only):

| divNorm fitted with | below the Gaussian's r2 by > 0.005 | median r2 difference |
|---|---|---|
| canonical HRF, nelder-mead, full prefit (pRFGUI's defaults: MATLAB's setting) | 0 of 12 | +0.004 |
| canonical HRF, levenberg-marquardt, full prefit | 0 of 12 | +0.004 |
| canonical HRF, levenberg-marquardt, quick prefit | 0 of 12 | +0.004 |
| GLMsingle library, levenberg-marquardt, quick prefit | 7 of 12 | -0.154 |
| GLMsingle library, nelder-mead, quick prefit | 8 of 12 | -0.130 |
| GLMsingle library, levenberg-marquardt, quick prefit, the division before the HRF | 0 of 12 | +0.006 |

**The cause.** pRF_divNorm.m convolves the centre's and the surround's drives with the HRF and
then divides, (gc*conv(p+) + ac) / (gs*conv(p-) + dc) - ac/dc. pRFv2's canonical HRF is one gamma
(no undershoot), so conv(p-) >= 0 and the denominator >= dc > 0. Of the library's 20 HRFs, 17 have
an undershoot (down to -0.34 of the peak for HRF 1, -0.012 for HRF 17; HRFs 18-20 none worth the
name: -1e-6, 0, 0, at the 1.5-s step), so conv(p-) dips below 0
after each stimulation, and with the start's surround gain 1 and divisive constant 100 -- the
surround drives are sums over pixels, thousands at his 0.15-deg pixels -- the denominator crosses
0: the model has poles. At the canonical prefit's start point of one voxel ((66,19,20), surround
SD 4), the denominator's minimum per run was +100 with the canonical HRF, -800 to +5 with library
HRF 1, -660 to -69 with HRF 6 (that voxel's Gaussian HRF), -308 to +100 with HRF 14 and +82 to +100
with HRF 17. The joint prefit then picks poor (grid point, HRF) pairs -- mostly late HRFs with small
undershoots (14, 17) -- and every optimizer stays near them. M2's first explanation (the start is
dominated by the unnormalised surround) was wrong: the same start works with the canonical HRF.
Starting at a surround gain of 0 ('divNorm-gs0' in the truths tool) avoids the poles at the start
(0 of 200 below the Gaussian), but the model keeps them wherever gs times the undershoot exceeds
dc -- in cross-validation a fold's (gs, dc) can be pole-free on its training runs and not on a
held-out run.

**Aqil et al.'s DN model divides first**: prfpy's Norm_Iso2DGaussianModel computes the neural time
course from the stimulus through the two Gaussians and convolves the result with the HRF, so its
denominator stays >= d > 0 with any HRF. With that order (the port's divNorm with the HRF moved
after the nonlinearity, in a scratch run) the library fits of the same 12 voxels all reach the
Gaussian's r2 or more, choose the Gaussian's HRF in 9 of 12 (a neighbouring one in the other 3),
and come within -0.004 to +0.018 of CSS's r2 (in-sample). In MATLAB the same poles can arise with diffOfGamma (the canonical
difference of gammas has an undershoot). 'gaussian-DoG-CSS' also convolves first; with an
undershoot its drive goes negative before the power (no poles).

**divNorm has 6 identifiable parameters, not 8**: (gc*p + ac)/(gs*q + dc) - ac/dc =
(gc/dc) * ((p + ac/gc)/((gs/dc)*q + 1) - ac/gc), and scaleAndOffset's amplitude and offset absorb
the factor and the constant -- the time course depends on x, y, the two widths, gs/dc and ac/gc
(checked on his voxels: scaling gc, gs, ac, dc together, or gc and ac together, changes nothing).
The raw gains and constants run away along those two directions (fits with gains of 1e5-1e6), and
the information criteria of section 6 must count 6.

**For him to decide** before the simulation: which divNorm the comparison uses -- (a) a port-only
variant that divides before the HRF (Aqil et al.'s order; MATLAB's divNorm unchanged; the
comparison with CSS, whose exponent also acts before the HRF, is then like for like); (b) pRFv2's
divNorm with the library, started at a surround gain of 0; or (c) both models with the canonical
HRF only. Optionally later: divNorm fitted in its 6 identified parameters.

**His choice (2026-12-04): (a).** Built: the port-only rfType **'divNorm-neural'**
(models.pRF_divNormNeural: pRF_divNorm.m's parameters, constraints and start, the division on the
raw drives, then the HRF; docs/differences.md "the port's own rfType 'divNorm-neural'"), and a
warning when MATLAB's 'divNorm' runs with an HRF that undershoots (the library, or diffOfGamma).

## Model-recovery simulation: results (2026-12-04)

tools/prf_model_comparison_sim.py (README "pRF model comparison: model recovery (simulation)"):
synthetic voxels from the fits of 'gaussian', 'gaussian-css' and 'divNorm-neural' (library) to
his 200 V1 voxels -- each true signal the fit's scaled time course on his Concatenation 1, AR(1)
noise filtered per run as his data and scaled to the fit's residual SD (the simulated residual
autocorrelation matched his, r = 0.999) --, 100 per truth model; each cross-validated with his
folds by CSS, divNorm-neural and the Gaussian (library, levenberg-marquardt, **quick prefit** in
the sandbox: 35 min with 3 workers). Outputs: the Claude session's outputs folder,
prf_model_comparison/sim.json and v1_truths_dnn.json.

**divNorm-neural on his V1 voxels (in-sample)**: higher r2 than the Gaussian in 173 of 200
(median +0.008), than CSS in 137 of 200 (median +0.0017); normalisation strength (gs/dc times the
surround drive while the centre responds) median 2.1, >= 1 in 125 voxels. Below the nested
Gaussian by > 0.005 in 14 of 200 (local optima; CSS 3 of 200). **With the full prefit** (the GUI's
default; checked in the main session on those 14 and 10 others): 6 of the 14 still below (by
0.008-0.017), the other 8 (quick-prefit deficits of 0.011-0.090) at the Gaussian's r2 or above.

**Per voxel** (dcvR2 = cvR2(divNorm-neural) - cvR2(CSS); cvR2 itself ~0.38):

| Truth | median dcvR2 [5-95 %] | dcvR2 > 0 | beyond the Gaussian-truth spread: divNorm-neural / CSS |
|---|---|---|---|
| Gaussian | -0.0017 [-0.064, +0.007] | 27 % | 2 % / 2 % (by construction) |
| CSS | -0.0043 [-0.075, +0.004] | 18 % | 1 % / 2 % |
| divNorm-neural | +0.0006 [-0.017, +0.049] | 54 % | 26 % / 2 % |

His stimulus barely separates the two per voxel (differences of 0.001-0.005 in held-out R2): a
voxel-wise "winner" map is not interpretable; CSS truths with an expansive exponent (>= 1) are
almost never taken for divNorm-neural (3 %).

**Per ROI** (1000 ROIs of 100 voxels resampled per truth; share with p <= 0.05 for "divNorm-neural
better / CSS better"):

| Test | Gaussian truth | CSS truth | divNorm-neural truth |
|---|---|---|---|
| per-run sign flip, mean of dR2w | 0 / 99 % | 0 / 100 % | 31 / 0 % |
| per-run sign flip, median of dR2w | 0 / 73 % | 0 / 100 % | 59 / 0 % |
| corrected resampled t, mean / median | 0 / 3-23 % | 0 / 82-87 % | 2-17 / 0 % |

No test called the wrong direction under any truth. "divNorm-neural better" appeared only when it
was the truth; **"CSS better" also appears under a plain Gaussian truth** (divNorm-neural's extra
freedom does not pay off there), so it is no evidence for compressive summation -- that needs CSS
against the Gaussian. The fold-blocked sign flip cannot reach 0.05 with 4 folds.

**Local optima drive part of this**: divNorm-neural's training fit ended below the nested
Gaussian's in 33, 29 and 12 of 400 folds (Gaussian, CSS, divNorm-neural truths; mostly folds 1-2,
whose training runs hold a single wedge direction); CSS in at most 7. Re-analysed with each such
fold given the Gaussian's fold fit (which divNorm-neural reproduces exactly at gs = 0, a proxy for
a second start), the per-run test's power for divNorm-neural truths rose from 31 % to 98 % (mean)
/ 71 % (median), and "CSS better" under the Gaussian truth fell from 99 % to 41 % / 10 %. No held-out
prediction was flagged or non-finite: divNorm-neural has no poles.

**Parameter recovery** (divNorm-neural truths; the folds' median): x, y r = 0.99; centre width r =
0.83 (17 % error); surround width r = 0.65 (factor 1.6); gs/dc r = 0.67 (factor 4.8, a factor 27
between folds); ac/gc r = 0.43 (not identified). Under the Gaussian truth the fits still report a
normalisation strength of 0.19 (IQR 0.04-0.74). Maps worth showing: x, y, centre width, at most a
coarse normalisation strength.

**Caveats**: the quick prefit (the full prefit has fewer local optima, above); levenberg-marquardt
only; 100 voxels per truth (voxel fractions +-9 %), ROIs resampled from fixed pools (the 0 %
wrong-direction rates are conditional on them); independent noise across voxels (spatially
correlated noise makes ROI power optimistic); one subject's V1. To be confirmed on his Mac with
--full-prefit (README). Aqil et al. separated DN from CSS with bars of several widths and speeds;
standard bars, wedges and rings give the comparison little leverage (section 4).

**Next (for him to decide)**: a second start at the nested Gaussian's point for models that nest it
(divNorm-neural at gs = 0; CSS at exponent 1), keeping the better fit -- the fix the simulation
points to --, then the simulation again; the driver's cross-validated analysis and the comparison
tool.

**His choice: the option nestedStart** (docs/differences.md "the port's own option nestedStart"):
the Gaussian fitted first, the model fitted from its usual start and from the Gaussian's fitted
point, the better kept; 'auto' = on for divNorm-neural with levenberg-marquardt or nelder-mead-bnd
(off with plain nelder-mead, which ignores the bound the nested point sits on -- a review found it
then walks into negative surround gains), off for MATLAB's models; with the library the two ends
are compared after each one's HRF re-check.

**Second run, both models with the nested start** (the same 300 synthetic voxels and seeds;
sim_nested.json; 45 min here; run before the review's fix that compares the ends after the
re-check, which moved training r2 by at most 0.007 in ~10 % of the folds and the held-out R2 by a
median of ~0):

| Truth | median dcvR2 [5-95 %], first -> nested | ROIs of 100: "divNorm-neural better" / "CSS better", per-run sign flip on the mean of dR2w |
|---|---|---|
| Gaussian | -0.0017 [-0.064, +0.007] -> -0.0007 [-0.008, +0.005] | 0 / 99 % -> 0 / 18 % |
| CSS | -0.0043 [-0.075, +0.004] -> -0.0032 [-0.022, +0.003] | 0 / 100 % -> 0 / 100 % |
| divNorm-neural | +0.0006 [-0.018, +0.049] -> +0.0008 [-0.009, +0.049] | 30 / 0 % -> 99 / 0 % |

Training fits below the nested Gaussian (> 0.005): CSS 7/3/6 -> 0/0/0, divNorm-neural 33/29/12 ->
0/0/0 of 400 folds (checked in the main session from sim_nested.json). The nested end was kept in
63-73 % of the folds, mostly near-ties; divNorm-neural's kept fit was the Gaussian itself in
135/120/26 of 400 folds (Gaussian, CSS, divNorm-neural truths). At 50 voxels per ROI: "CSS better"
under the Gaussian truth 16 %, power for divNorm-neural truths 93 %. Per voxel still mostly
indistinguishable (calls beyond the null: CSS truths 17 % for CSS, divNorm-neural truths 28 % for
divNorm-neural; wrong calls <= 2 %). No test called the wrong direction under any truth. Parameter
recovery for divNorm-neural truths: centre width r 0.84, surround width 0.64, gs/dc 0.50,
normalisation strength 0.47 (lower than the first run's, as the fits that collapse to the
Gaussian report no normalisation).

**Reading**: with the nested start, cross-validation on his stimulus tells CSS from
divNorm-neural at the ROI level in both directions (99-100 % at 100 voxels) without wrong-direction
calls; "CSS better" under a Gaussian truth falls to 16-18 % -- still the reason "CSS better" needs
CSS against the Gaussian before it is read as compressive summation. To be confirmed on his Mac
with the full prefit (README); then the real data (lV1, rV1).
