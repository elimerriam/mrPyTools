# pRF model comparison: a proposal (2026-12-04)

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
the DN model is pRFv2's divNorm, (gc*p+ + ac)/(gs*p- + dc) - ac/dc -- by cross-validated R2 (fit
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
* *Within one subject*: the 8 held-out runs are independent replications of the test data:
  per run the ROI's mean dcvR2 (each run is held out in exactly one fold), then a sign-flip
  permutation test over the 8 runs (256 permutations: smallest two-sided p 1/128). The training
  sets overlap, so this is approximate (there is no unbiased estimator of a cross-validation
  score's variance: Bengio & Grandvalet 2004); the simulation of section 5 calibrates it.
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
which may differ from the formulation of other implementations (to be checked against Aqil et
al.'s prfpy before numbers are compared); pRFv2's CSS raises the drive to its exponent before the
HRF (as Kay et al.).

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
* parameter recovery for divNorm (which of its 8 parameters his stimulus identifies), which
  decides which parameter maps mean anything.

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
