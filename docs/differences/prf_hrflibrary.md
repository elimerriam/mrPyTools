# Differences from MATLAB mrTools: pRF (v2): the HRF option 'GLMsingle library'

Part of [the index of differences from MATLAB](../differences.md).

### pRF (v2): the port's own HRF option 'GLMsingle library' (2026-12-03)

(The fitting core: `analysis/prf/hrflibrary.py` (new; `data/getcanonicalhrflibrary.tsv`,
`data/GLMsingle_LICENSE.txt`), `fit.py`, `models.py` (`Model.drives`), `lean.py`;
tests/test_prf_hrflibrary.py. The driver, pRFGUI and pRFPlot are the application side's: the
marked place at the end of this subsection.)

**What it is.** MATLAB's pRFv2 has one HRF, its canonical gamma (pRFGUI's timelag, tau,
exponent, optionally a difference of gammas), the same for every voxel; its rfType
'gaussian-hdr' fits the HRF's lag and width per voxel instead. The user's decision of
2026-12-03: an HRF option for every rfType -- `fitParams.hrfType` 'canonical' (pRFv2's, the
default, also when the field is missing: MATLAB's analyses, old scripts) or 'GLMsingle library',
each voxel's HRF chosen from GLMsingle's 20 --, his hypothesis being that choosing from a library
is more efficient and stable than gaussian-hdr's free HRF parameters. Any other hrfType is a
ValueError naming the two values (`hrflibrary.hrf_type`). gaussian-hdr fits its own HRF and
cannot be combined with the library: pRFFit refuses it (ValueError, `fit.LIBRARY_REFUSAL`;
`fit.check_hrf_type(fitTypeParams, model)` lets a driver refuse before computing). MATLAB's
pRFv2 ignores the field (its pRFFit reads only its own).

**The library and its provenance.** GLMsingle (Prince, Charest, Kurzawski, Pyles, Tarr & Kay,
eLife 2022; https://github.com/cvnlab/GLMsingle; BSD 3-Clause, Copyright (c) 2021 Kendrick Kay)
keeps its library as `matlab/utilities/getcanonicalhrflibrary.tsv` (and an identical
`glmsingle/hrf/` copy): 501 rows x 20 columns, each column `spm_hrf(0.1, params)` with
parameters from the Natural Scenes Dataset -- the response to a 0.1-s stimulus sampled at 0.1 s
from 0 to 50 s, written with 5 significant digits (the .m file's "FOR OUR RECORDS" comment);
these responses to a 0.1-s stimulus peak from 2.7 to 5.7 s, in GLMsingle's order
(non-decreasing; the kernels pRF uses, responses to a whole stimulus frame, peak later: below).
The port bundles the file byte for byte (SHA-256
9e7b5c293819dc0d85b0006bc8712459db82d0d2a7695ce7219fde0efb5f0106, `hrflibrary.TSV_SHA256`,
checked when it is read; `.gitattributes` marks `data/` `-text`, so that no checkout converts
its line ends, which the check would refuse) with GLMsingle's license beside it (the BSD notice
must go with every copy) and ships both as package data (pyproject.toml), so a non-editable
install has them.
`hrflibrary.getcanonicalhrflibrary(duration, tr)` is the .m transcribed: duration 0 means 0.1;
each HRF convolved with a boxcar of `max(1, round(duration/0.1))` samples (`conv2`; MATLAB's
round, half away from zero: 0.45 s gives 5 samples where Python's round would give 4; 0.15 s,
1.4999999999999998 samples, gives 1); resampled at `0:tr:(n-1)*0.1` (MATLAB's colon) from the
knots `(0:n-1)*0.1` by `interp1(..., 'pchip')`; each row divided by its maximum. `hrflibrary.pchip`
is a literal port of MATLAB's pchip.m (pchipslopes, pwch, ppval: the interior slopes the weighted
harmonic mean of the secants where they agree in sign, else 0; the non-centred three-point end
slopes with their shape-preserving corrections; Horner on the pp form), with no scipy (the
user's Mac has none). GLMsingle's own Python getcanonicalhrflibrary is not its MATLAB one (it
divides by the library's overall maximum, samples to `ceil(n*0.1)` s and returns float32): the
port follows the MATLAB file. Uncertain: MATLAB's interp1 may compute 'pchip' through
griddedInterpolant, whose order of operations is not public -- the same numbers to rounding is
expected; the MATLAB check below measures it. Against a transcription of the .m written in the
tests from MATLAB's documented algorithm (Fritsch-Carlson slopes as Moler's pchiptx writes them,
the Hermite basis, numpy's convolve for conv2), for durations 0, 0.04, 0.05, 0.15, 0.45 and 1.5
s and TRs 0.1, 0.8, 1, 1.5 and 2 s: within 6.7e-16 (of a peak of 1); each row's maximum exactly
1.

**The kernels at the stimulus' time step, and why.** `hrflibrary.prf_library(dt)` =
`getcanonicalhrflibrary(dt, dt)`, dt the stimulus' time step (pRFFit's `stimDeltaT =
median(diff(stimT))`, at which pRFv2 samples its canonical HRF too). pRFv2 multiplies the RF with
each frame and convolves that series with the HRF sampled at the time step: each frame's product
stands for the stimulus shown during the whole frame, so the matching library response is the
one to a stimulus lasting one time step -- duration dt, not GLMsingle's instantaneous 0.1 s.
(pRFv2's canonical getCanonicalHRF is the gamma's value at the samples, an impulse response;
the library's kernel is its HRF integrated over the frame.) Both are normalised to a peak of 1;
the scale is the regression's either way. At 1.5 s: a boxcar of 15 samples, 35 samples (0 to
51 s; the canonical runs to 25 s); a time step that is not a multiple of 0.1 s gets the nearest
(1.75 s: 1.8 s, the .m's rounding). `hrflibrary.library_hrf(dt, k)` gives kernel k as
getCanonicalHRF gives its HRF (time and hrf rows). **Their peaks**: a response to a stimulus
lasting a whole frame peaks later than GLMsingle's response to 0.1 s -- with frames of 1.5 s
3.4 to 6.5 s after the frame's onset (HRFs 1-20: 3.4, 3.6, 3.7, 3.8, 3.9, 4.0, 4.2, 4.4, 4.6,
4.8, 5.1, 5.3, 5.5, 5.6, 5.9, 6.0, 6.2, 6.4, 6.4, 6.5 s: the 0.1-s responses' peaks plus 0.7-0.8
s; the continuous response, whose pchip has no overshoot), the same at the 7T session's 1.49997
s; as sampled at 1.5 s the largest sample lies at 3.0 s (HRFs 1-3), 4.5 s (4-11), 6.0 s (12-19)
or 7.5 s (20) -- at 1.49997 s 2.99994, 4.49991, 5.99988 and 7.49985 s. (At 1 s: 3.2-6.2 s; at
2 s: 3.7-6.9 s.) hrfIndex keeps GLMsingle's order, which is that of these peaks too
(non-decreasing).

**Where the kernel enters.** Exactly where the canonical HRF does -- `fit._model_time_courses`,
getModelResidual, the lean objective, getModelResponse, dispModelFit: the models do not tell the
two apart (`Model.respond(..., hrf, ...)`) --, so before the nonlinearity for the models that
convolve first (pRF_DoG_CSS: each drive convolved, weighted, summed and powered; pRF_divNorm:
each convolved, then divided) and after it for the others (pRF_gaussian, pRF_css's power,
pRF_diffGaussian, pRF_divGaussian, pRF_elliptical): checked against literal computations
(`test_kernel_before_the_nonlinearity_where_the_model_says`: to 1e-12; the other order differs
by more than 1e-3).

**pRF_divNorm with a kernel that undershoots has poles** (found 2026-12-04, notes/08 "divNorm
with the HRF library"; the port's own rfType 'divNorm-neural' below is the answer the user
chose). pRF_divNorm.m divides the convolved drives, `(gc*conv(p+) + ac)/(gs*conv(p-) + dc) -
ac/dc`. pRFv2's canonical HRF is one gamma, never negative, so its denominator is at least dc;
17 of the library's 20 kernels have an undershoot (down to -0.34 of the peak for HRF 1; HRFs
18-20 none worth the name), as has the canonical difference of gammas (diffOfGamma), so the
convolved surround drive goes below 0 after each stimulation and, the drives being sums over
pixels (hundreds to thousands) against pRF_divNorm's start (surround gain 1, divisive constant
100), the denominator crosses 0 already at the prefit's start: recorded on 0.25-deg pixels by
`test_denominator_with_undershooting_hrfs` (tests/test_prf_divnorm_neural.py) -- below 0 at all
196 quick-grid points with HRF 1, at 100-192 of them with HRFs 2-12, 16 with HRF 13, all 196
with diffOfGamma, at none with the canonical gamma or HRFs 14-20 (with the user's 0.15-deg
pixels HRF 14 too, at 148 of 196). Fits then fail: of the user's 200 V1 voxels divNorm's library
fits ended more than 0.005 below the nested Gaussian's r2 in 117 (the V1 truths run:
levenberg-marquardt, quick prefit); 12 of those 117 fitted again did in 7 (levenberg-marquardt)
and 8 (nelder-mead), none with the canonical gamma (the table in the 'divNorm-neural'
subsection). The poles follow from the undershoot by arithmetic (any HRF that goes negative, the
canonical difference of gammas too); the library is the measured case. Kept as MATLAB's model --
what the user sees matches his MATLAB -- with a warning at the start of such a run
(`driver.DIVNORM_UNDERSHOOT_WARNING`, the application side's).

**The joint prefit** (the user's decision): the prefit grid evaluated with all 20 HRFs --
`fit.prefit_model_responses` computes, for each batch of grid points, the stimulus products
once (`Model.drives`) and the model's respond() with each kernel -- giving 20 x grid points x
frames (`fit.prefit.modelResponse`, 3-D, with `prefit.hrfIndices` 1..20); slab k is bit for bit
the prefit's computation with HRF k (normalised as MATLAB normalises the prefit) before its
rounding to float32. The best (grid point, HRF) pair (`fit.best_prefit_pair`: r against
tSeriesNorm as `best_prefit`, NaN left out, the first of equal values in the order of the HRFs
and then the grid) gives the start -- x, y, rfHalfWidth and the model's initParams(4:end) -- and
the HRF, which the nonlinear fit keeps fixed; pRF_elliptical's shape grid is evaluated with that
HRF. **prefitOnly** returns that pair (the grid point's parameters, `fit.hrfIndex`, r, r2,
bestFitVoxel). **Float32 storage**: the joint prefit is 7623 x 20 x T values -- 66 MB at 108
frames, 0.76 GB at the user's 8-run concatenation of 1,244 frames (1.5 GB as float64; the
canonical prefit, float64 as before, 76 MB) -- held by the driver's workers through one
memory-mapped file. It only picks the start, so it is stored as float32: r is computed with
float32 products (BLAS), whose rounding is at most `(T+2)*u/(1-(T+2)*u)` (u = 2^-24; every
response and tSeriesNorm have norms of at most 1), and every pair within twice that bound of the
largest float32 value is computed again in double -- the choice is the double-precision best of
the stored responses, and a float64 prefit could choose another pair only where the two pairs'
r lie within 2u (1.2e-7) of each other. Measured: on 200 noisy voxels with the full prefit
(8-direction bars, noise 0.5-2 times the signal) float32 and float64 storage chose the same pair
every time; the smallest gap between a voxel's best two pairs was 8.7e-6. Tested also on random
rows with near-ties a float32 ulp apart (`test_float32_storage_and_near_ties`).

**The re-check** (the user's decision): after the fit, in the model's canonical form, the
optimizer's own objective (nelder-mead's -corr on its scaled series, levenberg-marquardt's sum of
squares) is evaluated at the fitted parameters with each of the 20 HRFs -- the lean objective's
values where it has them, the stimulus products computed once and shared (`lean.evaluate_hrfs`:
each value the one its own call gives), getModelResidual's with that HRF elsewhere. The lowest
wins; ties keep the fit's HRF; NaN is never chosen (nelder-mead's -corr is NaN for an HRF whose
model correlates negatively: scaleAndOffset's slope is clipped at 0). Where another HRF wins, the
fit is redone **once** from the fitted parameters with it (its end in the canonical form too, no
second re-check) and the end with the better objective is kept -- in practice the refit's, which
starts below the first end's value; the first end on a tie or a NaN. The outputs (r2, r, the
fields) are getModelResidual's with the final HRF. `optim_info` gets 'hrfIndexPrefit',
'hrfForced', 'hrfRecheckValues' (20 values), 'hrfRefit', 'refit' (that optimizer's
fval/resnorm, exitflag, output, lean), 'hrfRefitKept' and 'hrfIndex'; its 'fval'/'resnorm',
'exitflag', 'output' and 'lean' stay the first optimizer call's; the re-check's evaluations are
counted nowhere (as the shape grid's).

**hrfIndex and the fit's fields.** A library fit returns `fit.hrfIndex` (1-based, a float) --
absent with 'canonical' (its fit struct as before) -- and `fit.canonicalModel`, the voxel's
kernel as MATLAB's canonicalModel is the canonical gamma: MATLAB's fit convolves with
getCanonicalHRF at the stimulus' time step and keeps (and dispModelFit and pRFPlot draw) the same
gamma sampled at the frame period, so the port keeps the response function the fit convolves
with -- to a stimulus lasting one time step -- sampled at the frame period,
`getcanonicalhrflibrary(stimDeltaT, framePeriod)` (`fit._Ctx.library_hrf_shown`;
`hrflibrary.library_hrf(dt, k, tr)`): the fit's own kernel where the time step is the frame
period, the same curve at the frame period's samples where the two differ -- not, there,
getcanonicalhrflibrary(framePeriod, framePeriod), the response to a stimulus as long as a volume
(`test_kernel_shown_at_the_frame_period`: frames of 0.75 s, volumes of 1.5 s). On the 7T session
(a time step of 1.49997 s, frames of 1.5 s) the kernel shown is getcanonicalhrflibrary(1.5, 1.5)
bit for bit, within 1e-4 of the fit's own. getCanonicalHRF's at the frame period otherwise. The
verbose line ends with " hrfIndex=k". pRFFit's `hrfIndex=` (a MATLAB-style argument; None or
NaN: not given; with 'canonical' only those): **getModelResponse** with the library needs it (a
stored voxel's d.hrfIndex: ValueError without) and returns the model with that kernel,
`fit.canonical` that kernel as canonicalModel keeps it and `fit.hrfIndex`; reproduces the fit's
model at its parameters bit for bit (`test_get_model_response_reproduces_the_fit`). A **fit**
given it uses that HRF throughout -- its prefit's slab (a prefit computed without one holds only
that HRF's responses, outside the interrogator), the shape grid, the optimizer -- with no
re-check: a script's or the API's option, as no application path passes hrfIndex to a fit
(pRFPlot's fit now and its Shift refit choose the HRF again, joint prefit and re-check); only
getModelResponse gets a stored voxel's. The **interrogator** computes the joint prefit and keeps
it for its next clicks (those given hrfIndex too); its key holds hrfType (also under
`fit.MATLAB_INTERROGATOR_PREFIT`, which never reuses the other option's prefit); dispModelFit's
title names "GLMsingle library HRF k" and its HRF panel shows that kernel as canonicalModel keeps
it; the re-check's 20 evaluations draw nothing (`fit._Ctx.draw`: with dispFit the objectives are
getModelResidual's, whose figure would otherwise run through HRFs 1-20 before the final one).
Its parameter dialog (the first click, or Shift) answered with a setting pRFFit refuses --
rfType 'gaussian-hdr' with the library -- is refused right after the dialog
(`fit.check_hrf_type`: fit.LIBRARY_REFUSAL) and not kept, so that the next click asks again
instead of raising the same error. A prefit of the other option given to a fit: ValueError.

**The lean objective and its cache.** Each library kernel gets its own constants (the HRF
convolution, junk frames and filtering as matrices) within the fit's fingerprint entry of the
operator's cache, keyed by the library's SHA-256, the index and the kernel's values -- a fit and
its re-check use up to 20 kernels, which never evict one another (CACHE_ENTRIES = 4 fingerprints,
each with all its HRFs: the canonical one too); the fingerprint is computed once per fit. On an
8-run concatenation of 1,244 frames (4 x 168 + 4 x 143) each kernel's matrices take 1.56 MB for
the models that convolve after their nonlinearity and 3.12 MB for pRF_DoG_CSS and pRF_divNorm:
31 and 62 MB per worker for the 20 (per fingerprint; a run fits one). The lean values agree with
getModelResidual's with the same kernel to 2.2e-14 in double, and getModelResidual given the lean
products to 2.0e-14 in single precision (every rfType but gaussian-hdr, both algorithms, a
single scan and a concatenation with junk frames: `test_lean_value_agrees_with_library_hrfs`).

**What stays bit for bit.** With hrfType 'canonical' or absent everything is what it was: a
differential check against the source before (the main session's copy, src_before15), each in a
process of its own, 4,384 results and 42.3 million values -- getModelResidual (full and
justGetModel) and batched model time courses for the eight rfTypes, both objectives, both
precisions, a single scan, a concatenation and one with junk frames, betaEachScan, matlab on and
off; the first calls' prefits (quick and, for every rfType, full), prefitOnly, whole fits with
the three algorithms, the lean objective on and off and matlab on and off (structs, optim_info,
every printed line and warning), getModelResponse -- all equal; the application side's
differential test (seventeen driver runs: tests/test_prf_elliptical_app.py, whose guard now also
accepts a source from before this library) passes against it. Kept as tests:
`test_canonical_defaults_bit_for_bit` (no hrfType, None, '', [], 'canonical': the same prefit,
fits, prefitOnly, getModelResponse, lines and optim_info, no hrfIndex) and
`test_differential_against_the_source_before` (MRPY_PRF_SOURCE_BEFORE; every rfType and
algorithm, the lean objective on and off).

**Recovery and the re-check** (synthetic voxels; 8-direction bars of 33 x 33 pixels of 0.625
deg, 108 frames of 1.5 s; a random library HRF, centre within 7 deg, SD 0.7-4 deg; 40 voxels per
row, 30 for pRF_elliptical; pRFFit's full prefit unless 'quick'; noise as a multiple of the
signal's SD -- r2 about 0.81 at 0.5, 0.53 at 1). Noise-free, the joint prefit chose the true HRF
for every voxel, also off its grid and with the quick prefit, and every fit returned it and the
RF (the core tests: within the optimizer's own tolerances, `test_recovery_noise_free`; no
re-check refitted). With noise:

| algorithm, prefit, noise | prefit's HRF right (+-1) | fit's HRF right (+-1, +-2) | refits (they made it right) | centre error median / 90 % |
|---|---|---|---|---|
| nelder-mead, full, 0.5 | 28 (40) | 29 (40, 40) | 3 (2) | 0.29 / 0.66 deg |
| nelder-mead, full, 1 | 23 (34) | 22 (34, 39) | 1 (0) | 0.67 / 1.20 deg |
| levenberg-marquardt, full, 0.5 | 34 (39) | 35 (39, 40) | 1 (1) | 0.34 / 0.65 deg |
| levenberg-marquardt, full, 1 | 21 (33) | 20 (33, 40) | 3 (1) | 0.57 / 0.97 deg |
| nelder-mead, quick, 0.5 | 28 (40) | 29 (40, 40) | 7 (4) | 0.29 / 0.66 deg |
| levenberg-marquardt, quick, 0.5 | 29 (39) | 34 (39, 40) | 5 (5) | 0.34 / 0.65 deg |
| nelder-mead, gaussian-elliptical, full, 0.5 | 22 (30) | 24 (30, 30) | 2 (2) | 0.27 / 0.68 deg |

The re-check refits rarely after the full prefit (0-8 % of the noisy voxels) and more often after
the quick one (13-18 %), mostly to the true HRF; with noise the HRF is identified to within one
library neighbour (the 20 are close at 1.5 s sampling) in 83-100 % of these voxels. On the speed
runs' voxels below (cardinal bars, 30 voxels) it refitted 1 of 10 good, 1 of 10 weak and 2 of 10
pure-noise voxels -- the last for nothing.

**Against gaussian-hdr and the canonical HRF** (tools/prf_hrf_recovery.py; the user's hypothesis
that the library is "more efficient and stable than allowing each HRF parameter to float
freely"). Synthetic voxels with known circular pRFs (SD 0.5-4 deg, centres at 2-8 deg) and known
HRFs, fitted exactly as pRF Analysis (v2) fits a voxel (FitPool, pRFGUI's defaults, full prefit,
lean objective), three ways on the same voxels: 'gaussian' with the canonical HRF, 'gaussian'
with the library, 'gaussian-hdr'. So that no method wins only because the truth came from its
own family, four kinds of true HRF: random library HRFs; pRFv2 gammas (gaussian-hdr's family:
timelag 0.2-1.8 s, tau 0.4-0.9 s, i.e. time to peak 2.2-6.3 s, FWHM 2.1-4.8 s); SPM double
gammas, the library's own construction (spm_hrf parameter sets that reproduce the 20 library
HRFs within 3.9e-4 of the peak, HRFs 11-20 needing spm_hrf's onset; NSD's own parameters are not
public), each delay and dispersion perturbed by up to +-15 %, the ratio by up to +-30 %, the
onset by +-0.5 s -- in neither family (best library kernel correlation 0.997 in the median,
minimum 0.953; best gamma 0.990, minimum 0.865); and pRFv2's default gamma. Every truth goes
through the model's own code; the noise SD is 0, 0.5 or 1 times the signal's (r2 about 1, 0.8,
0.5), white or AR(1) 0.3. Sandbox run of 2026-12-03/04, 10,530 fits: bars8 with 50 voxels per
condition with levenberg-marquardt (LM) and 30 with nelder-mead (NM), plus his 8-run
concatenation (1,244 frames, read only) at noise 1. (Time to peak, here and below: that of the
kernel the model convolves with -- a gamma's timelag + 5 tau; a library or SPM HRF's response to
one stimulus frame, from its onset, as above: 3.4-6.5 s for the 20 library kernels at 1.5 s, so
that the earliest gamma truths peak up to 1.2 s before any of them.)

- **Efficiency.** Per voxel and worker, canonical / library / gaussian-hdr: bars8 LM 27 / 35 /
  92 ms, NM 57 / 64 / 300 ms; concatenation LM 103 / 128 / 233 ms, NM 266 / 305 / 929 ms. The
  library is 2.6-4.7 times as fast as gaussian-hdr on the bars and 1.8-3.0 times on the
  concatenation, at 1.1-1.3 times the canonical's cost (27/35, 57/64, 103/128, 266/305), plus its joint prefit once per scan (2.9
  against 1.9 s; 17 against 7 s on the concatenation).
- **Stability.** No library or gaussian-hdr fit failed. gaussian-hdr ended the HRF at a timelag
  bound (0 or 3 s) or with an FWHM under 1 s in 30-54 % of the noisy voxels on the bars (36-45 %
  with LM for gamma truths, its own family; 7-17 % on the concatenation), and in 23-32 % of the
  noise-free voxels with library or SPM truths. Its timelag and tau errors were anti-correlated
  (r -0.95 to -0.99): timelag + 5 tau is identified, the parameters singly are not -- even for
  gamma truths at noise 0.5, timelag was off by -1.0 to +1.6 s (10th-90th percentile, LM). The
  bound hits came at true timelags far from the bounds and cost little in the pRF (centre 0.28
  against 0.25 deg). The library's HRF is plausible by construction; with library truth it chose
  the right one of the 20 in 100 / 76 / 43 % of the voxels at noise 0 / 0.5 / 1 (a neighbour in
  100 / 100 / 92 %; 97 % exact on the concatenation).
- **Accuracy.** With noise the library and gaussian-hdr place the centre equally well for every
  kind of truth (sizes 1-4 pooled, noise 0.5, LM: 0.21 against 0.21 deg for library truth, 0.22
  against 0.22 for gamma, 0.23 against 0.24 for SPM; for gamma truths gaussian-hdr is the closer
  in 59-66 % of paired voxels). The library recovers the size better unless the truth is a gamma
  (median absolute error 9.1 against 13.7 % for library truth, 8.5 against 12.2 % for SPM, 10.8
  against 10.8 % for gamma), and the HRF better for library and SPM truths (kernel correlation
  0.99 against 0.95; time to peak off by 0.2 against 0.4-0.5 s), while gaussian-hdr gets a
  gamma's time to peak closer (0.15-0.25 against 0.30-0.35 s). The canonical HRF loses whenever
  the truth is not its own gamma: centre errors 1.5-2 times the library's, 17-35 % of the voxels
  more than 1 deg off (late HRFs), sizes inflated by +210-260 % for 0.5-deg pRFs and +75-115 % at
  1 deg.
- **Uncertain.** The sampling error (30-50 voxels per condition: a median's 95 % CI is about
  +-0.03 deg at noise 0.5); the noise model; whether real HRFs lie inside any of these families;
  gaussian-hdr's start (pRFv2's prefit with the canonical HRF); one seed; sandbox timings.

**Speed and memory** (the sandbox, one thread, OPENBLAS_NUM_THREADS=1; tools/prf_bench.py's
synthetic stimulus: 143 x 192 pixels, 108 frames, full field, bars in the cardinal directions;
pRFGUI's full prefit; 15 voxels -- 12 for pRF_elliptical --, a third good, a third weak, a third
noise; ms per voxel: the prefit's choice, the fit, the re-check and refits):

| rfType, algorithm | canonical | GLMsingle library | gaussian-hdr |
|---|---|---|---|
| gaussian, nelder-mead | 77 (92) | 95 (92) | 365 |
| gaussian, levenberg-marquardt | 33 (38) | 44 (57) | 108 |
| gaussian-elliptical, nelder-mead | 391 | 267 | -- |
| gaussian-elliptical, levenberg-marquardt | 297 | 287 | -- |

(the voxels made with random library HRFs; in brackets made with prf_bench's gamma HRF, like
pRFv2's canonical.) The library costs the per-voxel choice among 20 x 7623 pairs (2.5 ms at 108
frames, 19.6 ms at 1,244, against 0.2 and 2.0 ms), the re-check (about 6 ms at 108 frames: the
20 HRFs' objectives made, one stimulus product, 20 small matrix products) and its refits (2-3 of
these 15 voxels; 4 of 30 in a longer run: 1 good, 1 weak, 2 noise); the fits themselves take
about as many evaluations as the canonical HRF's, more or fewer depending on which HRF the data
were made with (an HRF that does not fit makes the elliptical shape work harder: 391 against 267
ms). gaussian-hdr, which fits its HRF's two parameters, took 2.5-3.8 times as long as the
library (365 against 95 and 108 against 44 ms) and 3.3-4.7 times as long as the canonical HRF;
in the simulation above, with more voxels, 2.6-4.7 times as long as the library on its bars and
1.8-3.0 times on his concatenation. The joint prefit (once per scan): 3.1-3.6 s against 2.2-2.7
s at 108 frames (66 against 6.6 MB); at 1,244 frames (the same stimulus, 143 x 192 pixels) 22.4
s against 7.7 s, 759 MB (float32) against 76 MB, the process' peak RSS 1.23 GB against 0.49 GB
(where it is computed: the first call; the workers map the file). (The simulation's runs, other
stimuli and another load: 2.9 against 1.9 s on its bars of 143 frames, 17 against 7 s on his
concatenation.)

**Memory of a whole-brain run** on his 8-run concatenation (1,244 frames, pRFGUI's full prefit,
20 workers): the joint prefit is 7623 x 20 x 1,244 x 4 B = 0.76 GB -- held twice, as the GUI
process' own copy (its peak RSS ~1.2 GB while computing it, against ~0.5 GB for the canonical
prefit) and as a 0.76-GB .npy file in $TMPDIR that the workers memory-map, whose pages they
share through the file cache (once, not 20 times) --, and each worker keeps the lean constants
of the 20 kernels, 31 MB (62 MB for gaussian-DoG-CSS and divNorm: 1.56 and 3.12 MB a kernel,
"The lean objective and its cache"), 0.6-1.2 GB over 20 workers: roughly 2-2.7 GB on top of a
canonical run while the scan is fitted (the canonical prefit takes 76 MB, the canonical HRF's
constants 1.6-3.1 MB a worker), and 0.76 GB more of $TMPDIR. A pRFPlot click that fits a voxel
now (pRFFit's interrogator) computes its own joint prefit in the GUI process, another 0.76 GB,
kept for the next clicks.

**Open** (for the user): the re-check of voxels without signal costs refits that change nothing
useful (a threshold on r2 before the re-check would avoid them); the joint prefit could be held
far smaller for the models that convolve after their nonlinearity (each pair's response is the
HRF's linear map of the grid point's drive, so r is the drive times the series pushed back
through each kernel: 7623 x T drives and 20 x 7623 norms instead of 20 x 7623 x T responses, the
choice per voxel one matrix product of 7623 x T by T x 20) -- not done: the contract and the
driver's memory-mapped prefit as they are.

#### MATLAB check of the library (validation/hrflib_check.m, suite 'hrflib')

**Run by the user on 2026-12-04 (MATLAB R2025b Update 7): the port is GLMsingle's MATLAB.**
validation/hrflib_check.m records GLMsingle's own getcanonicalhrflibrary (his copy,
~/proj/GLMsingle, commit 1ab54a6) for 119 designed (duration, TR) pairs -- durations 0-4 s incl.
0.25 and 1.25 s, where MATLAB's round and round-half-to-even differ, TRs 0.1-3 s incl. ones that
do not divide 50 s, and (1.5 s, 1.5 s), his stimulus' step --, the stages of three of them, and
MATLAB's interp1 'pchip' on 27 designed vectors (every branch of pchip's slopes and end
corrections, flat steps, sign changes, uneven spacing, 2 and 3 points, queries at knots and
ends); tests/test_prf_hrflibrary_reference.py compares the port with all of it: the library file
is GLMsingle's (its SHA-256), the query times MATLAB's colon, getcanonicalhrflibrary within 0.06
eps of the scale (0.0078 of its derived tolerance, 2(k+3) eps), pchip within 1 eps of the
series' scale (0.125 of its tolerance, 8 eps), the convolution and the stages exact. Recorded in
validation/reference_manifest.json; the comparison passes on his Mac and here.

#### The application side of the HRF option (driver, pRFGUI, pRFPlot)

(2026-12-03: `analysis/prf/gui.py`, `driver.py`, `merge.py`, `plot/prfplot.py`;
tests/test_prf_hrflibrary_app.py, the dialog-row tests of tests/test_prf_reference.py, one GUI
test in tests/test_gui.py.)

* **pRFGUI's row hrfType** (mrPyTools' own: `gui.hrf_type_row`, `gui.PORT_ONLY_FIT_ROWS`): a
  popup of 'canonical' (the default) and 'GLMsingle library' among pRFFit's rows, just before
  the HDR's rows (after dispStimScan, before timelag). Unlike numWorkers it changes what is
  computed: it moves into `params.pRFFit` with MATLAB's rows, the analysis keeps it (in the view
  and in pRF.mat), and the worker processes get it with the rest of fitTypeParams. Its help
  (`gui.HRF_TYPE_HELP`, no '=' in it): "The hemodynamic response function of the model
  (mrPyTools' own row: MATLAB's pRFv2 has only its canonical HRF and ignores this setting).
  canonical: pRFv2's gamma function with the parameters below (timelag, tau, exponent; with
  diffOfGamma minus a second gamma), the same for every voxel. GLMsingle library: each voxel's
  HRF is one of the 20 HRFs of GLMsingle's library (Prince et al. 2022, eLife), derived from the
  Natural Scenes Dataset (Allen et al. 2022, Nature Neuroscience), chosen by the prefit, which is
  evaluated with every HRF, and checked again after the fit (a better HRF at the fitted
  parameters: the fit is redone once with it). The analysis then has the overlay hrfIndex (1 to
  20 in GLMsingle's order, from the earliest-peaking HRF to the latest: as the fit uses them,
  the responses to one frame of the stimulus peak 3.4 to 6.5 s after its onset with frames of
  1.5 s), and timelag, tau, exponent, diffOfGamma and the second gamma's rows are unused. Not
  with rfType gaussian-hdr, which fits its own HRF. MATLAB's pRFPlot and Continue would compute
  such an analysis' voxels with the canonical HRF." (The peaks: the kernels' at the stimulus'
  time step, "The kernels at the stimulus' time step" above -- not GLMsingle's responses to a
  0.1-s stimulus, 2.7 to 5.7 s. The references as GLMsingle's README gives the first -- Prince,
  Charest, Kurzawski, Pyles, Tarr & Kay, eLife 11:e77599 -- and its wiki the second, "the NSD
  data paper": Allen et al., Nature Neuroscience 25:116.) The rows timelag ... stay enabled with
  the library (the help says that they are unused; mrParamsDialog's 'contingent' follows a
  checkbox's 0 or 1, and hrfType is a popup). The read-only display (View/Modify Params)
  shows hrfType in its place -- 'canonical', before timelag, for params without the field
  (MATLAB's analyses, old scripts: they mean the canonical HRF). pRFFitParamsOnly's dialog
  (pRFFit's interrogator, Shift in pRFPlot) has the row too. Like numWorkers, the row departs
  from "same controls and rows". tests/test_prf_reference.py's dialog-row tests compare MATLAB's
  recorded rows -- the main dialog, pRFFitParamsOnly's, the display -- with the port's without
  this row and check its place (right after dispStimScan, right before timelag); MATLAB's params
  have pRFFit's fields without it (`gui.MATLAB_FIT_PARAM_NAMES`; `gui.FIT_PARAM_NAMES` are the
  port's rows).
* **Refused before anything is computed** (prepare, `driver._refuse_hrf_type` --
  fit.check_hrf_type --, before the stimulus is prepared and the constraint dialog asked): rfType
  'gaussian-hdr' with the library, "(pRF) rfType 'gaussian-hdr' fits its own HRF (its timelag and
  tau): it cannot be combined with hrfType 'GLMsingle library' (use hrfType 'canonical', or
  another rfType). Nothing was computed." (fit.LIBRARY_REFUSAL's text), and an hrfType that is
  neither value ("(pRF) hrfType must be 'canonical' or 'GLMsingle library', not 'foo'. Nothing
  was computed."); pRF returns None and installs nothing (mlr.warn: the status bar).
* **What the analysis stores.** A library run's d (each scan's) gets, after MATLAB's fields
  (canonicalModel last), `hrfIndex` -- 1 x voxels in d.params' order, each voxel's library HRF
  (1-based, a whole number from 1 to 20 as a double; NaN where the fit gave nothing) -- and
  `hrfLibrary` (`driver.hrf_library_record`), what reproduces the kernels: `source` 'GLMsingle
  getcanonicalhrflibrary', `sha256` (the bundled file's, `hrflibrary.TSV_SHA256`), `duration` and
  `tr` (both the stimulus' time step, pRFFit's stimDeltaT = median(diff(stimT)): 1.49997 s on the
  7T session's runs), `time` (1 x n, s) and `hrfs` (the 20 kernels, row k hrfIndex k: 20 x 35
  there, 5.6 kB) -- `getcanonicalhrflibrary(duration, tr)` gives them again bit for bit. The
  fits' hrfIndex comes back from the worker processes in each voxel's result (`pool.fit_task`:
  each voxel's `pool.VoxelFit` carries `hrf_index`; None with the canonical HRF).
  canonicalModel (pRF.m's canonical model after each block) is getModelResponse's on the voxel
  found, given that voxel's hrfIndex: its kernel as the fitting core keeps it (the response the
  fit convolves with, sampled at the frame period: "hrfIndex and the fit's fields" above). The
  search (`driver._canonical`) passes over a voxel without a finite hrfIndex -- its fit gave
  nothing, or it is not fitted yet -- without calling pRFFit or saying anything, as the canonical
  HRF's search passes over a voxel whose time series holds a NaN, and stops at the first voxel
  not fitted yet, canonIdx left on it, so that the next block's search starts there (the
  canonical HRF, the same for every voxel, runs on into the later blocks' voxels, reading each
  from the file): canonIdx moves as in a canonical run wherever the voxels that have no fit are
  those with a NaN, with `matlab=True` too (its calls get MATLAB's first-voxel params and the
  HRF of the voxel tried), and where a whole block has no fit the next block's first fitted
  voxel gives the canonical model (`test_canonical_search_with_the_library`). The params keep
  hrfType. A canonical run's d has no new field.
* **The overlay hrfIndex** (`driver.HRF_INDEX_OVERLAY`, `driver.HRF_INDEX_SPEC`): a library
  analysis' overlays are pRF.m's four, the model's own (an elliptical analysis' three) and then
  hrfIndex -- five, or eight for 'gaussian-elliptical' --: range and clip [1 20], MATLAB's
  summer(256) (`driver._summer`, MATLAB's formula: a sequential map no other pRF overlay uses,
  dark green the earliest peak, yellow the latest -- GLMsingle's order, in which the kernels'
  peaks rise: 3.4 to 6.5 s after a frame's onset with frames of 1.5 s), colormapType 'normal',
  interrogator pRFPlot, mergeFunction pRFMergeParams, the four's fields; its values the fits'
  hrfIndex, equal to d.hrfIndex at every voxel of d, NaN elsewhere. Canonical analyses keep their
  four (seven) overlays.
* **Messages.** A library run that saves says once, at the end of prepare (mlr.warn: the status
  bar and command window; never a worker or the install), `driver.LIBRARY_SAVE_NOTE`: "(pRF)
  hrfType 'GLMsingle library' is mrPyTools' own HRF option, which MATLAB's pRFv2 does not have:
  MATLAB's pRFPlot (a voxel's figure) would compute the voxels of the analysis this run saves
  with pRFv2's canonical gamma HRF instead of each voxel's library HRF (d.hrfIndex), and its
  Continue would fit the new voxels with that HRF -- wrong model curves and fits, without an
  error; MATLAB loads the analysis and shows its overlays" -- not for the port's own models
  ('gaussian-elliptical', the port's 'gaussian-DoG-CSS': pRF_elliptical, pRF_DoG_CSS), whose
  own notes say that MATLAB's pRFPlot and Continue cannot use the analysis at all (they stop
  before any HRF); MATLAB's divNorm model of 'gaussian-DoG-CSS' (`matlab=True`) gets it. The
  verbose lines end with " hrfIndex=k" (the fitting core's). Nothing new for the canonical HRF.
* **MATLAB's view of such an analysis** (read from pRFv2's and mrTools' code, not run in MATLAB):
  pRFv2's pRFFit reads neither hrfType nor d.hrfIndex / d.hrfLibrary. Loading the analysis
  (viewSet newAnalysis) shows its five overlays, hrfIndex with its colormap; View/Modify Params
  lists hrfType as one more field; pRFPlotROI depends on no HRF. pRFPlot on a stored voxel
  computes its model with the canonical gamma of the params' timelag, tau and exponent -- a wrong
  curve, the HRF panel "lag: tau:" --, and on a voxel the analysis does not hold fits it with
  that HRF and replaces the four overlays (hrfIndex untouched). Continue fits the new voxels with
  the canonical HRF and pRFv2's pRFMergeParams joins them: the merged d is the new one's, without
  hrfIndex (its params, linearCoords and r joined), while saveAnalysis.m adds the file's hrfIndex
  overlay as it is (an overlay the new analysis lacks), holding the old voxels' values. The
  port's pRFPlot then draws the old voxels with the overlay's hrfIndex and says of the new ones
  that they have none.
* **Continue and saveAnalysis' Merge.** One analysis holds the fits of one HRF setting: a
  continued run (`params.mergeAnalysis`) whose hrfType is not the analysis' -- an analysis
  without hrfType counting as 'canonical' -- is refused before anything is computed, e.g. "(pRF)
  Analysis 'pRFlib' cannot be continued with these settings: its voxels were fitted with hrfType
  'GLMsingle library' and these settings have hrfType 'canonical' -- one analysis holds the fits
  of one HRF setting. Nothing was computed.", as is a run whose view's analysis and file hold
  different settings ("... cannot be continued: its file ... holds fits made with hrfType
  'canonical', the analysis in the view holds fits made with hrfType 'GLMsingle library' -- ...";
  `signature.Continuation.analysis`, the first stage of a continued run's checks, after the
  analyses' fits are compared). pRFGUI's 'Continue
  existing analysis?' continues with the analysis' own params, so only a script or such a
  disagreement meets these. A continued library analysis fits its new voxels with the library.
  pRFMergeParams refuses to join the fits of two HRF settings (`merge.HRFMismatch`, a
  ModelMismatch, which saveAnalysis' Merge says: "(pRFMergeParams) Not merged: the analysis in
  the file holds fits made with hrfType 'canonical', this analysis fits made with hrfType
  'GLMsingle library' -- one analysis cannot hold the fits of two HRF settings. The file is
  unchanged; the new analysis stays in the view (File > Analysis > Save can save it under another
  name)."; `merge.analysis_hrf_type`) and joins d.hrfIndex as it joins params and r -- the new
  voxels', then the file's voxels the new run did not compute, sorted (MATLAB's setdiff); NaN for
  the voxels of a d without one; hrfLibrary the new d's --; saveAnalysis pairs the two hrfIndex
  overlays by name and pRFMergeParams' overlay rule joins them (the new run's value where it has
  one, the file's elsewhere).
* **pRFPlot.** A stored voxel of a library analysis: pRFFit's getModelResponse with its hrfIndex
  -- d.hrfIndex, else the hrfIndex overlay's (a MATLAB-continued analysis' old voxels); with
  neither, "(pRFPlot) Voxel [x y z] of analysis '...' has no hrfIndex (d.hrfIndex, the hrfIndex
  overlay): its fit failed, or it was added by MATLAB's Continue (fitted with the canonical HRF).
  Its model with the GLMsingle library cannot be computed" and no figure -- and the HRF panel
  draws that kernel as the fitting core keeps it (getModelResponse's canonical: the response the
  fit convolved with, sampled at the frame period, as MATLAB's panel samples the canonical gamma)
  titled "HRF k of 20 (GLMsingle)" (`prfplot.HRF_TITLE`) instead of MATLAB's "lag: %0.2f tau:
  %0.2f", which the canonical HRF keeps. A voxel fitted now (pRFFit's interrogator: the joint
  prefit, kept for the next clicks) sets the hrfIndex overlay to the fit's hrfIndex; Shift's
  refit -- whose dialog can change hrfType -- sets it NaN for the canonical HRF, the new index for
  the library; d keeps the old fit. Neither passes hrfIndex to the fit: it chooses the HRF again
  (joint prefit, re-check). A dialog answer pRFFit refuses (rfType 'gaussian-hdr' with the
  library) is refused right after the dialog and not kept: the next click asks again.
* **The joint prefit's memory.** Each scan's first pRFFit call computes the joint prefit in the
  computing thread: 20 x 7623 x frames float32 for pRFGUI's full prefit -- 66 MB at 108 frames,
  0.76 GB at the 8-run concatenation's 1,244 frames (the canonical prefit: 76 MB, float64), a
  peak RSS of ~1.2 GB while it is computed there (the fitting core's measurements above). With
  more than one worker it is written once into the run's temporary folder (Python's tempfile:
  $TMPDIR, else /tmp or the system's) as an .npy file which every worker maps read-only (its
  pages shared through the file cache: once, not once per worker); the GUI process keeps its copy
  for the scan; the folder is removed when the scan's fits end (Cancel and errors too). With the
  workers' lean constants for the 20 kernels (31 MB each, 62 MB for gaussian-DoG-CSS and
  divNorm), a whole-brain library run of the concatenation with 20 workers needs roughly 2-2.7
  GB more memory than a canonical run, and 0.76 GB of the temporary folder; a pRFPlot click that
  fits a voxel now, another 0.76 GB in the GUI process, kept for the next clicks ("Memory of a
  whole-brain run" above).
* **Tests** (tests/test_prf_hrflibrary_app.py, on the mini session: 12 voxels of Raw scan 1 in
  a tmp copy): the row (its place, choices, help, the display, pRFFitParamsOnly); the overlay's
  settings; 'gaussian' with levenberg-marquardt and the quick prefit -- five overlays agreeing
  with the registration, d.hrfIndex equal to the overlay at every voxel and in 1-20, d.hrfLibrary
  reproducing hrflibrary.prf_library at the stimulus' time step, the canonical model the first
  voxel's kernel, one and two workers identical (d, overlays, messages); 'gaussian-elliptical'
  with the library (eight overlays); pRF.mat in the copy holding hrfIndex, hrfLibrary, the
  overlay and hrfType; Continue with two workers merging d.hrfIndex and its overlay; the
  refusals (the other hrfType on Continue both ways, an analysis without hrfType, the view and
  its file disagreeing, saveAnalysis' Merge, gaussian-hdr with the library, an unknown hrfType)
  before the stimulus is prepared; the save note's cases; pRFMergeParams' unit cases; pRFPlot's
  model curve (getModelResponse with the voxel's hrfIndex, bit for bit; not the canonical HRF's;
  d.hrfIndex is the voxel's own fit's HRF: with it the model correlates with the time series as
  d.r says, to 1e-12, with the next HRF it does not), HRF panel (the kernel), the message for a
  voxel without hrfIndex, the fit now and Shift's two settings; and on grid_session's synthetic
  voxels the canonical search (`test_canonical_search_with_the_library`, matlab off and on: the
  first voxels without a fit -- canonIdx and the search's lines as a canonical run's, no
  'failed', no warning -- and a first block without one). The fitting core's tests add the
  kernel shown where the stimulus' time step is not the frame period, the re-check drawing
  nothing in the interrogator, and the interrogator's dialog refused before it is kept
  (tests/test_prf_hrflibrary.py).
* **The canonical HRF unchanged**: `test_differential_canonical_against_the_source_before`
  (MRPY_PRF_SOURCE_BEFORE: the source before the library -- the main session's src_before15;
  the old process checks that it imported that source and that it has no hrflibrary module) runs
  the old driver and pRFPlot in a process of their own and the new ones here, on copies of the
  same mini session (Raw scans 1 and 2), eight runs with the quick prefit: 'gaussian' with
  levenberg-marquardt (no hrfType at all -- MATLAB's analyses, old scripts --, one worker, saved:
  pRF.mat) and with nelder-mead (8 voxels, hrfType 'canonical' as pRFGUI gives it, two workers);
  'gaussian-elliptical' with levenberg-marquardt (4 voxels, 'canonical', saved: pRFell.mat; left
  out against a source without that rfType); 'gaussian-hdr' with nelder-mead-bnd (4 voxels, no
  hrfType); 'gaussian-css' with levenberg-marquardt (4 voxels, 'canonical'); 'divNorm' prefit
  only (no hrfType); 'gaussian-diffs' with levenberg-marquardt on 4 voxels ('canonical', saved:
  pRFdiffs.mat) and its Continue (the other 8 voxels, two workers, saveAnalysis' Merge) -- and
  after each run pRFPlot's figure of one or two stored voxels. The same d, analysis (params and
  every overlay), messages and warnings (the times, process counts and the session's folder
  normalized), figures (titles, traces, images, limits) and saved files, but the dates. Checked
  that it can fail: a d.ver of 2, or a blank added to the HRF panel's title, fails it, and
  pointed at the current source the old process refuses. test_prf_elliptical_app.py's
  differential test (seventeen runs: every rfType of MATLAB's, the three algorithms, the full
  prefit, two workers, matlab=True, a concatenation, a Continue with Merge -- its params now
  carrying hrfType 'canonical', which the old source ignores) passes against the same source.
  Not covered there: nelder-mead and nelder-mead-bnd for every rfType, the full prefit but for
  'gaussian', more than two workers, a base or ROI restriction.
