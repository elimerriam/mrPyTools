# Differences from MATLAB mrTools: pRF (v2): the rfType 'divNorm-neural'

Part of [the index of differences from MATLAB](../differences.md).

### pRF (v2): the port's own rfType 'divNorm-neural' (2026-12-04)

(The core: `analysis/prf/models.py` `_DivNormNeural` -- model 'pRF_divNormNeural' --, the rfType
lists of `fit.py` and `lean.py`; the application: `gui.py`, `driver.py`, `merge.py`;
tests/test_prf_divnorm_neural.py. The user's decision of 2026-12-04, for the comparison of CSS and
divNorm with the GLMsingle library: notes/08.)

**What it is.** pRFv2's divNorm (models/pRF_divNorm.m, "based on Aqil, Knapen, and Dumoulin,
2021") with the division on the **neural** drives, before the HRF. Per run: p+ and p- are the
centre's and the surround's unnormalised Gaussians (centerWidth and surroundWidth, at x, y) times
each stimulus frame, summed over the pixels -- pRF_divNorm's drives, on its frames
(`zeros(1,nStimFrames)`) --; the neural time course `(gc*p+ + ac)./(gs*p- + dc) - ac/dc` of
these raw drives; then the convolution with the HRF (fitParams' canonical gamma, or with hrfType
'GLMsingle library' the voxel's kernel: the joint prefit and the re-check as for every rfType),
cut to the run's frames as convolveModelResponseWithHRF cuts it; totalJunkedFrames dropped, as
pRF_divNorm.m drops them; then pRFFit's filtering and scaleAndOffset / corr as for every model.
pRF_divNorm.m convolves p+ and p- first and then divides. Everything else is pRF_divNorm.m's:
the parameter names, descriptions and inc/dec, the constraints (x and y within the stimulus
extents; widths, gains and constants at least 0, no maxima; rounded to 0.1 by setFitParams), no
paramMin / paramMax (the constraint dialog shows no limits, as divNorm's), initParams [0 0 4 4 1 1
10 100] (so the prefit grid's points carry divNorm's surround SD 4, gains 1 and constants 10 and
100), the overlays (pRF.m's four, rfHalfWidth = centerWidth; hrfIndex with the library) and the
verbose line. In models.py it is `_DivNorm` with `hrf_first = False` and nothing else changed:
`Model.respond` combines the raw drives, `Model.after` convolves; the lean objective takes the
path of the models that convolve after their nonlinearity (one matrix filter o drop o conv per
run). Two checks of what it is: with a unit-impulse HRF (and a delayed one) 'divNorm-neural' and
'divNorm' give the same time course bit for bit -- they differ only in where the HRF enters --;
at a surround gain of 0 it is the Gaussian's time course times gc/dc (nested: the comparison's
NESTS). There is no MATLAB file.

**Why: the poles of pRF_divNorm.m with the library** (the HRF option's subsection above, "pRF_divNorm
with a kernel that undershoots has poles"). Here the denominator is `gs*p- + dc` of a drive that
is never negative (a stimulus of 0s and 1s times a Gaussian): at least dc, whatever the HRF, while
the surround gain is at least 0 -- positive while dc is above 0: the default constraints (gains
and constants at least 0), which levenberg-marquardt and nelder-mead-bnd keep and plain
nelder-mead ignores (below: its fits can end with gs < 0 or dc <= 0, and then the denominator can
cross 0 here too) -- recorded at the prefit's start for every library kernel and the
joint prefit's 20 x 196 responses all finite (`test_denominator_with_undershooting_hrfs`). The
evidence on 12 of the user's V1 voxels (6 lh, 6 rh, drawn at random among the 117 of 200 whose
divNorm fit ended more than 0.005 below the nested Gaussian's r2 in the V1 truths run --
levenberg-marquardt, quick prefit, the library; read only; notes/08):

| divNorm fitted with | below the Gaussian's r2 by > 0.005 | median r2 difference |
|---|---|---|
| canonical HRF, nelder-mead, full prefit (pRFGUI's defaults: MATLAB's setting) | 0 of 12 | +0.004 |
| canonical HRF, levenberg-marquardt, full prefit | 0 of 12 | +0.004 |
| canonical HRF, levenberg-marquardt, quick prefit | 0 of 12 | +0.004 |
| GLMsingle library, levenberg-marquardt, quick prefit | 7 of 12 | -0.154 |
| GLMsingle library, nelder-mead, quick prefit | 8 of 12 | -0.130 |
| GLMsingle library, levenberg-marquardt, quick prefit, the division before the HRF | 0 of 12 | +0.006 |

The last row is this model (a scratch run then, monkeypatching divNorm's `hrf_first`): its
library fits of the 12 voxels all reached the Gaussian's r2 or more, chose the Gaussian's HRF in
9 of 12 (a neighbouring one in the other 3) and came within -0.004 to +0.018 of CSS's r2
(in-sample). With divNorm-neural the comparison with CSS -- whose exponent also acts before the
HRF -- is like for like.

**Aqil, Knapen & Dumoulin's order, prfpy's.** Their DN model (PNAS 118:e2108713118), fitted with
prfpy's Norm_Iso2DGaussianModel, computes the neural time course from the stimulus through the two
Gaussians and convolves it with the HRF (its return_prediction's prf_amplitude, srf_amplitude,
srf_size, neural_baseline and surround_baseline are gc, gs, surroundWidth, ac and dc here). The
port takes the order, and keeps pRFv2's units and steps: the drives are sums over the stimulus
pixels (prfpy's stimulus_through_prf takes the pixel size, dx, and works in other units, so gains
and constants do not carry over between the two programs), the convolution is pRFv2's (conv, the
first n samples: no padding of the time course's start), the amplitude and offset are
scaleAndOffset's (prfpy fits a BOLD baseline and the amplitude as parameters) and the HRF,
prefit, optimizers and filtering are pRFv2's. tests/test_prf_divnorm_neural.py checks the model
time course against a literal transcription of that order (the division of the drives, numpy's
convolve cut to n, the junk frames, applyConcatFiltering) to 1e-12 of its scale, for the canonical
HRF and library kernels, single and double precision, a single scan and a concatenation with
junk frames -- and that pRF_divNorm.m's order differs from it by more than 1e-3.

**Identified parameters** (as divNorm's): `(gc*p + ac)/(gs*q + dc) - ac/dc = (gc/dc) * ((p +
ac/gc)/((gs/dc)*q + 1) - ac/gc)`, and scaleAndOffset absorbs the factor gc/dc and the constant: the
time course depends on x, y, the two widths, gs/dc and ac/gc -- 6 identified parameters, not 8
(what an information criterion must count) --, and the raw gains and constants move freely
along the two other directions (the noise-free recovery test checks the six: x, y and the widths
within 1e-4 deg, gs/dc and ac/gc within 1e-4 of theirs, r2 = 1 to 1e-9 -- the raw gains and
constants it ends with need not be the truth's: e.g. 1.39, 1.40, 6.97 and 70.0 for the truth's
1, 2, 5 and 100).

**Only the saved rfType names it.** Its parameter names are divNorm's eight, so neither names nor
a count tell the two apart: `models.model_from_params` gives pRF_divNormNeural for rfType
'divNorm-neural' alone (it is no other rfType's candidate), never from names or a count (a
'gaussian-DoG-CSS' analysis with eight parameters stays MATLAB's pRF_divNorm); `analysis_model`,
pRFFit's getModelResponse without paramsInfo, the driver's Continue, saveAnalysis' Merge and pRFPlot
go by the analysis' rfType. A 'divNorm' and a 'divNorm-neural' analysis are two models: Continue
refuses before computing ("cannot be continued with these settings: its voxels were fitted with
pRF_divNorm.m (rfType 'divNorm') and rfType 'divNorm-neural' fits pRF_divNormNeural.m"), and
pRFMergeParams' ModelMismatch adds "('divNorm' and mrPyTools' 'divNorm-neural' have the same
parameters, but 'divNorm' convolves the drives with the HRF before it divides them and
'divNorm-neural' after: two models.)".

**The algorithm: nelder-mead lets the denominator go to 0 or below.** Under the default
constraints (gains and constants >= 0), which levenberg-marquardt and nelder-mead-bnd honour, the
denominator of either divNorm is at least dc (divNorm's only with an HRF that does not
undershoot). pRFv2's nelder-mead -- pRFGUI's default algorithm -- ignores constraints, as
MATLAB's. Measured (2026-12-04, scratch scripts): synthetic voxels on bars in 8 directions over
192 x 108 pixels of 0.15 deg (the user's pixel size), 108 frames; truths either circular Gaussians
(0.6-2 deg at 1.5-6 deg eccentricity, as his V1) or divNorm-neural voxels (gs*max(p-)/dc = 2,
ac/gc half the centre's peak drive), noise 1.2 times the model's SD (r2 about 0.45; his V1
Gaussian median 0.41); fitted with the quick prefit (library) or the full prefit (canonical):

| fitted with | truths | fits | gs < 0 | dc <= 0 | denominator <= 0 somewhere |
|---|---|---|---|---|---|
| divNorm, canonical, nelder-mead | Gaussian | 80 | 20 | 0 | 0 |
| divNorm-neural, canonical, nelder-mead | Gaussian | 80 | 4 | 2 | 2 |
| divNorm-neural, library, nelder-mead | Gaussian | 80 | 2 | 3 | 3 |
| divNorm, library, nelder-mead | Gaussian | 40 | 10 | 1 | 14 |
| divNorm and divNorm-neural, canonical; divNorm-neural, library; nelder-mead | divNorm-neural | 120 | 0 | 0 | 0 |
| divNorm-neural (canonical, library) and divNorm (canonical), levenberg-marquardt; divNorm-neural, canonical, nelder-mead-bnd | Gaussian | 160 | 0 | 0 | 0 |

(divNorm's 20 negative surround gains left its denominator above 0.22 dc here, but nothing keeps
it there; a negative dc makes the denominator cross 0 where p- is small -- a pole at the edges of
each stimulation; 15-21 of 80 nelder-mead fits ended at MaxFunEvals.) So pRFGUI's rfType help
recommends levenberg-marquardt or nelder-mead-bnd for both divNorm types. No refusal and no
switch: the algorithm is the user's choice, as in MATLAB.

**What MATLAB does with such an analysis** (read from pRFv2's code, not run in MATLAB): pRFFit
does not know the rfType -- prfModel's catch-all runs pRF_divNorm, whose getFitParams reads the
eight parameters, and getRFModel makes no RF for an rfType outside its list (`rfModel = []` with an
"Unknown rfType" header) --, so pRFPlot on a voxel the analysis holds (getModelResponse) or not
(the interrogator's fit) and Continue (pRF.m:153, pRFFit's first call) stop at pRF_divNorm's first
stimulus product (`sum(sum(rfModel.*stim.im(:,:,frameNum)))` with an empty rfModel). Were the
rfType added to getRFModel's list, MATLAB would compute pRF_divNorm -- the HRF before the
division, another model -- from these parameters without an error. Loading the analysis, its
overlays, pRFPlotROI's circles and View/Modify Params depend on no model. A run that saves says
once, at the end of prepare (`driver.DIVNORM_NEURAL_SAVE_NOTE`): "(pRF) 'divNorm-neural' is
mrPyTools' own model (pRF_divNormNeural: divNorm with the division before the HRF), which MATLAB's
pRFv2 does not have: MATLAB's pRFPlot (a voxel's figure) and its Continue cannot use the analysis
this run saves (they run pRF_divNorm, its prfModel's catch-all, with no RF for an rfType it does
not know, and stop); MATLAB loads it and shows its overlays" -- and, with the library, not the
library's note (which says less).

**The application.** pRFGUI's rfType popup: its last choice, after 'gaussian-elliptical'
(`gui.PORT_ONLY_RF_TYPES`); the row's help ends with `gui.DIVNORM_NEURAL_HELP`: "divNorm-neural
(mrPyTools' own: MATLAB's pRFv2 cannot fit it, and its pRFPlot and Continue cannot use the
analysis) is divNorm with the division on the neural drives before the HRF, the order of Aqil,
Knapen and Dumoulin (2021) and prfpy, so that its denominator stays positive with any HRF while
the surround gain is at least 0 and the divisive constant above 0 (levenberg-marquardt and
nelder-mead-bnd keep them from going below 0). divNorm convolves the centre and surround drives
with the HRF first: with an HRF that undershoots (hrfType GLMsingle library, or diffOfGamma) its
denominator can cross zero, which follows from the undershoot, and its fits can fail (measured
with the GLMsingle library). nelder-mead ignores the constraints and in simulations drove the
surround gain or the divisive constant of both divNorm types below zero: fit them with
levenberg-marquardt or nelder-mead-bnd."
The driver: pRF.m's four overlays (and hrfIndex), d as divNorm's (eight parameters with divNorm's
names; hrfIndex and hrfLibrary with the library), the worker processes told the rfType with the
rest of fitTypeParams (it alone names the model); pRFPlot: the voxel's model from the registry
(pRF_divNormNeural; the r2 of its curve is the stored r2, bit for bit), MATLAB's title with
rfType divNorm-neural; notes/08's V1 truths were fitted as 'divNorm-neural' (nesting the
Gaussian).

**pRFv2's divNorm with an HRF that undershoots: a warning.** A run whose model is pRF_divNorm --
rfType 'divNorm'; 'gaussian-DoG-CSS' with `matlab=True` or `models.DOG_CSS_MODEL = 'pRF_divNorm'`;
the continuation of an analysis MATLAB made with either -- says once, last at the end of prepare
(before anything is computed; prefit-only runs too), when its HRF undershoots
(`driver.hrf_undershoot`: hrfType 'GLMsingle library'; or the canonical HRF with diffOfGamma whose
getCanonicalHRF, sampled every 0.1 s, goes below 0 -- amplitudeRatio > 0 with pRFGUI's second
gamma, never with amplitudeRatio <= 0; pRFv2's single gamma never) `driver.DIVNORM_UNDERSHOOT_WARNING`:
"(pRF) <rfType 'divNorm' (pRFv2's pRF_divNorm) | pRFv2's pRF_divNorm -- the model this run fits
for rfType 'gaussian-DoG-CSS', as MATLAB's pRFv2 does --> convolves the centre's and the
surround's drives with the HRF and then divides, (gc*conv(p+) + ac)/(gs*conv(p-) + dc) - ac/dc,
and <with hrfType 'GLMsingle library' a voxel's HRF can undershoot (17 of the library's 20 do) |
the canonical HRF with diffOfGamma (minus a second gamma) undershoots, by 0.xx of its peak>: the
convolved surround drive goes below 0 after each stimulation, so the denominator can cross 0 --
the model has poles there wherever gs times that undershoot exceeds dc, which follows from the
undershoot itself -- and its fits can fail (measured with the GLMsingle library: of 200 V1 voxels
of a 7T retinotopy session 117 ended more than 0.005 below the nested Gaussian's r2 with
levenberg-marquardt and the quick prefit; 12 of them fitted again did in 7 with
levenberg-marquardt and 8 with nelder-mead, with pRFv2's canonical gamma in none). mrPyTools' own
rfType 'divNorm-neural' divides the drives before the HRF (the order of Aqil, Knapen & Dumoulin
2021 and prfpy): its denominator stays positive with any HRF while the surround gain is at least
0 and the divisive constant above 0 (levenberg-marquardt and nelder-mead-bnd keep them from going
below 0)" -- naming what is fitted (`driver.divnorm_model_text`: a 'gaussian-DoG-CSS' run, with
matlab=True or continuing a MATLAB analysis, is not called rfType 'divNorm'), the diffOfGamma
case's evidence the library's (its poles follow by the same arithmetic). The run goes on:
MATLAB's model, as MATLAB computes it. (Before 2026-12-04's review fixes the text said "7 to 8 of
12 V1 voxels ended below the nested Gaussian's r2" -- 12 voxels re-checked among the 117 of 200
that had failed --, an unconditional "stays positive with any HRF", and "rfType 'divNorm'" for a
'gaussian-DoG-CSS' run.)

**Tests** (tests/test_prf_divnorm_neural.py; ~25 s, the application's on the mini session cut
from the 7T retinotopy session): the registry (the rfType list, the dispatch also with
matlab=True, divNorm's parameters exactly, never inferred from names or counts, analysis_model,
an explicit model checked, getModelResponse without paramsInfo); the time course against prfpy's
order written out (both HRF types, both precisions, junk frames, filters); the unit-impulse HRF
(both divNorms bit for bit equal, through getModelResidual and get_model_response); surround gain
0 = the Gaussian times gc/dc; the lean objective as tests/test_prf_lean.py requires (96 cases,
639 of 672 evaluations lean, largest differences 1.6e-14) and with library kernels (140 of 144);
the denominator record above; a noise-free voxel recovered by levenberg-marquardt (both HRF types:
r2 = 1 to 1e-9, the six identified quantities within 1e-4; the voxel fitted as divNorm does not
reach r2 = 1); the driver's FitPool with 2 worker processes equal to the in-process fits, bit for
bit; pRFGUI's list and help; `hrf_undershoot`; the run's messages in every case above; an analysis
with the library (overlays, d, the file, pRFPlot's curve: its r2 the stored one bit for bit,
divNorm's curve another); Continue and Merge between 'divNorm' and 'divNorm-neural' refused both
ways, the files unchanged, and a divNorm-neural analysis continued and merged. Changed
expectations of existing tests: the rfType lists (tests/test_prf_elliptical.py,
test_prf_elliptical_app.py, test_prf_gui_logic.py, test_prf_reference.py, test_gui.py),
tests/test_prf_crossval.py's truths and its every-rfType case list (the cross-validation now also
runs 'divNorm-neural', both HRF types), tests/test_prf_hrflibrary_app.py's library note test (the
poles' warning after the library note for 'divNorm' and MATLAB's 'gaussian-DoG-CSS').

**The existing rfTypes unchanged** (checked against the source before this work, 2026-12-04):
tests/test_prf_hrflibrary.py's `test_differential_against_the_source_before` (the fitting core:
every one of the eight existing rfTypes, the three algorithms, the lean objective on and off --
the first call's prefit and paramsInfo, a fit's struct, optim_info and printed lines,
getModelResponse, getModelResidual around the fit) passes, bit for bit; and a driver-level check
(a scratch script, the old and the new source each in its own process on copies of the mini
session: `driver.pRF` for each of the eight rfTypes x both hrfTypes x the three algorithms -- 45
runs, gaussian-hdr with the canonical HRF only, 3 voxels each, the quick prefit, one or two
workers) gave the same d (params, r, r2, linearCoords, hrfIndex), overlays and messages -- 4,230
values bit for bit -- but for the one intended difference: the poles' warning in the three runs
of 'divNorm' with the library. (test_prf_elliptical_app.py's and test_prf_hrflibrary_app.py's
driver-level differential tests require a source from before the elliptical model or the
library, and refuse this one.)
