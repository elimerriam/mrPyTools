# Differences from MATLAB mrTools: pRF (v2): the option nestedStart

Part of [the index of differences from MATLAB](../differences.md).

### pRF (v2): the port's own option nestedStart (2026-12-04)

(The core: `models.py` -- `Model.nests_gaussian`, `Model.nested_params`, `nested_point`,
`gaussian_frames`, `nests_gaussian_in` --, `fit.py` -- pRFFit's ``nested``, `nested_start_setting`,
`nested_start_wanted`, `nested_start_applies`, `nested_fit_type_params`, `nested_params_info` --;
the application: `gui.py` (the row), `driver.py`, `merge.py`, `crossval.py`;
tests/test_prf_nested_start.py. The user's decision of 2026-12-04, notes/08.)

**What it is.** A model that contains the circular Gaussian as a special case can end its fit in
a local optimum below that Gaussian: in the model-recovery simulation (notes/08) divNorm-neural's
training fits ended below the nested Gaussian in 33, 29 and 12 of 400 folds (Gaussian, CSS and
divNorm-neural truths; quick prefit), fewer but some with the full prefit, and re-analysed with
each such fold given the Gaussian's fit the per-run test's power rose from 31 % to 98 %. The
user's decision (verbatim from the question he answered): "A port-only pRFGUI option: models that
contain the Gaussian are also fitted from the Gaussian's point (divNorm-neural at surround gain 0,
CSS at exponent 1) and the better fit is kept. On by default for divNorm-neural, off by default
for MATLAB's models (CSS still matches MATLAB unless checked). The comparison runs both models
with it on." So pRFFit, given the voxel's Gaussian fit, fits the model from its usual start (the
prefit's point, the start candidates) **and** from the model's nested point at the Gaussian's
fitted parameters, and keeps the end with the lower objective; MATLAB's pRFv2 has no such thing
(and ignores the field).

**The option** -- pRFGUI's row `nestedStart` (mrPyTools' own, right after quickPrefit;
`gui.nested_start_row`, `gui.PORT_ONLY_FIT_ROWS` = ('nestedStart', 'hrfType')): a popup of
'auto' (the default, also what params without the field mean: `fit.nested_start_setting`), 'on'
and 'off'. 'auto' is on for 'divNorm-neural' (`fit.NESTED_AUTO_RF_TYPES`) with an algorithm that
honours the constraints -- levenberg-marquardt or nelder-mead-bnd (`fit.ALGORITHMS_WITH_CONSTRAINTS`;
a missing algorithm is setFitParams' default nelder-mead-bnd) -- and off with plain nelder-mead
(`fit.nested_auto_declined`; the run says why: "Nelder-mead and the bound" below), and off for
every other rfType -- MATLAB's seven and 'gaussian-elliptical', whose numbers do not change --;
never for prefitOnly (no nonlinear fit: `fit.nested_start_wanted`). 'on' is on with any
algorithm, with nelder-mead and a nested point on a bound with a warning. Like hrfType it moves
into `params.pRFFit` and the analysis keeps it (MATLAB ignores it); the read-only display shows it
('auto' for params without it); pRFFitParamsOnly's dialog does not: **pRFFit's interrogator and
pRFPlot's fit of a voxel the analysis does not hold fit from the usual start only** (pRFFit does
not fit the Gaussian itself: the callers -- the driver, crossval -- supply it; open: the
interrogator could, with a second kept prefit). Its help (`gui.NESTED_START_HELP`, no '='): what
it does, which models and at which point, that the Gaussian takes the model's HRF and that with
the library both fits are re-checked before they are compared, its cost, nelder-mead's walk off
a bound (the run warns), why (notes/08), that 'auto' is on for divNorm-neural with
levenberg-marquardt or nelder-mead-bnd only and fits MATLAB's models as MATLAB fits them, and
where it is not used. Any other value -- a script's -- is refused before anything is computed
("(pRF) nestedStart must be 'auto', 'on' or 'off', not 'maybe'. Nothing was computed.");
crossval's prepare_cv raises the same ValueError.

**Nelder-mead and the bound** (the review of 2026-12-04, verified): at the nested point
divNorm-neural's surround gain is 0, its minimum (as gaussian-diffs', gaussian-divs' and
divNorm's: `driver.NESTED_BOUND_TEXT`), where its usual start has 1. Plain nelder-mead -- pRFGUI's
default algorithm -- ignores the constraints: from the bound its simplex walks into negative
surround gains as often as not, and the comparison keeps that end where it fits better. On 30
noisy Gaussian voxels (the test bars, centres within +-7 deg, SD 0.6-3 deg, noise 0.6-1.5 times
the signal's SD) the kept fits had a negative surround gain in 10-14 with the nested start against
1-4 without (the reviewer's three settings: canonical HRF and quick prefit, the library, the full
prefit; this session's rerun, canonical and quick: 11 against 6), a divisive constant of 0 or less
-- a pole -- in 2-4 against 1-4, kept nested ends with normalisation strengths of -13.6 and -6.5
(poles) among them; levenberg-marquardt and nelder-mead-bnd in none. So 'auto' is on for
divNorm-neural only with an algorithm that keeps the constraints, and with plain nelder-mead
the run says once, at the end of prepare (`driver.NESTED_AUTO_OFF_NOTE`): "(pRF) nestedStart
'auto' leaves the nested start off for rfType 'divNorm-neural' with nelder-mead, which ignores
the bound the nested point sits on (surround gain 0, its minimum) and from there walks into
negative surround gains: use levenberg-marquardt or nelder-mead-bnd for the divNorm types, as the
rfType help recommends, and 'auto' fits from the nested start too". 'on' with nelder-mead stays
allowed (the algorithm is the user's choice); where a scan's nested point lies on such a bound the
run warns after the nested start's note (`driver.NESTED_NELDER_MEAD_WARNING`): "(pRF) The nested
start with nelder-mead: nelder-mead ignores the bound the nested point sits on (surround gain 0,
its minimum), so its fits from there can walk into negative surround gains -- for the divisive
models a denominator that crosses zero; levenberg-marquardt and nelder-mead-bnd keep the
constraints (the rfType help recommends them for the divNorm types)". (Not for gaussian-css's
exponent 1 or gaussian-hdr's HRF, which lie inside the constraints; not for pRF_elliptical's
sigmaRatio 1, whose canonical form makes a sigmaRatio below 1 the same ellipse; not for
pRF_DoG_CSS, whose usual start has its surround amplitude at 0 already.)
`test_nelder_mead_from_the_nested_point` documents it (the kept fit still at least the
Gaussian's; surround gains and constants off their bounds), `test_driver_messages` the messages.
A continued run whose 'auto' would be refused against an analysis fitted with the nested start
under the earlier rule says so ("(nestedStart 'auto', which leaves it off for rfType
'divNorm-neural' with nelder-mead)").

**The nested points** (`Model.nested_params`; `models.nested_point` takes the Gaussian's x, y and
|rfWidth| -- its RF depends on the width's square: nelder-mead's negative widths are the same RF
-- and the model's own start values, its initParams, for the parameters that do not matter
there):

| rfType (model) | nested point | equal to pRF_gaussian's time course (up to scale and offset) |
|---|---|---|
| gaussian-hdr (pRF_gaussianhdr) | timelag, tau (and with diffOfGamma amplitudeRatio, timelag2, tau2) at their start values: fitParams' canonical HRF | bit for bit |
| gaussian-css (pRF_css) | css 1 (``power(x, 1)`` is x) | bit for bit |
| gaussian-diffs (pRF_diffGaussian) | surroundGain 0; surroundRatio 2, centerGain 1 (None for a start centre gain <= 0) | bit for bit |
| gaussian-divs (pRF_divGaussian) | surroundGain 0 (``rPlus./(1 + 0*rMinus)``); surroundRatio 2 | bit for bit |
| gaussian-DoG-CSS (pRF_DoG_CSS) | surroundAmplitude 0, exponent 1 (the sign-preserving power and the file's: an exponent of 1 is an integer); surroundWidth 4, centerAmplitude 1 (None for <= 0) -- its start values are B2 0 and exponent 1 already: its prefit is the Gaussian's | bit for bit |
| divNorm (pRF_divNorm; also 'gaussian-DoG-CSS' with matlab=True) | surroundAmplitude 0; surroundWidth 4, centerAmplitude 1, actConst 10, divConst 100 (None for a start gc or dc <= 0) | to rounding: ``(gc*p+ + ac)/dc - ac/dc`` is ``(gc/dc)*p+`` to rounding; within 1.1e-15 of the scale on a single scan, 3.9e-14 with a concatenation's filtering |
| divNorm-neural (pRF_divNormNeural) | as divNorm's (the division before the HRF, linear at gs 0) | to rounding: within 1.4e-15 / 2.0e-14 |
| gaussian-elliptical (pRF_elliptical) | sigmaRatio 1, theta 0 (makeRFGaussian bit for bit) | bit for bit |
| gaussian (pRF_gaussian) | none: it is the Gaussian (`Model.nests_gaussian` False; 'on' does nothing for it, said) | -- |

Verified through pRFFit's getModelResponse (each model scaled to the same series as the Gaussian
at its parameters: equal scaled responses mean equal time courses up to scale and offset), for a
single scan and a two-run concatenation with a hipass filter and a projection, nelder-mead's
single and levenberg-marquardt's double stimulus products, the canonical HRF and library kernels
(gaussian-hdr: canonical only; the library is refused for it), random Gaussian parameters
(`test_nested_point_is_the_gaussian`). **gaussian-hdr has a nested point although the brief that
started this expected none** ("fitted HRF"): at its start values its HRF is fitParams' canonical
gamma, the HRF the Gaussian is fitted with, and the time courses agree bit for bit -- so it
contains the Gaussian (off under 'auto', as every MATLAB model). **Frames**: a model contains the
Gaussian only where it computes the Gaussian's frames (`models.gaussian_frames`; pRF_gaussianhdr
/ DoG_CSS allocate the run's frames). By default every model drops the run's
totalJunkedFrames(i) (since 2026-12-08: "The junk frames the models drop" above), so junk frames
take no nested point away. With matlab=True each file's own rule: pRF_gaussian drops no junk
frames (its line is commented out) while pRF_css / diffGaussian / divGaussian drop a
concatenation's junkFrames(i) and pRF_DoG_CSS / divNorm / gaussianhdr totalJunkedFrames(i); with
junk frames (or a scan's own junk frames the voxels' calls add to totalJunkedFrames:
`fit.voxel_concat_info`) those models have no nested point there -- 'gaussian-elliptical' still
has --, and the run says so for 'on'. (The user's sessions have none: his concatenation's
junkFrames and totalJunkedFrames are 0.)

**Constraints.** The Gaussian is fitted within the model's own constraints on x, y and the width
(`fit.nested_params_info`: the model's paramsInfo's first three -- every model's first three
are x, y and a width; with the default constraints pRF_gaussian's own, but for
pRF_elliptical's one-pixel floor; no second constraint dialog), so its point lies inside them; the
other values are inside the default constraints too, **on a bound** for the surround gains of
gaussian-diffs, gaussian-divs and the divNorms (0, their minimum), DoG-CSS's surroundAmplitude (0,
its maximum) and the elliptical sigmaRatio (1, its minimum) -- the nested point is exactly the
Gaussian only there. levenberg-marquardt (lsqnonlin's trust-region-reflective as ported) starts
on a bound as anywhere feasible -- it replaces only an infeasible start --: a component on its
bound whose gradient points into the box is scaled by 1 (definev's unbounded side), so the steps
move it off the bound, and its finite-difference step is taken into the box; where the gradient
points out it stays (the constrained optimum along it). nelder-mead-bnd's transformation (lb +
z^2) is flat at a bound and fminsearch's initial simplex moves a zero coordinate by 0.00025
(6.25e-8 in the parameter): from the nested point it refines x, y and the width but explores the
surround little -- it keeps the fit at or above the Gaussian, levenberg-marquardt explores from
there. (Moving the point inside by a small amount would not help -- the simplex then spans ~10 %
of a small value -- and by a large one it would no longer be the Gaussian.) Plain nelder-mead has
no constraints: "Nelder-mead and the bound" above. A nested point beyond a bound of an algorithm
with constraints -- only where the user's constraint dialog excludes a value of it, e.g. css >=
1.5 -- is moved onto the bound (the least move into the box); optim_info 'nestedStartClipped' says
where that changes the nested time course (`fit._same_time_course`: the model's time courses at
the two points, each centred and divided by its norm, more than 1e-9 apart): it is then no longer
the Gaussian. A move that does not change it is none: pRF_elliptical's theta at sigmaRatio 1 (a
range of theta that excludes 0), a surround ratio or width at surround gain 0 (gaussian-divs'
minimum 3 above its start value 2), a gain or constant that only scales the time course (the
divNorms' gc, ac, dc at gs 0). (Before 2026-12-04's review fixes any move was flagged.)
pRF_elliptical's nested fit starts at the best of the nested point and the shape grid made around
it (`Model.start_candidates`, as the usual start's), the point itself first (taken on a tie), so
its start is never worse than the Gaussian.

**The Gaussian** (`fit.nested_fit_type_params(fitTypeParams, model)`; the review of 2026-12-04):
(1) **its HRF is the model's.** fitParams' canonicalFunction / canonicalParams -- a script's:
MATLAB's mlrRunPRF.m sets 'rmHrfTwoGammas' -- are read by pRF_gaussian (getFitParams passes them
to getCanonicalHRF) and by the port's pRF_elliptical, which inherits it, but by no other model
file, whose HRF stays the gamma of timelag, tau and exponent. Copied into the Gaussian's
fitTypeParams they made the Gaussian another model's: at its nested point gaussian-css's and
divNorm-neural's time courses differed from that Gaussian's by 39 % of their scale (measured; the
review: 37 %) while `nested_start_applies` said yes. They are dropped from the Gaussian's
fitTypeParams unless the model uses them (`models.Model.uses_canonical_function`: pRF_gaussian,
pRF_elliptical), so that the nested point is the Gaussian's time course again -- bit for bit for
gaussian-css and the elliptical, within 1e-12 of the scale for divNorm-neural
(`test_the_gaussian_takes_the_model_hrf`). (The alternative, no nested point where the HRFs
differ, would have left such scripts without the nested start; the Gaussian is only the nested
start's helper -- what it must be is the Gaussian the model contains, which has the model's HRF.)
With hrfType 'GLMsingle library' the fields matter to neither (the library kernel replaces the
canonical HRF). (2) **its start is raised off a positive width floor** for an algorithm with
constraints, as pRF_elliptical's start candidates are (`fit._start_off_floor`, triggered by the
Gaussian's fitTypeParams field ``nestedGaussian`` 1, which `nested_fit_type_params` sets): with
the elliptical's floor of one stimulus pixel, a prefit width below it (the test bars' 0.5 deg
against 0.625 with the full prefit; never on the user's stimulus, whose smallest prefit width is
2.4 pixels) made lsqnonlin replace the whole start by the box's centre ([0, 0, 1.125]: converged,
in 13-16 iterations instead of 4-11) and put fminsearchbnd on the floor, where its transformation
is flat; now the width is at least 1.1 times the floor (x and y as they are, as the candidates').
A floor of 0 -- every other model's default -- changes nothing (bit for bit), and a 'gaussian'
run, which has no such field, starts where MATLAB's does whatever its constraints
(`test_elliptical_gaussian_start_off_the_floor`).

**pRFFit** (``nested``: the Gaussian's fit -- a pRFFit struct or dict with ``params``, with the
library ``hrfIndex``, optionally ``r2`` -- or its parameter vector): after the usual start's fit
(in the canonical form; with the library its re-check of the 20 HRFs, as a fit without the nested
start), the nested fit (with the library the Gaussian's HRF fixed, a forced hrfIndex that one;
ValueError where the Gaussian's hrfIndex is missing), its end in the canonical form and -- with
the library -- re-checked the same way (at most one refit); the two ends compared by the
optimizer's own objective as getModelResidual computes it (levenberg-marquardt's sum of squares,
nelder-mead's -corr), each with its own final HRF: the lower kept -- the usual end on a tie or
where the nested end is NaN, the nested where only the usual is NaN; an error in the nested fit
or its re-check keeps the usual end. Every optimizer accepts only improvements of its start
(lsqnonlin steps that lower the sum of squares; fminsearch's best vertex), and so does the
re-check (a refit's end only where its objective is lower), so the kept objective is at most the
nested point's, which is the Gaussian's to rounding -- **the kept fit's r2 is at least the
Gaussian's**, rounding aside (`test_kept_fit_never_below_the_gaussian`, within 1e-9: every model
with a nested point under levenberg-marquardt, and gaussian-css and divNorm-neural also under
plain nelder-mead -- the canonical HRF -- and nelder-mead-bnd -- the library; before 2026-12-04's
review fixes the list held plain nelder-mead for gaussian-css only, though this text said "for the
two of the comparison") -- and at most the usual end's: **never below the fit without the nested
start** (the usual end is that fit, its re-check included, bit for bit). The fit gets
``nestedStartWon`` (1 the nested end, 0 the usual, NaN no nested point), optim_info 'nestedStart'
(the start used), 'nestedStartWon', 'nestedStartClipped', 'nestedHrfIndex', 'nestedValues' (the
two compared objectives, each end's final), 'nested' (that optimizer's 'fval'/'resnorm',
'exitflag', 'output', 'lean', the start candidates', with the library the nested end's
re-check -- 'hrfRecheckValues', 'hrfRefit', 'refit', 'hrfRefitKept', 'hrfIndex' --; 'error' where
the nested fit raised -- the usual end then kept: the nested start never costs a fit that would
succeed without it) and 'gaussianR2'; with the library the top-level re-check fields are the
usual end's and 'hrfIndex' the kept end's; the verbose line ends with " nestedStartWon=1
(Gaussian r2=0.43)". Without ``nested`` nothing changes. Ignored by prefitOnly, returnPrefit and
getModelResponse.

**Each end re-checked before the comparison** (2026-12-04, the model-recovery simulation's
finding after the option was built): the two ends were first compared and only the kept one
re-checked, so the kept end could finish below what the other would have reached after its own
re-check -- a usual end whose prefit HRF was not the best loses to the nested end by a little and
then misses its re-check's gain. In the simulation 55, 38 and 44 of 400 divNorm-neural folds
(Gaussian, CSS and divNorm-neural truths) and 1, 15 and 8 CSS folds ended more than 1e-4 below
what the usual start alone reached, by at most 0.007 in training r2; on the test bars 2 of 60
divNorm-neural voxels (library, levenberg-marquardt, quick prefit) by 0.0034 and 0.0065, none
with each end re-checked first (`test_the_ends_compared_after_the_recheck`: on those two the
nested end is the lower before the re-checks and the usual end after them, the fit then the plain
fit's bit for bit). With the canonical HRF nothing changed (no re-check). **Cost** with the
library: the nested end's re-check -- the 20 HRFs' objectives at its parameters, their stimulus
products shared -- and, where it finds a better HRF, one more refit: on the test bars the model's
fit with the nested start took 214 instead of 192 ms per voxel (+11 %; the plain fit 136 ms), the
nested end refitted in 3 of 40 voxels.

**A local optimum, fixed** (`test_a_local_optimum_fixed`): divNorm-neural with the library
(levenberg-marquardt, quick prefit; bars in eight directions, 33 x 33 pixels of 0.625 deg, 108
frames) on a noisy Gaussian voxel (x -2.5, y 2.5, SD 1 deg, library HRF 3, noise 0.9 times the
signal's SD, seed 12): the Gaussian's r2 0.569, the usual start's end 0.541 (the same with the lean
objective off: a basin, not rounding), the plain fit after the library's re-check 0.549; from the
nested start 0.570, kept. In a scratch search on the same stimulus (300 Gaussian truths, centres
within +-7 deg, SD 0.6-3 deg, random library HRF, noise 0.6-1.5 times the signal's SD,
levenberg-marquardt, quick prefit) divNorm-neural's usual end lay more than 0.005 below the
Gaussian's r2 in 19 of 300 voxels with the library and 4 of 300 with the canonical HRF; with the
nested start none, every kept fit at the Gaussian's r2 or above.

**The driver** (pRF.m's run): per scan, where the setting is on and the scan's model contains
the Gaussian in the voxels' calls (`fit.nested_start_applies`), the circular Gaussian's own first
call after the model's -- a normal pRFFit of rfType 'gaussian' with the run's settings
(`fit.nested_fit_type_params(fit_params, model)`: algorithm, hrfType, quickPrefit, the model's
HRF, filtering and stimulus settings, verbose off, nestedGaussian) and `fit.nested_params_info`;
its prefit (with the library the joint one) --, then each voxel's Gaussian fit and the model's fit
with it (`pool.fit_task`: the Gaussian's call quiet, its warnings relayed only where the
model's call for the voxel does not give the same text -- percentTSeries' negative-mean warning,
the scan-length one --, so that a voxel's warnings are those without the nested start; the scan's
messages then show the scan-length warning once per scan, `_ScanMessages`, as before. Before
2026-12-04's review fixes a voxel's percentTSeries warning came twice, and this text claimed a
de-duplication per text that only the scan-length warning had). The worker processes get the
Gaussian's fitTypeParams, prefit, paramsInfo and concatInfo in their static data (its prefit as
one more memory-mapped .npy, `nestedPrefitModelResponse.npy`); each voxel's result then has its
hrfIndex (NaN with the canonical HRF) seventh and its nestedStartWon eighth. Each scan's d gets
`nestedStartWon` (`driver.NESTED_WON_FIELD`: 1 x voxels in d.params' order, 1 / 0 / NaN, after
canonicalModel and the library's fields). A run that uses it says once, at the end of prepare
(mlr.warn, before the model notes: `driver.NESTED_START_NOTE`): "(pRF) Nested start
(nestedStart 'auto': on for rfType 'divNorm-neural' with levenberg-marquardt): every voxel is
also fitted from its circular Gaussian fit -- the model at surround gain 0, where its time course
is the Gaussian's -- and the better of the two ends is kept (d.nestedStartWon: 1 that end, 0 the
usual start's), so that no fit ends below the Gaussian it contains (fits of such models can stop
in local optima there). Cost: per voxel a Gaussian fit and a second fit of the model (roughly
twice the time), with the GLMsingle library also the 20 HRFs re-checked at the nested end (and
its refit where another HRF is better), per scan the Gaussian's own prefit, 0.76 GB (scan 1: 7623
grid points x 20 HRFs x 1244 frames, float32), held in this process while the scan is fitted and
written once more to the worker processes' temporary folder" (the numbers the run's: the largest
scan's; the library's clause only with the library, `driver.NESTED_LIBRARY_COST`; the last clause,
`driver.NESTED_POOL_TEXT`, only where worker processes fit -- more than one worker and more than
one task of four voxels in a scan's first block: one worker fits in this process and writes no
folder, which the note claimed before 2026-12-04's review fixes; "nestedStart 'on'", or for a
continued run that follows its analysis "as the analysis this run continues was fitted", in place
of 'auto''s reason). With 'on' where a scan's model does not contain the Gaussian ('gaussian'
itself, junk frames with matlab=True) or for a prefit-only run, it says why the nested start is
not used; with
plain nelder-mead the note or the warning of "Nelder-mead and the bound" above. 'auto' with
MATLAB's models says nothing new.
**Memory**: the Gaussian's prefit is as large as a 'gaussian' run's -- 76 MB canonical (float64),
0.76 GB with the library (float32) at the user's 1,244 frames and the full prefit --, held in the
GUI process beside the model's while the scan is fitted (with the library a peak of roughly 2 x
0.76 GB of prefits there), and -- where worker processes fit -- a second .npy of that size in the
pool's temporary folder ($TMPDIR); the workers map it (shared pages). Both prefits are let go
once the scan is fitted: `FitPool.close` drops the pool's static data (``pool.static`` None) and
compute_prf its own references (the first calls, the static dict, the stimulus operator). Before
2026-12-04's review fixes the closed pool kept its static data until the next scan's pool replaced
it, and compute_prf's references lived on too, so that a multi-scan library run held the last
scan's two prefits while computing the next scan's -- about 4 x 0.76 GB at once. (Every user of
``pool.static`` uses it while the pool is open: collect's one-worker path, and -- as it was
then -- notes/08's model-recovery simulation, which submitted to ``pool.executor`` inside the
pool's ``with`` under ``pool._spawning()`` and whose workers read driver._WORKER, their own copy.) **Time**: on the
mini session's three voxels (quick prefit) divNorm-neural's runs took 1.3-2.7 times as long as
before the option (the Gaussian's prefit included); per voxel a Gaussian fit (cheap) and a second
fit of the model, with the library also the nested end's re-check (above: +11 % on the test bars).

**Continue and saveAnalysis' Merge** (one analysis holds, per scan, the fits of one fitting
procedure). A continued run (`params.mergeAnalysis`) whose scan the analysis holds fits of made
otherwise -- with the nested start (its d has nestedStartWon: `merge.nested_start_used`) or
without -- **follows the analysis** where its params have no nestedStart of their own (MATLAB's
analyses, the port's from before the option, a script's: "(pRF) Continuing analysis 'pRF': the
voxels of its scan 1 were fitted with the nested start, so the new voxels are fitted with it too
(these settings have no nestedStart of their own)") and **is refused** where they have one
("(pRF) Analysis 'pRF' cannot be continued with these settings: the voxels of its scan 1 were
fitted with the nested start and these settings fit without it (nestedStart 'off') -- one
analysis holds the fits of one fitting procedure. Nothing was computed."), as is an analysis
whose view and file disagree (`signature.Continuation.nested`: "(pRF) Analysis 'pRF' cannot be
continued: its file ... holds fits of scan 1 made with the nested start, the analysis in the view
holds fits made without it -- ... Nothing was computed. (Save the view's analysis under another
name ...)"; `test_continue_prefit_only_and_disagreeing_analyses`). pRFGUI's 'Continue existing
analysis?' continues with the analysis' own params, which hold the setting its fits were made
with, or none: it never meets the refusal -- but for an analysis fitted with the nested start
under 'auto' with plain nelder-mead before 2026-12-04's review fixes, whose own 'auto' now leaves
it off (refused, saying so). **A prefit-only run** has no nonlinear fit, so the nested start never
applies to it: its scans are never marked nested (`prepare_prf`: no comparison with the analysis,
``nested and not prefitOnly``), it claims nothing (with 'on' it says that a prefit-only run does
not use it), and pRFMergeParams joins its fits with either kind (`merge.check_models` skips the
comparison where the new analysis' params have prefitOnly on; the merged d.nestedStartWon NaN for
its voxels). Before 2026-12-04's review fixes such a continuation of an analysis fitted with the
nested start was marked nested -- the note claimed the nested start, the compute skipped it --
and saveAnalysis' Merge then refused it (NestedStartMismatch). The reverse cannot be told apart: a
file's d of prefit-only fits looks like one of fits without the nested start, so nonlinear nested
fits are refused there (by Continue and Merge alike). pRFMergeParams refuses to join, for a scan
both hold nonlinear fits of, fits with and without it (`merge.NestedStartMismatch`, a
ModelMismatch, reported by saveAnalysis' Merge as its other refusals: "(pRFMergeParams) Not
merged: for scan 1 the analysis in the file holds fits made with the nested start (nestedStart),
this analysis fits made without it -- ... The file is unchanged; ...") and joins
d.nestedStartWon as d.params (the new voxels, then the file's voxels the new run did not compute).

**crossval.py**: a plan whose fitTypeParams turn the option on (as the driver reads them; the
model containing the Gaussian in the concatenation) has `plan.gaussian`, a plan of rfType
'gaussian' with the same folds (fit.nested_fit_type_params -- the model's HRF --,
fit.nested_params_info); each fold's `prepare()` makes its training first call too (its prefit:
`memory()`'s 'nestedBytes', counted in `memory_report()`), `fit(series)` fits the voxel's Gaussian
on the training runs first (`gaussian_fit`) and the model from both starts (its result has
'nestedStartWon' and 'gaussian'), `static()` carries the Gaussian to the FitPool's workers,
`release()` frees both. Two models on the same voxels share one Gaussian per fold:
`prepare_cv(..., gaussian=other_plan.gaussian)`, checked to fit the Gaussian this plan's own would
(`crossval._check_gaussian_plan`: the same folds, frames, frame period, constraints on x, y and the
width -- an elliptical plan needs its one-pixel floor --, algorithm, prefit grid, prefitOnly,
hrfType, HRF parameters as `nested_fit_type_params` gives them for this plan's model,
applyFiltering, MATLAB mode, precision and lean objective, and with a positive width floor
``nestedGaussian``; else ValueError naming the difference -- before 2026-12-04's review fixes only
folds, frames, algorithm, prefit grid and hrfType were compared). In this process, with the
Gaussian's fold fit given to both (`fold.fit(series, nested=g)`), its prefit is computed and its
fit made once per fold; through `fold.static()` in a FitPool (analysis/prf/pool.py) the prefit is still
computed once per fold, but each model's workers fit every voxel's Gaussian again (the same pRFFit
call, the same numbers: `test_crossval_pool_path`) -- crossval.cross_validate gives the
workers the Gaussian's fold fits with the tasks instead. (Before 2026-12-04's review fixes this
text said "once per fold" for both.) `fit_results` passes each voxel's nestedStartWon on as a
fourth value, which `fold.evaluate(series, *one)` keeps in the fold's result ('nestedStartWon')
and `combine_folds` in its folds; `fold.voxel` likewise (before, fit_results dropped it). No
leakage: the Gaussian's fold fit sees the training runs only (a held-out run's data changed: the
same Gaussian and model fits, bit for bit), and a fold refuses a Gaussian fit made on other runs.
`fold.fit(series, nested=False)` fits without it; a plan whose option is off fits as before.

**What stays bit for bit** (2026-12-04, against the source before this option, the main
session's copy): a driver-level differential check (a scratch script, the old and the new source
each in its own process on copies of the mini session: `driver.pRF` for every MATLAB rfType and
'gaussian-elliptical' x both hrfTypes x the three algorithms -- 45 runs, gaussian-hdr with the
canonical HRF only, 3 voxels each, the quick prefit, the params from each source's own pRFGUI
defaults ('auto'), one worker, two for nelder-mead-bnd) gave the same d (every field, the
stimulus images included), overlays (data, params, settings) and messages -- 108.5 million
values bit for bit; the analyses' params differ only by pRFFit's new field nestedStart 'auto'
(the dialog's row). 'divNorm-neural' changed as intended: d.nestedStartWon and the note; with
levenberg-marquardt the nested start's end was kept in 1 of 3 voxels with each HRF type (r2
+0.0007 canonical, +0.0004 library), with nelder-mead and nelder-mead-bnd in none (r2
unchanged); every voxel's r2 at least 0.0095 above the 'gaussian' run's. Changed expectations of
existing tests: tests/test_prf_divnorm_neural.py (test_messages, test_analysis_and_prf_plot: the
nested start's note first for a fitting divNorm-neural run), tests/test_prf_reference.py and
tests/test_prf_hrflibrary_app.py (the port-only fit rows: nestedStart too).

**The review fixes (2026-12-04, later)**: an independent review of 'divNorm-neural' and the nested
start, and the simulation's finding on the order of the comparison, changed what the sections
above now say: 'auto' off with plain nelder-mead and the warning for 'on' ("Nelder-mead and the
bound"), each end re-checked before the comparison, the Gaussian with the model's HRF and its
start off the elliptical's floor ("The Gaussian"), the clipping flag only where the time course
changes, the Gaussian's warnings once per voxel, the note's temporary folder only with worker
processes and its library clause, the prefits let go after each scan ("Memory"), prefit-only
continuations, crossval's shared-plan check, worker-pool wording and nestedStartWon through
fit_results, and the poles' warning's wording (the 'divNorm-neural' subsection). What stays bit
for bit, checked against the source before these fixes: a driver-level differential check (a
scratch script, the old and the new source each in its own process, each run on its own copy of
the mini session: `driver.pRF` for MATLAB's seven rfTypes and 'gaussian-elliptical' x both
hrfTypes x the three algorithms -- 45 runs, gaussian-hdr with the canonical HRF only; 3 voxels
with one worker for nelder-mead and levenberg-marquardt, 5 voxels with two worker processes for
nelder-mead-bnd; the quick prefit; params from each source's own pRFGUI defaults, nestedStart
'auto'; saved into the copy) gave the same d (every field, the stimulus images included), the
analysis' overlays (data, params, settings) and params, and the same messages -- 160.7 million
values bit for bit -- but for the one intended difference: the poles' warning's new text in the
three runs of 'divNorm' with the library. 'divNorm-neural' changes as described (with
levenberg-marquardt and nelder-mead-bnd and the library the re-check of each end; with plain
nelder-mead no nested start under 'auto'), and so does 'on' for MATLAB's models (the re-check
order with the library, the elliptical's Gaussian start, the clipping flag). Changed expectations
of existing tests: tests/test_prf_divnorm_neural.py (test_messages: with plain nelder-mead 'auto''s
note instead of the nested start's, the note naming the algorithm, the poles' warning's text for
'divNorm' and for MATLAB's 'gaussian-DoG-CSS'; test_prf_gui_lists_the_rftype: the help's new
words; the prefix NESTED_AUTO_NOTE) and tests/test_prf_hrflibrary_app.py (test_the_save_note: the
poles' warning naming what is fitted). New tests (tests/test_prf_nested_start.py):
test_nelder_mead_from_the_nested_point, test_the_ends_compared_after_the_recheck,
test_the_gaussian_takes_the_model_hrf, test_elliptical_gaussian_start_off_the_floor,
test_driver_messages, test_elliptical_auto_equals_off,
test_continue_prefit_only_and_disagreeing_analyses, test_crossval_pool_path,
test_check_gaussian_plan_refusals; extended: test_a_local_optimum_fixed, KEPT_CASES (plain
nelder-mead for divNorm-neural), test_nested_parts_and_clipping (the flag), test_setting_and_auto,
test_gui_row, test_driver, test_fit_pool_gives_the_in_process_numbers (fit_results' fourth value,
the Gaussian's warnings once), test_continue_and_merge, test_merge_unit.
