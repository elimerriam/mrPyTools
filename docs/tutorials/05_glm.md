# Tutorial 5: GLM analysis

Tutorial [4](04_event_related.md) estimated the response to each condition frame by frame, without
assuming its shape. It did so with a *general linear model* (GLM): the voxel's time series is
described as a weighted sum of model time courses -- there one per condition and frame after the
event, 17 per condition -- whose weights are fitted by least squares. The GLM of this tutorial
assumes the shape of the response instead -- a *hemodynamic response function* (HRF) -- and
estimates only how large it is in each condition: one number per condition instead of 17. Its
estimates are less noisy, and they are the starting point of statistical tests: whether a
condition evokes a response, whether conditions differ, with corrections for the many voxels
tested. This tutorial runs the GLM analysis of mrTools' GLM_v2 plugin, **Analysis > GLM analysis
(v2)**, on the session of tutorial 4. Allow about an hour for the core steps; the computing
itself takes seconds to a few minutes.

You will:

1. set up the analysis: the HRF and one *explanatory variable* (EV) per condition,
2. define contrasts with T-tests, an F-test, and the corrections for multiple comparisons,
3. run it, and read its overlays and their thresholds,
4. compare the uncorrected and the corrected statistics,
5. look at the estimates of a voxel and of an ROI with glmPlot, and at the model's fit, and
6. run the analysis and read its results in a Python script.

These six steps make a complete analysis, and you can stop after them. The sections that follow
go further: other HRF models (the HRF with its derivative, deconvolution, a boxcar), analyses and
tests of regions of interest (ROIs), and the other tools that come with the GLM. At the end, what
to do when something goes wrong.

The example is the made-up session of tutorial 4, `~/data/s012320261211`: a contrast experiment
(gratings of 25, 50 or 100 % contrast in two orientations, each shown for 1.5 s, a new one every
4.5 to 7.5 s), its four runs concatenated into one scan of 480 frames (TR 1.5 s) in the group
Concatenation, the stimfiles linked, and tutorial 4's analysis erAnal. Two regions of the example
respond: the ROI `visual` of tutorial 4, whose responses grow with contrast, and a second region
beside it, which this tutorial calls `late`: its responses are the same for every contrast and
peak 1.5 s later. Use your own session and names.

The numbers this tutorial shows, like tutorial 4's, were computed by the test suite
(tests/test_tutorials.py) on a small stand-in of the example: 24 × 24 × 10 voxels of 3 mm, 5760
voxels in all where the example has 104 × 104 × 72, with made-up responses and mild noise that is
independent from voxel to voxel and from frame to frame. Voxel coordinates, such as voxel
(12,12,5) in `visual`, are the stand-in's. Unlike tutorial 4's, this stand-in's runs were
concatenated from group Raw, without motion compensation: its head does not move, and motion
compensation would have added an artefact of its own to the counts of step 4 (the end of step 4
says which).

> **If you know MATLAB mrTools:** this is the GLM_v2 plugin's `glmAnalysis`, with
> `glmAnalysisGUI`'s dialogs, its interrogator `glmPlot` and the plugin's other interrogators.
> mrPyTools has both GLM items: **Analysis > GLM Analysis** is mrLoadRet's older `eventRelatedGlm`
> (interrogator glmContrastPlot), **Analysis > GLM analysis (v2)** is GLM_v2's (MATLAB with the
> plugin shows only the latter). By default mrPyTools fixes five things in GLM_v2's statistics,
> each changing numbers you read: the degrees of freedom of a concatenation, the 'T' of 'Or'
> tests, the 'Multiple-stage Step-up' FDR overlay, events near a run's end spilling into the next
> run, and the model's linear trend; the steps below say where each matters.
> `glm_analysis(v, params, matlab=True)` computes MATLAB's numbers instead, and the analysis
> records which it holds (`params.mrpytoolsStatistics`, 'corrected' or 'matlab'). Not ported:
> correlated-noise correction (covCorrection), spatial smoothing, the saturation correction,
> bootstrap and permutation tests, TFCE and the HRF model hrfFslFlobs: choosing one in a dialog
> says that it is not ported yet and shows the dialog again. docs/differences.md lists every
> difference in its GLM_v2 sections.

## What the analysis does

**The model.** For every voxel the GLM describes the time series, in percent signal change, as a
sum: for each EV, the response the HRF predicts for its events (each event convolved with the HRF)
times a number, the EV's *estimate* (or *beta*), plus noise. The predicted responses are the
columns of the *design matrix*. They go through the same processing as the data -- each run's
linear trend and slow drifts removed, as the concatenation did -- and all the estimates are fitted
at once by least squares, so that overlapping responses are accounted for. Here each condition is
an EV, so each voxel gets three estimates.

**The HRF.** The default, hrfDoubleGamma, is the difference of two gamma functions: the response
starts about a second after the event, peaks at 5 s, falls below zero after 12 s (the undershoot,
deepest at about 16 s) and is back near zero after 30 s. Its values at the frames are scaled to add
up to 1, so an estimate is the sum, over the frames, of the response it stands for; the response's
peak is the estimate times the HRF's maximum, about a third of it (0.316 at a TR of 1.5 s).
glmPlot (step 5) draws the responses themselves. Because the sum runs over the frames, the same
response gives a different estimate at another TR (the HRF's maximum is 0.21 at a TR of 1 s, 0.42
at 2 s): to compare sessions with different TRs, compare peaks, the estimate times the HRF's
maximum, which the analysis keeps as `params.hrfParams.maxModelHrf`.

**A shape assumed, or not.** Deconvolution (tutorial 4) assumes no shape but pays with many
unknowns, each estimated with its own noise. The GLM's few estimates are less noisy -- in the
example the noise of a voxel's response is a quarter smaller at its peak, and two and a half to
three times smaller in its sum over the frames --, but they are right only as far as the shape
is: a response that comes later than the HRF, or has another shape, is fitted poorly and its size
misjudged. "HRF models", below, shows by how much, and the models that relax the assumption.

**Contrasts and T-tests.** A contrast is a weighted sum of the estimates: the weights `0 0 1` give
the response to 100 % contrast, `-1 0 1` the response to 100 % minus the response to 25 %. Its *T*
is its value divided by its standard error, and its *p value* is the probability of a T at least
as far from zero if the true value were 0: two-sided (a difference in either direction) unless you
ask for one side.

**F-tests.** An F-test tests several contrasts at once, the rows of a *restriction matrix*; its
null hypothesis is that all of them are zero. With the rows `1 -1 0` and `1 1 -2` it asks whether
the three conditions' responses differ at all, in any pattern; with `1 0 0`, `0 1 0` and `0 0 1`,
whether any condition evokes a response (a matrix with as many rows as EVs, which only a script can
give: step 6). Its p value comes from the F distribution, with as many degrees of freedom in its
numerator as the matrix has rows; the rows must be independent (none a combination of the others).

**Degrees of freedom.** A T or an F needs the number of independent pieces of information left in
the residuals, their *degrees of freedom*. The example's 480 frames do not hold 480: the
concatenation removed each run's linear trend, its mean and its slow drifts, which takes about 6.7
per run (27 in all), and the three estimates take 3 more. mrPyTools computes the statistics for
noise that was independent from frame to frame before that processing: it divides the residuals'
sum of squares by their effective number of degrees of freedom, 450.3 here, to estimate the
noise's variance, and takes the p values from the T or F distribution with 453.3 (Satterthwaite's
approximation, a little above 450 because the high-pass filter weakens some slow frequencies only
partly). A model ignoring the processing would count 476 (480 - 3 - 1).

**Many voxels.** A p value below 0.05 happens by chance in 5 % of the voxels that do not respond.
The stand-in has 5760 voxels, 5520 of which respond to nothing, so a threshold of 0.05 also shows
about 276 of those. Two corrections adjust the p values for the number of tests: a voxel passes a
correction at 0.05 when its *adjusted* p is below 0.05. *FDR* (false discovery rate): of the
voxels shown at an adjusted 0.05, at most 5 % are, on average, voxels without a response. *FWE*
(family-wise error): the chance of showing even one voxel without a response, anywhere, is at most
5 %. These guarantees hold exactly for the plain methods (Bonferroni's and Holm's FWE whatever the
dependence between voxels, Benjamini and Hochberg's FDR when the voxels' noise is independent or
positively correlated); the adaptive methods that the dialogs choose by default first estimate how
many voxels respond to nothing, and keep the rates only approximately. FWE is stricter; FDR keeps
more of the responding voxels when many respond. Both count every voxel analysed as a test, also
those outside the brain.

**What the statistics assume.** Noise that is independent from frame to frame (before the
processing), of the same size throughout. Real fMRI noise is correlated over neighbouring frames:
the standard errors then come out too small, and the p values with them, so a single subject's p
values overstate the evidence, more so for slow designs. GLM_v2's correction for correlated noise
(covCorrection) is not ported yet. Trust effects that hold across runs and subjects, and clusters
of voxels more than single ones.

## Before you start

You need the session as tutorial 4 left it: the Concatenation scan with the runs' stimfiles linked
(its step 1), the ROI `visual` in the session's `ROIs` folder (its step 5), and a base anatomy to
show the overlays on (its step 4). Open the session:

```sh
mrpytools gui ~/data/s012320261211
```

and choose the **Concatenation** group. If the window does not show the ROI `visual`, load it
with **File > ROI > Load**.

## Step 1: set up the analysis

Choose **Analysis > GLM analysis (v2)**. Its dialogs come in this order: "GLM parameters", the
HRF's own dialog, a list of the group's scans, "Select scans to analyse" (only for a group of
several scans), "Set Scan Parameters" for each scan, "Set design parameters", then "Statistics Menu
(Contrasts, parametricT-tests and F-tests)" and, when you ask for it there, "Advanced Statistics
Menu" (step 2). Cancel in a dialog goes back to the dialog before it; the window's close button
abandons the analysis. Hovering over a field shows its help. Return clicks OK: to go from one
field to the next, use Tab or the mouse.

### The first dialog: "GLM parameters"

| field | meaning |
|---|---|
| groupName | the group to analyse: Concatenation |
| saveName | the analysis' name, GLM, also the name of its file (step 2): a letter, then letters, digits or underscores |
| hrfModel | the HRF: hrfDoubleGamma ("HRF models", below, has the others; hrfFslFlobs is not ported) |
| analysisVolume | which voxels: Whole volume; only those of the loaded or the visible ROIs ("ROIs", below); or a box of voxels, given in the scan's dialog |
| spatialSmoothing | not ported: leave 0 |
| smoothingPlane | (with spatial smoothing) |
| covCorrection | correction for noise correlated over time: not ported, leave it unticked |
| covEstimationAreaSize | (with covCorrection) |
| covEstimationPlane | (with covCorrection) |
| covEstimationBrainMask | (with covCorrection) |

Click **OK**.

### The HRF's dialog: "Set model HRF parameters"

| field | meaning |
|---|---|
| description | a name for the model |
| x | the shape of the positive gamma function: the response peaks x - 1 seconds after the event (6: at 5 s) |
| y | the shape of the negative gamma function, the undershoot's: it peaks y - 1 seconds after the event (16: at 15 s; the HRF, the difference of the two, is deepest a little later, at about 16 s) |
| z | the negative gamma function is divided by z (6): the larger z, the shallower the undershoot |
| includeDerivative | add the HRF's derivative as a second component of each EV ("HRF models", below) |
| displayHRF | the button **Display HRF** draws the HRF at the frame times, in a window of its own |

Keep the defaults and click **OK**.

### The scan's dialog: "Set Scan Parameters"

| field | meaning |
|---|---|
| scan | which scan these settings are for (not editable) |
| description | the analysis' description |
| preprocess | leave it empty (it corrects the events: `stimvolShift=n` shifts them by n frames; MATLAB functions named there cannot run in mrPyTools) |
| subsetBox | the voxels analysed, as `[x1 x2;y1 y2;z1 z2]`: the whole scan; editable only with analysisVolume 'Subset box' |
| segmentNum | (when the trials have several segments) the segment whose start is the event: 1 |
| varname | the stimulus variable whose values are the conditions: `contrast`, as in tutorial 4 |
| highpassDesign | (for a concatenation) put the model through the concatenation's processing: keep it ticked |

As in tutorial 4, taskNum and phaseNum appear for programs that ran several tasks or phases; a
concatenation that projected out a mean time series adds projectOutGlobalComponent (keep it
ticked), and with several scans sameForNextScans gives the next ones the same settings. varname
starts with the first variable in alphabetical order: check it. Click **OK**.

> **If you know MATLAB mrTools:** with highpassDesign mrPyTools also removes from the model the
> linear trend that concatTSeries removed from each run of the data (MATLAB filters the model
> without it, which biases the estimates by a few percent: tutorial 4, step 3); the row's help says
> so. `matlab=True` gives MATLAB's model.

### The design: "Set design parameters"

The terminal says "Getting number of conditions from scan 1", then for each run how many trials of
each condition its stimfile holds, and "3 conditions found".

| field | meaning |
|---|---|
| numberEVs | how many EVs the model has: one per condition (3) by default |
| EVnames | their names: contrast=25, contrast=50, contrast=100 |
| contrast_eq_25 | how much this condition contributes to each EV, a number per EV: `1 0 0`, its own EV |
| contrast_eq_50 | `0 1 0` |
| contrast_eq_100 | `0 0 1` |
| stimDurationMode | how long each event lasts in the model: Event-related (one frame), Block (until the next event) or Set value |
| stimDuration | (Set value) the events' duration in seconds, rounded to whole frames |
| acquisitionDelay | when, in each frame, the signal is taken to be measured: half the TR (0.75 s); after slice-time correction, the reference slice's time |
| showDesign | the button **Show Design** draws the design (below) |
| numberContrasts | how many contrasts the next dialog has: 3, one per EV. Make it 4 |
| numberFtests | how many F-tests: 0. Make it 1 |
| outputEstimatesAsOverlays | each EV's estimate as an overlay of its own (the contrasts of single EVs give the same overlays) |

The rows named after the conditions (`=` is written `_eq_` there) say how the conditions make the
EVs. By default each condition is an EV. With numberEVs 1 and every row `1`, all the gratings
would make one EV, their average response; a row of zeros leaves its condition out of the model
(its responses then count as noise), and an EV that no condition feeds is removed. After changing
numberEVs, click OK: the dialog comes back with that many columns.

The example's events last one frame, so stimDurationMode stays Event-related. For your own data:
Event-related for events of one frame or less; Set value, with stimDuration their duration in
seconds, for longer events; Block for a block design whose stimfile marks the start of every
block: each event then lasts until the next event of any condition, so the rest blocks need
events of their own too, the last one included, and a row of zeros for the rest condition leaves
it out of the model.

**Show Design** opens two windows. "plotExperimentalDesign" draws, for each scan, every EV's events
over time as coloured boxes, with the run transitions as dotted lines; "plotDesignMatrix" draws the
design matrix as an image, a row per frame and a column per EV (labelled 'contrast=25 - Component
1' and so on), with the run transitions as dashed red lines. Check that the events are where you
expect them.

Set numberContrasts to 4 and numberFtests to 1, and click **OK**.

> **If you know MATLAB mrTools:** with events longer than a frame (stimDurationMode 'Set value'),
> MATLAB's stimCell2Mat lets an event near the end of a run spill into the next run's first frames;
> mrPyTools keeps each event in its own run (`matlab=True`: MATLAB's design).

## Step 2: contrasts, tests and corrections

### The tests: "Statistics Menu (Contrasts, parametricT-tests and F-tests)"

| field | meaning |
|---|---|
| EVnames | the EVs, in the order of the matrices' columns (not editable) |
| contrasts | a row per contrast, a column per EV: rows 1 to 3 are each EV alone. Type `-1 0 1` into row 4 |
| tTestSide | Both (two-sided), Right (only a positive value counts) or Left (only a negative one) |
| fTest_1 | the F-test's name: type `contrast effect` |
| restriction_1 | its restriction matrix, a row per contrast: type `1 -1 0` into row 1 and `1 1 -2` into row 2 |
| fdrAdjustment | FDR-adjusted p values as overlays (ticked) |
| fweAdjustment | FWE-adjusted p values as overlays: tick it |
| alphaContrastOverlay | which p decides where the contrast overlays show their values: FDR, so only the voxels whose FDR-adjusted p passes the threshold |
| statisticalThreshold | the p value at which the statistic overlays start out thresholded, 0.05; it can be changed afterwards (step 3) |
| showAdvancedStatisticMenu | the corrections' methods and the kind of statistic overlays: tick it |

The terminal says "(getGlmTestParamsGUI) Contrasts are not pairwise orthogonal.": for T-tests that
is information only (contrast 4 shares EVs with contrasts 1 and 3). The rows of a restriction
matrix, however, must be pairwise orthogonal -- for each pair of rows, the products of their
numbers add up to zero --, or the dialog comes back after "(getGlmTestParamsGUI) Contrasts for
restriction matrix 1 are not pairwise orthogonal.". That costs nothing: an F-test depends only on
what its rows can express together, so `1 -1 0` and `1 1 -2` test exactly what `1 -1 0` and
`0 1 -1` would. The dialog's restriction matrix has one row fewer than there are EVs, so an F-test
of all three EVs cannot be typed here (step 6 makes one in a script); a row of zeros is left out.

The contrasts are named after their EVs: a contrast of one EV by its name ('contrast=100'), one of
two EVs with opposite weights 'contrast=25 VS contrast=100' -- a name that does not say the
direction: row 4's value is the 100 % response minus the 25 % response, and `1 0 -1` would have
the same name and the opposite sign.

### The corrections: "Advanced Statistics Menu"

| field | meaning |
|---|---|
| covCorrection | not ported: leave it unticked |
| covCorrectionMethod | (with covCorrection) |
| outputStatistic | the T and F values as overlays too: tick it |
| testOutput | what the statistic overlays hold: P value, Z value or -log10(P) value (step 3) |
| parametricTests | the T- and F-tests: keep it ticked |
| fweAdjustment | as in the statistics menu |
| fweMethod | Adaptive Step-down: Holm's procedure, with an estimate of the number of voxels that do not respond |
| fdrAdjustment | as in the statistics menu |
| fdrAssumption | Independence/Positive dependence; None (Benjamini and Yekutieli's correction) holds for any dependence between voxels, and is more conservative |
| fdrMethod | Adaptive Step-up: Benjamini and Hochberg's procedure, with the same estimate |
| trueNullsEstimationMethod | how the adaptive methods estimate the number of voxels that do not respond: Least Squares |
| trueNullsEstimationThreshold | the p value cut-off of the estimate 'Raw P-values Cut-off', and the level of the first stage of the FDR method 'Two-stage Step-up' |
| bootstrapTests | not ported |
| permutationTests | not ported |
| nResamples | (for the tests not ported) |
| bootstrapIntervals | not ported |
| alphaConfidenceIntervals | (with bootstrapIntervals) |
| bootstrapFweAdjustment | not ported |
| permutationFweAdjustment | not ported |
| resampleFweMethod | (for the adjustments not ported) |
| noDoubleBootstrap | (for the tests not ported) |
| TFCE | not ported (greyed out without FSL) |

Tick outputStatistic, keep the rest and click **OK**. The analysis runs in the background with a
progress bar. When it is done the Analysis popup shows **GLM**, saved in
`Concatenation/glmAnalStats/GLM.mat` (the folder `glmAnalStats` holds analyses with tests,
`glmAnal` those without, `deconvAnal` deconvolutions); the window shows it again when the session
next opens.

> **If you know MATLAB mrTools:** the adjusted p of every method but 'Two-stage Step-up',
> thresholded at q, gives that method's findings at level q ('Two-stage Step-up' runs its first
> stage at trueNullsEstimationThreshold whatever q). MATLAB's 'Multiple-stage Step-up' overlay is
> not an adjusted p -- it holds the raw p of the voxels the procedure finds at
> trueNullsEstimationThreshold and 1 elsewhere --, so thresholding it at another level gives wrong
> answers; mrPyTools computes the adjusted p (`matlab=True`: MATLAB's).

## Step 3: the overlays and their thresholds

The overlay popup lists 25 overlays:

| overlays | what they hold |
|---|---|
| r2 | the fraction of the time series' variance the model accounts for |
| contrast=25, contrast=50, contrast=100, contrast=25 VS contrast=100 | the contrasts' values |
| T (contrast=25) to T (contrast=25 VS contrast=100) | their T values |
| F (contrast effect) | the F-test's F |
| P [T (contrast=25)] to P [F (contrast effect)] | the five tests' p values |
| FDR-adjusted P [T (contrast=25)] to FDR-adjusted P [F (contrast effect)] | the same, FDR-adjusted |
| FWE-adjusted P [T (contrast=25)] to FWE-adjusted P [F (contrast effect)] | the same, FWE-adjusted |

**r2.** Without a response r2 is about 0.006 on average (about the number of estimates, 3, over
the degrees of freedom, 453), so the GLM's r2 cannot be compared with the deconvolution's of
tutorial 4 (about 0.11 without a response, with 51 estimates). In `visual` it is about 0.33, in
`late` only 0.09: the HRF fits the late responses poorly ("HRF models", below).

**The contrast values** are in the estimates' units (the sum of the response over its frames, see
"What the analysis does"), coloured from blue (negative) to red (positive), and shown only where
the FDR-adjusted p passes the threshold (alphaContrastOverlay). The overlay contrast=100 is about
6.2 in `visual`: a peak of 6.2 x 0.316 = 2 %. In `late` it is about 2.6.

**The p overlays** are coloured from white (the smallest p) through yellow and red, and show the
voxels whose p lies between the overlay's **Min** and **Max**, at first 0 and 0.05. To see only
stronger evidence, type 0.001 into Max (below **Clipping overlays**) and press Return. The colours
stay those of p from 0 to 0.05, so every voxel then shown is white. A Z overlay (testOutput 'Z
value') holds norminv(1 - p) of the same p -- for a two-sided test 1.64 at p = 0.05, not the 1.96
of a two-sided Z --, never negative (0 for p above 0.5) and without the contrast's sign; its
thresholds start at 1.64 (p = 0.05). A -log10(P) overlay holds -log10 p, 1.30 for p = 0.05. Both
are capped where p reaches its smallest value, 1e-16 (Z 8.21, -log10(P) 16).

**The T and F overlays** hold the statistics themselves. For a two-sided test a T overlay holds
the absolute value of T: the contrast overlay has the sign.

> **If you know MATLAB mrTools:** MATLAB tests a concatenation with n - p - 1 = 476 degrees of
> freedom and divides the residuals' sum of squares by that number, which makes its estimate of
> the noise's variance 5 % too small here; it also takes the estimates' variance as if the
> processed noise were independent, 3 to 7 % too large here. For this design the two nearly cancel
> (its T values differ from mrPyTools' by about 1 %), but not in general: on a 7T session's design
> its T-tests passed 5.2 to 5.4 % of the voxels without a response at p < 0.05, and a
> deconvolution's F-tests 6.8 to 8.8 % (docs/differences.md). mrPyTools models the processing: the
> residuals' sum of squares divided by their effective number of degrees of freedom, the
> estimates' variance through the processing, and Satterthwaite's degrees of freedom for the p
> values.

## Step 4: corrections for multiple comparisons

Compare three overlays of the same test, each at 0.05 (type 0.05 into Max again if you changed it
in step 3): P [T (contrast=100)], FDR-adjusted P [T (contrast=100)] and FWE-adjusted P [T
(contrast=100)]. In the stand-in (5760 voxels, its runs not motion-compensated: see the end of
this step):

- **P [T (contrast=100)]** shows both regions and 297 of the 5520 voxels that respond to nothing
  (5.4 %), scattered through the volume, outside the brain too.
- **FDR-adjusted P [T (contrast=100)]** keeps both regions and 16 of those voxels: 6 % of the 256
  voxels it shows, close to the 5 % that FDR allows on average.
- **FWE-adjusted P [T (contrast=100)]** keeps none of them, all of `visual`, and 85 of `late`'s 96
  voxels, whose responses the HRF underestimates.

Which to use depends on the question: FDR to find where the responses are, accepting a few false
voxels; FWE to claim that a particular voxel responds. The adaptive methods estimate how many
voxels respond to nothing and correct for that number instead of all the voxels, which helps when
many respond. Analysing fewer voxels makes FWE less strict (fewer tests); FDR depends instead on
the share of the voxels analysed that respond, so it gets less strict only when the voxels left
include a larger share of responding ones ("ROIs", below).

The F-test, **P [F (contrast effect)]**, answers another question. In `visual`, whose responses
grow with contrast, every voxel passes; in `late`, whose true responses are the same for every
contrast, 9 of the 96 voxels pass uncorrected, false positives (chance alone passes 4 or 5 of them
on average), and none after either correction.

Voxels can also pass for reasons the statistics do not know about. Besides noise correlated over
time ("What the analysis does"), motion compensation can spread a little of strong responses into
other voxels: its estimate of the head's position is pulled a little by the responses themselves,
and resampling each frame with that estimate adds a small change that follows the stimulus
wherever the image has sharp intensity edges, anywhere in the volume (Freire and Mangin,
NeuroImage 2001). The stand-in shows it at its worst, a small head (about 1500 voxels in 10
slices) of which 240 voxels respond strongly: motion-compensated, its voxels without a response
passing p < 0.05 rose from 5 % to 7-10 % (depending on the test), and FDR's share of false voxels
from 2-7 % to 11-24 %; this is why its runs were not motion-compensated here. In a simulated head
of realistic size (64 × 64 × 30 voxels, 600 of them responding by 2 %, noise of about 1 % per
frame) the change was a few percent of the response's size in the 1 % of voxels most affected,
and about a tenth of it at the worst: it matters for strong, extensive activations. Head movement
that follows the task does the same, more strongly. Look for thin rims of opposite signs in the
contrast overlays along the brain's outline, the ventricles and other tissue boundaries, and for
estimated motion that follows the trials (tutorial 2's **Plots > Motion Correction Matrices**).
Motion compensation's robust option reduces the effect (by about half in the simulation), but
does not remove it.

## Step 5: a voxel's and an ROI's estimates (glmPlot)

Tick **Plots > Interrogate Overlay**. A popup, "Interrogator", and a field with the interrogator's
name appear at the bottom of the window; for the GLM's overlays the field says glmPlot. Click a
voxel in `visual`. A graph window, "glmPlot: GLM", opens with a column for the voxel (and one for
the ROI `visual`, described below, when the window shows that ROI):

- **Beta Estimates**: a bar per EV, its estimate, with its standard error as error bars;
- **Contrast Estimates**: a bar per contrast, its value;
- **Scaled HRF % Signal change**: each EV's modelled response, the estimate times the HRF, at the
  frame times (the middle of each frame: 0.75 s, 2.25 s, ...);
- **Scaled Contrast HRF % Signal change**: the same for the contrasts.

The column's title gives the voxel and its r2, e.g. "Voxel (12,12,5)" and "r2=0.312". In the
example the modelled responses of this voxel peak at 1.00, 1.45 and 1.95 % (at 5.25 s), close to
tutorial 4's. Each EV's curve takes the colour that follows its bar's, the next EV's (MATLAB draws
them so), while its markers have the EV's own colour: tell the curves apart by their markers or
the legend. A dialog beside the graph holds the controls: the error bars, the axes' ranges, and
the button "Plot the time series for Voxel (12,12,5)".

**An ROI's column.** If the ROI `late` is not drawn yet, draw it around the second region, as in
tutorial 4, step 5 (**ROI > Create > Polygon**), and save it with **File > ROI > Save selected
ROI(s)**. A click inside an ROI the window shows adds a column with the ROI's average -- so the
first click inside `visual` already gave it one: the mean of the estimates of its voxels whose r2
lies strictly between the r2 overlay's Min and Max, every voxel of the ROI while Min is 0. Choose
the r2 overlay, type 0.05 into Min and click again: the title, "ROI visual (n=144/256)" with
"0.050000<r2<1.000000" below, says that 144 of the ROI's 256 voxels count. `visual`'s responses
peak at 0.97, 1.44 and 1.92 %, `late`'s at 0.87, 0.83 and 0.80 % -- although that region's true
responses reach 1.5 %, 1.5 s later: the HRF does not fit them. Nor do they really decline with
contrast: `late`'s true responses are the same for every contrast, but the HRF's misfit interacts
with each condition's own sequence of events, so that even without noise its estimates would be
2.84, 2.73 and 2.62 (peaks of 0.88, 0.84 and 0.81 %). A wrong HRF can make equal responses look
different.

The ROI's error bars can be of three kinds, chosen in the dialog's 'Error bars (ROI visual)': the
average of the voxels' standard errors (the default); the standard error of the voxels' estimates
across voxels; or the standard error of their mean, as if the voxels' noise were independent.
Neighbouring voxels share much of their noise, so the third is too small and the first an upper
bound; step 6 tests the ROI's mean time series instead. Both ROIs here were drawn on maps of these
same data (tutorial 4's r2 map and this tutorial's): fine for looking at the responses, but
circular for testing them -- their voxels were chosen because they respond in these data, so
tests on them give p values that are too small. As in tutorial 4, voxels chosen by their r2 in the
same data also make the average too large. For statistics, choose the ROIs and their voxels
independently: from the anatomy, a localizer scan or other runs.

**The model and the data.** The button "Plot the time series for Voxel (12,12,5)" opens a window
with the voxel's time series in percent signal change, the model's prediction as a dashed red
line, the run transitions and each EV's events, and below them their spectra. Its dialog has a
checkbox per EV and 'Subtract unchecked EVs from actual timeseries': unchecking an EV takes its
part out of the model -- and, with that box ticked, out of the data -- which shows how well the
checked EVs fit what is left. A model whose peaks come before the data's (in `late`, by 1.5 s),
after them, or that misses them is the sign of a wrong HRF.

If tutorial 4's erAnal is loaded too, each click also says "(glmPlot) Cannot plot old
deconvolution analysis". It is harmless: glmPlot draws a deconvolution beside the GLM's estimates
only when GLM analysis (v2) made it ("HRF models", below). To stop the message, take erAnal out of
the view: choose it in the Analysis popup, then **View > Remove Analysis**.

> **If you know MATLAB mrTools:** glmPlot's third kind of ROI error bars is the standard error of
> the mean of independent voxels, sqrt(mean(se²)/n) for n voxels (MATLAB's lacks the 1/n, which
> makes it as large as one voxel's); the time-series window converts to percent with the analysed
> frames' mean and averages an ROI's voxels as the model does; its spectra are at the right
> frequencies; and the EVs have their checkboxes (MATLAB R2014b and later draws none). The curves
> keep MATLAB's colours, each one colour after its bars' (as R2020a and later draw them).

## Step 6: the analysis in a script

A script can run the same analysis -- with an F-test of all three EVs as well, which cannot be
typed in the dialog (its restriction matrices have one row fewer than there are EVs; a matrix
from a script keeps its size there, in **Analysis > View/Modify Params & Recompute** for
instance) -- and read its results. The scripts only add the analysis' file to the session and read
the ROIs' files, so the mrLoadRet window may stay open (save the ROI `late` there first); **File >
Analysis > Load** then shows the script's analysis in the window. Save these lines as
`glm_session.py` and run them with `python` in the mrPyTools environment:

```python
import numpy as np

from mrpytools.analysis.glmv2.analysis import glm_analysis
from mrpytools.core.mlr import close_session, open_session
from mrpytools.core.ui import configure_logging
from mrpytools.core.view import new_view, view_set

configure_logging(log_file=None)        # print the messages in the terminal

open_session("~/data/s012320261211")
v = new_view()
view_set(v, "curGroup", "Concatenation")

# the dialogs' fields that differ from their defaults (steps 1 and 2)
design = {
    "saveName": "GLM_script",                                      # the analysis' name
    "contrasts": [[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 1]],    # a row per contrast
    "numberFtests": 2,
    "fTestNames": ["contrast effect", "any response"],
    "restrictions": [[[1, -1, 0], [1, 1, -2]], np.eye(3)],        # a matrix per F-test
    "fweAdjustment": 1,
    "fweMethod": "Adaptive Step-down",
    "outputStatistic": 1,
}
# (the conditions: the scan dialog's first variable, in alphabetical order; for another one:
# design["scanParams"] = [{"varname": "orientation", "supersamplingMode": "Set value",
#                          "designSupersampling": 1, "estimationSupersampling": 1}])
params = glm_analysis(v, design, just_get_params=True, default_params=True)
glm_analysis(v, params)                 # computed, then saved in Concatenation/glmAnalStats
close_session()
```

`glm_analysis(v, design, just_get_params=True, default_params=True)` answers every dialog with
its defaults, starting from the fields you give, and returns their answer, `params`: every field
of steps 1 and 2 under its name (`params.hrfModel`, `params.contrasts`,
`params.statisticalThreshold`, the scan's in `params.scanParams[0, 0]`, its `varname` among them).
The second call computes and saves. The name must be a MATLAB variable name -- "GLM script", with
its space, is refused before anything is computed --, and the restriction matrices given in
`design` get the dialog's check (pairwise orthogonal rows).

The commented lines, for another variable's conditions, give the scan dialog's supersampling
defaults too: given a varname alone, mrPyTools (as MATLAB) switches the scan's supersamplingMode
to 'Automatic', which with mgl stimfiles changes nothing but a message, "(getStimvol) off TR stim
onset is not supported for mgl or afni files. Forcing stim on (sub)sample onset", and with
stimfiles of event times that fall between the frames computes the model on a finer time grid.

Run again, the script saves into `GLM_script.mat` again: with no window to ask, the question
"GLM_script.mat already exists" takes its first answer, Merge (the terminal says "(saveAnalysis)
Merging with old analysis"), so the new results replace scan 1's.

The second script reads the results back. It prints how many voxels each test finds (FDR-adjusted
p below 0.05) in the two ROIs and outside them, then tests each ROI as a whole: its mean time
series, analysed as one voxel with the analysis' own model and statistics.

```python
import numpy as np

from mrpytools.analysis.glmv2.design import make_contrast_names
from mrpytools.analysis.glmv2.statistics import get_glm_statistics
from mrpytools.core.mlr import close_session, open_session
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.edit.filesave import load_analysis
from mrpytools.io.roitseries import load_roi_tseries

open_session("~/data/s012320261211")
v = new_view()
view_set(v, "curGroup", "Concatenation")
load_analysis(v, "glmAnalStats/GLM_script.mat")
params = view_get(v, "analysisParams")
d = view_get(v, "d", 1)                             # scan 1's model, estimates ...
fdr = {}                                            # the FDR-adjusted p maps, by test
for k, name in enumerate(view_get(v, "overlayNames"), start=1):
    if name.startswith("FDR-adjusted P ["):
        fdr[name[len("FDR-adjusted P ["):-1]] = np.asarray(view_get(v, "overlayData", 1, k))
rois = {name: load_roi_tseries(v, name, 1, "Concatenation") for name in ("visual", "late")}
close_session()

# 1) how many voxels each test finds, in each ROI and outside both
masks = {}
for name, roi in rois.items():
    masks[name] = np.zeros(d.ehdr.shape[:3], bool)
    x, y, z = (roi.scanCoords - 1).astype(int)      # the ROI's voxels, 0-based
    masks[name][x, y, z] = True
outside = ~(masks["visual"] | masks["late"])
print(f"{'FDR-adjusted p < 0.05':32s} visual  late  elsewhere")
for test, p in fdr.items():
    found = p < 0.05
    print(f"{test:32s} {np.sum(found & masks['visual']):6d} {np.sum(found & masks['late']):5d}"
          f" {np.sum(found & outside):10d}")

# 2) each ROI as one voxel: its mean time series, the analysis' model and statistics
contrasts = make_contrast_names(params.contrasts, params.EVnames)
f_tests = [str(name) for name in np.ravel(params.fTestNames)]
for name, roi in rois.items():
    one = d.copy()
    one.data = roi.tSeries.mean(axis=0).reshape(1, 1, 1, -1)
    fit, out = get_glm_statistics(one, params, 0, "double")
    value = np.ravel(out.contrast)
    stat, p = np.ravel(out.statistic), np.ravel(out.parametricP)
    print(f"{name}: the mean of {int(roi.n)} voxels, {float(fit.rdf):.1f} degrees of freedom")
    for k, test in enumerate(contrasts):
        print(f"  {test:30s} value {value[k]:5.2f}  T {stat[k]:6.2f}  p {p[k]:.2g}")
    for k, test in enumerate(f_tests, start=len(contrasts)):
        print(f"  {test:30s} F {stat[k]:8.2f}  p {p[k]:.2g}")
```

For the example it prints:

```text
FDR-adjusted p < 0.05            visual  late  elsewhere
T (contrast=25)                     144    96         18
T (contrast=50)                     144    96         12
T (contrast=100)                    144    97         15
T (contrast=25 VS contrast=100)     144     0          3
F (contrast effect)                 144     0          8
F (any response)                    144    96         14
visual: the mean of 256 voxels, 453.3 degrees of freedom
  contrast=25                    value  1.78  T  44.60  p 1e-16
  contrast=50                    value  2.65  T  65.90  p 1e-16
  contrast=100                   value  3.52  T  86.74  p 1e-16
  contrast=25 VS contrast=100    value  1.75  T  52.90  p 1e-16
  contrast effect                F  1399.74  p 1e-16
  any response                   F  2711.45  p 1e-16
late: the mean of 192 voxels, 453.3 degrees of freedom
  contrast=25                    value  1.37  T  13.04  p 1e-16
  contrast=50                    value  1.30  T  12.22  p 1e-16
  contrast=100                   value  1.24  T  11.54  p 1e-16
  contrast=25 VS contrast=100    value -0.13  T   1.53  p 0.13
  contrast effect                F     1.17  p 0.31
  any response                   F    65.88  p 1e-16
```

`visual` keeps its 144 responding voxels in every test, and none of its other voxels. The voxels
found elsewhere, and the one of `late`'s surroundings in its 97, are false discoveries: 2 to 7 %
of each test's voxels, as FDR allows (5 % on average). For ROIs chosen independently of these
data, an ROI's own test is far more sensitive than its voxels' tests: averaging its 256 voxels
reduces the noise, and each ROI is a single test, so no correction for the voxels applies (correct
for the number of ROIs and tests instead). These two ROIs were drawn on maps of these data, so
their tests here are circular and their p values too small (step 5): they show how to read the
output, not evidence. `visual`'s responses grow with contrast; `late` responds to every contrast,
and the tests find no difference between its responses (p 0.13 and 0.31) -- which is not proof
that they are equal. p values below 1e-16 are printed as 1e-16, the smallest the statistics give.
An ROI's mean is diluted by its voxels that do not respond (`late` holds 96 of them), and noise
that neighbouring voxels share is in the mean too, so its standard errors are right without
assuming the voxels independent. They still assume noise that is independent over time, and here
the residuals of the mean time series are mostly the HRF's misfit (about two thirds of them in
`visual`, nine tenths in `late`), which the test counts as noise: its standard errors come out
larger, and the test conservative. Draw the ROIs from the anatomy or from other data, not from
these tests' maps.

What the scripts use:

- `params` (`view_get(v, "analysisParams")`) holds the dialogs' answers; `d`
  (`view_get(v, "d", 1)`) the results of scan 1: `d.scm` the design matrix (frames × columns, a
  column per EV and HRF component), `d.ehdr` the estimates (x × y × z × EVs × HRF components),
  `d.s2` the residuals' variance, `d.rdf` the degrees of freedom, `d.hrf` the HRF at the frames,
  `d.contrasts`, `d.stimNames` and `d.EVnames`.
- `view_get(v, "overlayData", scan, k)` is overlay k's map for the scan (x × y × z), in the order
  of `view_get(v, "overlayNames")`.
- `get_glm_statistics(d, params, verbose, precision)` is the analysis' own computation for the
  time series in `d.data` (x × y × z × frames): `out.contrast` holds the contrasts' values,
  `out.parametricP` the tests' p values and, when params has outputStatistic, `out.statistic` their
  T values (absolute, for two-sided tests) and F values.

> **If you know MATLAB mrTools:** the MATLAB version of the first script is
>
> ```matlab
> cd ~/data/s012320261211
> v = newView;
> v = viewSet(v, 'curGroup', 'Concatenation');
> params.contrasts = [1 0 0; 0 1 0; 0 0 1; -1 0 1];
> params.numberFtests = 2;
> params.fTestNames = {'contrast effect', 'any response'};
> params.restrictions = {[1 -1 0; 1 1 -2]; eye(3)};
> params.fweAdjustment = 1;
> params.fweMethod = 'Adaptive Step-down';
> params.outputStatistic = 1;
> [v, params] = glmAnalysis(v, params, 'justGetParams=1', 'defaultParams=1');
> params.saveName = 'GLM_script';
> v = glmAnalysis(v, params);
> ```
>
> with the name set after the first call: MATLAB's glmAnalysisGUI replaces a saveName given to it
> by the name of the view's current analysis ('' in a view without one, which saveAnalysis fails
> on after the whole computation), where mrPyTools keeps it (`matlab=True` replaces it as MATLAB
> does). mrPyTools also takes Python lists for MATLAB's matrices and cells. `glm_analysis` is
> `glmAnalysis` (`matlab=True` gives MATLAB's statistics) and `get_glm_statistics` is
> `getGlmStatistics` with the processing's degrees of freedom and mrPyTools' T of 'Or' tests
> ("HRF models", below; `rdf_mode='matlab'` and `or_t_statistic='sqrtF'` give MATLAB's).

## Going further: HRF models

A wrong HRF biases the estimates and weakens the tests, as `late` shows. Three other models are
offered: the HRF with its derivative, deconvolution, and a boxcar. To compare them, run the
analysis again for each with another saveName (GLM_derivative, GLM_deconvolution, ...), so that
each keeps its file; the Analysis popup then switches between them. **Analysis > GLM analysis
(v2)** starts again from the dialogs' defaults: give the answers of steps 1 and 2 again
(numberContrasts and numberFtests, the contrast `-1 0 1`, the F-test, fweAdjustment,
showAdvancedStatisticMenu and outputStatistic). **Analysis > View/Modify Params & Recompute**
starts instead from the current analysis' settings and name: change the saveName in its first
dialog, or the results go into the current analysis' file. (With a saveName already used, a
question, "GLM.mat already exists", asks how to save: Merge -- the new results replace those of
the scans analysed again --, Rename or Overwrite.)

### The HRF with its derivative

Tick includeDerivative in "Set model HRF parameters". Each EV then has two components: the HRF and
its derivative over time (made orthogonal to the HRF and as large). A response a little earlier or
later than the HRF is, to a first approximation, the HRF plus some of its derivative, so the model
absorbs shifts of up to about a second. In the statistics menu two more rows appear:

| field | meaning |
|---|---|
| componentsToTest | which components each test uses: `1 1`, both |
| componentsCombination | Or: a contrast is tested on both components at once, as an F-test; Add: on the weighted sum of the components (with `1 0`, the HRF alone) |

With 'Or' the contrast `-1 0 1` asks whether the responses differ in size or in timing (in either
component); to compare their sizes alone, choose Add with componentsToTest `1 0`. With 'Or' a
contrast has two values, so the contrast overlays are gone, and its T overlay holds the T that has
the F-test's p; 'Or' cannot test one side ("(getTestParamsGUI) One-sided T-tests on several EV
components with 'Or' combination are not implemented"). In the example the derivative helps
`late`: its T values rise from 5.8 to 8.3 on average, r2 from 0.09 to 0.20, and glmPlot's
modelled responses peak at the right time, 6.75 s, and alike for every contrast (step 5's spurious
decline is mostly gone) -- but at about 1.0 % instead of 1.5 %: a shift of 1.5 s is more than the
derivative can absorb. In `visual`, whose responses the HRF fitted, the T values stay as they were
(7.2 instead of 7.4 for contrast=25): one more estimate per EV costs little.

> **If you know MATLAB mrTools:** MATLAB's T overlay in 'Or' mode holds the square root of the F
> statistic, which is not distributed as a T: with two components, a value of 1.97 there -- a T's
> value for p = 0.05 -- is p = 0.02. mrPyTools shows the T whose two-sided p is the F-test's
> (MATLAB's p overlays were right); `matlab=True` gives MATLAB's. glmPlot's error bars of 'Or'
> contrasts are also fixed (MATLAB gives one contrast the standard errors of another).

### Deconvolution

Choose hrfModel hrfDeconvolution. Its dialog, "Set Deconvolution parameters", has a description
and hdrlenS, the length of the response to estimate: 25 s, 17 frames at a TR of 1.5 s. Each EV
then has one component per frame of the response -- tutorial 4's model, and tutorial 4's
estimates: GLM analysis (v2) computes the same numbers as erAnal. The design dialog starts with
numberContrasts and numberFtests at 0, and with both at 0 the statistics menu is skipped and
nothing is tested: set numberFtests to 1 for the F-test of step 2. Contrasts and F-tests are
tested at every frame of the response at once (componentsCombination 'Or'): the F-test of the
restriction `1 -1 0`, `1 1 -2` asks whether the responses differ at any frame, with 34 degrees of
freedom in its numerator. The analysis is saved in the folder `deconvAnal`.

Its 51 estimates give r2 about 0.11 without a response, so raise the r2 overlay's Min to 0.2 for
glmPlot's ROI columns. In the example `late`'s responses then come out right, peaking at 1.47 to
1.48 % at 6.75 s for every contrast, and `visual`'s at 0.98, 1.47 and 1.96 % at 5.25 s. The price
is power for weak responses. Step 6's script, with `"hrfModel": "hrfDeconvolution"` and another
saveName in its design and without its contrasts, computes the deconvolution's F-test of any
response (only a script can give it; 51 degrees of freedom in its numerator): its F values in
`visual` average 5.8, where the HRF's (3 degrees of freedom) average 77. F values of different
numerator degrees of freedom cannot be compared, though: both tests find `visual`'s responses with
about the same, overwhelming evidence (p at the floor of 1e-16 in its voxels). Compare their p (or
Z) overlays, not their F values. The difference shows with weak responses: one that the HRF's
F-test finds in 3 voxels out of 4 at p < 0.05, the deconvolution's finds in about 1 out of 4.

When a deconvolution made by GLM analysis (v2) is loaded with a GLM analysis of the same EVs,
glmPlot of the GLM analysis offers two more controls, 'Show deconvoluted HDR' and 'Show estimated
HDR', to draw the deconvolution's responses with the GLM's: the quickest check of the HRF. With
more than one deconvolution loaded (tutorial 4's erAnal and this one) it asks which at every
click, "Choose a deconvolution analysis or press OK if none is required"; choose this one (erAnal
gives the message of step 5), or take erAnal out of the view (step 5) to stop the question.

### A boxcar

hrfBoxcar's dialog, "Set Boxcar parameters", has a description, delayS (the delay before the box
starts, 0 s) and durationS (its length, one TR). A boxcar suits block designs, where the response
to a long block is roughly a delayed box. For short events it fails: with the defaults the model
expects the response during the event's own frame, before anything has happened, and in the
example `visual`'s r2 is 0.016 instead of 0.33, with only some of its voxels passing even
uncorrected. A box from 3 to 9 s after the event (delayS 3, durationS 6) does better, r2 0.22, but
its shape still misses the response's: for events, use the HRF.

## Going further: ROIs

### Analysing only the ROIs

With analysisVolume 'Loaded ROI(s)' (or 'Visible ROI(s)') in "GLM parameters", only the ROIs'
voxels are analysed (the overlays are empty elsewhere), 448 in the example instead of 5760. Give
this analysis another saveName, such as GLM_ROIs: under the name GLM, Merge would replace scan 1's
whole-volume results in `GLM.mat` with these. The corrections then count 448 tests. FWE gets less
strict because there are fewer tests; FDR because a larger share of the voxels tested respond --
144 of the 448 differ between 25 and 100 % contrast, against 144 of the 5760 voxels of the whole
volume. In the example the FDR-adjusted p of the contrast `-1 0 1` passes up to a raw p of 0.025,
where it stopped at 0.0008 in the whole volume. Choose the ROIs before looking at the data: ROIs
drawn on this analysis' maps make every later test on them too optimistic.

### Testing an ROI as a whole

Step 6's second script tests each ROI's mean time series as one voxel. The other way of averaging,
glmPlot's ROI column, averages the voxels' estimates instead, with error bars that either assume
independent voxels or bound the error from above (step 5); the mean time series' test needs
neither. To see how the estimates of an ROI settle as events accumulate, use roisConfidenceInterval
(next section).

## Going further: the other interrogators

The GLM comes with more interrogators. With **Plots > Interrogate Overlay** on, choose one in the
popup "Interrogator" at the bottom of the window (the field shows it, and it becomes the current
overlay's interrogator: choose glmPlot there to go back), then click the image. Most act on the
current overlay and on the visible ROIs the click falls in.

- **roiHistogram** draws, for each ROI clicked (for a click outside them, all the visible ROIs
  together), the histogram of the current overlay's values in its voxels that pass the overlay's
  Min and Max, titled with how many those are: for FWE-adjusted P [T (contrast=100)], "visual
  (144/256 voxels)".
- **findMaxRoi** writes, in a text window, the current overlay's largest and smallest values in
  each ROI clicked with their scan, base and Talairach coordinates (when the base has a Talairach
  transform), its centre of mass, and the mean, standard deviation and root mean square of its
  values (of the voxels that pass Min and Max).
- **getMaxRoiHrf** writes, for the voxel clicked and each ROI, the largest and smallest value of
  each condition's modelled response and their latency -- for an ROI, from the mean estimates of
  all its voxels, so the voxels that do not respond dilute them -- and draws the last ROI's
  responses. In the example the voxel's responses peak at 1.02, 1.48 and 1.99 % at 5.00 s (the
  HRF's peak between the frames), `visual`'s at 0.56, 0.84 and 1.11 %.
- **getOverlayFromGlmAnalysis** turns each condition's estimated response into an overlay of one
  value per voxel. Its dialog, "HDR to single value parameters", asks for valueType -- average or
  max of the samples in sampleRange; dotProduct, each condition's response projected on the
  conditions' mean response; er2beta, how much of that mean response each condition's events
  explain in the time series (delay and diffGammaDelay are not implemented, in MATLAB either) --
  and sampleRange, the samples to use. It suits a
  deconvolution: 'average' with sampleRange `3:6` (the samples 3.75 to 8.25 s after the event)
  gives each voxel's mean response around the peak, as the overlays 'average(contrast=25)' and
  so on. They join the current analysis in memory: save the analysis (**File > Analysis > Save**)
  to keep them.
- **roiBaseOverlayPlot** plots, for each visible ROI, in a window "ROI anatomy: <ROI name>", the
  current overlay's values against the base anatomy's at the ROI's voxels, with Pearson's r, its p
  value and the least-squares line (a box plot instead when the base holds only two values, such
  as a mask of veins). Its p accounts for the smoothness of both images, which makes neighbouring
  voxels far from independent; the title ends with the effective number of voxels, e.g. "[n=32]".
- **roisConfidenceInterval** estimates, by the bootstrap, how wide the confidence interval of each
  ROI's estimates is as the number of events grows, which says how many events a planned
  experiment needs. Its dialog, "Bootstrap parameters", needs bootstrapType 'Single-trial
  Estimates' ('Residuals' cannot run, in MATLAB either) and a model without contrasts or F-tests:
  choose analysisParams 'Define' and set numberContrasts and numberFtests to 0 in the analysis'
  dialogs that follow ('From current Analysis' takes the current analysis' settings as they are).
  Its figure has its controls beside it. The intervals narrow as one over the square root of the
  number of events: in the example they are 3 to 4 times narrower with 32 events than with 2.
- **computeTemporalSNR** asks for ROIs and scans, then writes for each the voxels' temporal mean
  and standard deviation and their ratio, the temporal SNR, averaged over the voxels. Run it on a
  group whose time series hold the scanner's intensities, such as Raw or MotionComp, not on the
  Concatenation, whose runs were divided by their means: its temporal mean prints as 1. In the
  example, `visual` in the runs of Raw: about 127 (150 in its voxels without a response, where the
  noise alone varies).
- **computeImageSNR** asks for a white matter ROI, a grey matter ROI and scans: at each frame the
  grey matter ROI's mean signal divided by the white matter ROI's standard deviation across its
  voxels, averaged over the frames.
- **dummy** writes the fraction of the current overlay's values below 0.05 -- for a p overlay, the
  fraction of the voxels with p < 0.05 -- and keeps its arguments for a Python console, in
  `mrpytools.plot.glmv2_interrogators.DUMMY_LAST`.

glmContrastPlot, also in the popup, belongs to **Analysis > GLM Analysis**, the older GLM.

> **If you know MATLAB mrTools:** mrPyTools fixes these MATLAB errors: getMaxRoiHrf's amplitudes
> (MATLAB's are the response to a 50 ms event, 30 times smaller at a TR of 1.5 s) and latencies
> (one 50 ms sample late), and its error on a deconvolution; findMaxRoi's Talairach coordinates
> (MATLAB applies the scan-to-base transform twice); getOverlayFromGlmAnalysis' range, taken from
> scan 1 only; roiBaseOverlayPlot's p values (MATLAB counts every base voxel as independent: 52 to
> 89 % of its p values fall below 0.05 for unrelated smooth images) and its box plot, which MATLAB
> cannot draw; roisConfidenceInterval, which runs (MATLAB stops on most paths) and uses the
> combinations of events it draws; roiHistogram uses the visible ROIs, as its message says; and
> dummy does not stop in a debugger.

## If something goes wrong

**"(glmAnalysisGUI) No stim file linked to scan."** or **"No associated stimfile with scan … in
group …"**: the runs of the scan have no stimfile linked; do tutorial 4's step 1.

**"(getGlmTestParamsGUI) Contrasts for restriction matrix … are not pairwise orthogonal."**: the
dialog comes back; write the F-test with rows whose products add up to zero (step 2). From a
script, `glm_analysis` returns None after "(glmAnalysis) GLM analysis cancelled": every check that
would bring a dialog back ends a script, after its message -- restriction matrices given in
`design` (step 6) go through this check too.

**"(glmAnalysis) … its restriction matrix has … rows but rank …"**: a restriction matrix set on
`params` after `glm_analysis(..., just_get_params=True)`, which skips the dialog's check, has a
row that is a combination of the others; nothing is computed. Keep only independent rows.

**"(glmAnalysis) The analysis cannot be saved under the name … (params.saveName): … Nothing was
computed"**: a script's saveName is empty or not a MATLAB variable name (a space, a hyphen, a
bracket ...); the first dialog says so too, and asks again. Use a letter, then letters, digits or
underscores.

**"(getGlmTestParamsGUI) Discarding empty contrast"** or **"(getGlmTestParamsGUI) Discarding F-test
with empty restriction matrix."**: a row of zeros in the contrasts, or an F-test whose matrix is
all zeros, is left out. Set numberContrasts or numberFtests to what you fill in.

**"Please enter a name for all the EVs"**, **"All the EV names must be different"**: the design
dialog comes back until each EV has a name of its own.

**"(getGlmEVParamsGUI) Removing EV '…' because it is empty"**: no condition feeds that EV (its
column of the condition rows is all zeros).

**"(glmAnalysis) Not enough data in scan … to estimate all EV components, ignoring empty
components (This has not been tested...)"**: an EV has no events in the scan (a condition that
never occurred), so its estimates are left out (NaN).

**"… is not ported yet"**: an option of GLM_v2 that mrPyTools does not have yet; the dialog comes
back with it reset.

**"(glmPlot) Cannot plot old deconvolution analysis"**: tutorial 4's erAnal is loaded too (step 5).

**"'Single-trial Estimates' not compatible with contrasts or fTests, please redefine
parameters"** (roisConfidenceInterval): its single events need a model without contrasts or
F-tests; choose analysisParams 'Define' and set numberContrasts and numberFtests to 0.

**Responses that look too small or come out at the wrong time in some region, with a low r2**: the
HRF does not fit there. Compare with a deconvolution ("HRF models").

**"(getGlmStatistics) This analysis requires … Gb of data to be loaded in memory at once"**: an ROI
analysis of large ROIs asks before it reads them; answer No and analyse fewer voxels, or Yes if
the computer has the memory.

## What's next

Results can be shown on the subject's surfaces and flat maps, once they are imported. The
Analysis menu's other analyses fit models of their own: retinotopy (Correlation Analysis) and
population receptive fields (pRF Analysis (v2)).
