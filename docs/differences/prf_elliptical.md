# Differences from MATLAB mrTools: pRF (v2): the rfType 'gaussian-elliptical'

Part of [the index of differences from MATLAB](../differences.md).

### pRF (v2): the port's own rfType 'gaussian-elliptical' (2026-12-03)

(The fitting core: `analysis/prf/models.py` -- `elliptical_rf`, `models._Elliptical`,
`models.stimulus_pixel`, the Model hooks --, `fit.py` -- the constraints left unrounded, the shape
grid, the canonical form --, `lean.py`; tests/test_prf_elliptical.py.
The driver's overlays, pRFGUI and pRFPlot are the application side's.)

**What it is.** An elliptical Gaussian pRF after Silson, Reynolds, Kravitz & Baker (2018, J
Neurosci 38:2294) as corrected (J Neurosci 38:9303): the shape and parameters of AFNI's
Conv_PRF_6 version 1.2 (20 Jun 2018) as its documentation defines them, whose fix the correction
was ("Previously y/x had it along the y-axis. Rotations are now CCW."; the old model survives in
AFNI as get_afni_model_PRF_6_BAD).
In the port's units -- degrees on the stimulus' stimX / stimY, x right, y up (pRF's polarAngle is
`atan2(y, x)`) -- `RF = exp(-(u^2/(2 (R s)^2) + v^2/(2 s^2)))` with `u = dx cos(theta) + dy
sin(theta)`, `v = -dx sin(theta) + dy cos(theta)`, `dx = X - x`, `dy = Y - y`
(`models.elliptical_rf`). Parameters (`paramNames`): x, y, rfWidth = s, the SD along the minor axis
(Conv_PRF_6's sigma), sigmaRatio = R, the major SD over the minor (its sigrat, >= 1), theta, the
counter-clockwise angle of the major axis from +x in radians, in [-pi/2, pi/2) in the results (a
rotation by pi is no change) -- AFNI's theta in sign and orientation on AFNI's own images: its
Conv_PRF_6 v1.2 draws exactly this RF (the AFNI reference below, run by the user on 2026-12-04).
The model's name is
pRF_elliptical; there is no MATLAB file. **MATLAB's pRFv2 cannot fit it** (its prfModel's
`otherwise` would run pRF_divNorm), **and MATLAB's pRFPlot (a voxel's figure) and Continue cannot
use an analysis of it** (they run pRF_divNorm and stop); MATLAB loads such an analysis and shows
its overlays (the application side below; the run says so).

**Why pRFv2's machinery, not AFNI's 3dNLfim.** AFNI fits the amplitude as a parameter, by Simplex
and Powell from random starts. Here the model is fitted exactly as the other rfTypes are -- the
prefit, the HRF (fitParams' canonical, with canonicalFunction), the concatenation's filtering,
scaleAndOffset / correlation, the three optimizers -- so that its fits can be compared with theirs
on the same data (the user's planned model comparison): only the RF differs.

**Nesting.** Everything but the RF is pRF_gaussian's (its frames, the HRF after the RF, its junk
frames -- the run's totalJunkedFrames by default since 2026-12-08, none with matlab=True as
pRF_gaussian.m --, its canonical), and elliptical_rf is written so that sigmaRatio 1 and theta 0
give gaussian_rf's values bit for bit (cos(0) = 1 and sin(0) = 0 exactly: u = dx, v = dy; R*s = s;
gaussian_rf's arithmetic in its order -- also for non-finite parameters: where sin(theta) is
exactly 0 the cross terms are left out, as inf*0 would be NaN): 'gaussian-elliptical' at R = 1,
theta = 0 IS 'gaussian' -- model responses, prefit and getModelResidual np.array_equal (single scan,
concatenation with junk frames, both precisions, matlab on and off: the tests). At R = 1 and
another theta it is the circle to rounding.

**The prefit, the shape grid, the canonical form.** pRFv2's prefit grid holds circles only, and at
R = 1 the fit has no gradient in theta: the model's initParams(4:5) = [1 0] make its prefit
pRF_gaussian's (bit for bit), and **a prefitOnly fit is that circle** (sigmaRatio 1, theta 0; its
rfWidth a point of the prefit grid, which no constraint limits -- for the user's stimulus at least
0.0125 times its width, 2.4 pixels -- as for every rfType). A
nonlinear fit then starts at the best of thirteen start candidates (`Model.start_candidates`, the
user's decision of 2026-12-03): from the prefit's [x0 y0 s0] the circle [x0 y0 s0 1 pi/8] (a
theta that is not 0: fminsearch's initial simplex moves a coordinate that is 0 by only 0.00025, any
other by 5 %), and for R in 1.5, 2, 3 and theta in -67.5, -22.5, 22.5, 67.5 degrees [x0 y0
s0/sqrt(R) R theta] (the prefit circle's area: minor SD times major SD = s0^2; every orientation
within 22.5 degrees of one). For levenberg-marquardt and nelder-mead-bnd, whose constraints bind,
rfWidth and sigmaRatio of every candidate are at least 1.1 times their positive minimum
(`START_MARGIN` = 0.1: the constraints' paragraph below) -- the circle at sigmaRatio 1.1, and an
rfWidth under 1.1 pixel raised to it (never with the user's stimulus, whose prefit's smallest
s0/sqrt(3) is 1.4 pixel; on coarse grids, and under a minimum the user raised, it is); plain
nelder-mead's grid is as it was. Each is evaluated with exactly the objective the optimizer then
minimizes (the same callable: the lean objective where it runs, else getModelResidual's;
nelder-mead(-bnd): -corr on the scaled series; levenberg-marquardt: the sum of squares of the
residual vector); the lowest value is the start -- the first of equal ones, NaN never, a candidate
outside the constraints of levenberg-marquardt / nelder-mead-bnd never (their optimizers would not
start there: fminsearchbnd moves it onto the bound, lsqnonlin replaces an infeasible start by the
box centre; with the raised candidates only a range the user set excludes one), every one NaN: the
prefit's point. pRFFit's `optim_info` gets 'startCandidate' (the
index, 0-based; None) and 'startCandidateValues'; these 13 evaluations are not in funcCount nor in
'lean'. The optimizer's result is then taken in the canonical form (`Model.canonical_params`:
rfWidth and sigmaRatio by their magnitude -- the RF depends on their squares --, 0 < R < 1 swapped
to (s*R, 1/R, theta + pi/2), theta wrapped into [-pi/2, pi/2); NaN, Inf, 0 left), **before**
getFitParams, getModelResidual and r2: every number reported belongs to the canonical parameters
-- for levenberg-marquardt and nelder-mead-bnd within their constraints: with sigmaRatio's minimum
1 their ends are never swapped, and where wrapping theta would leave a range of theta the user
set, the end is reported as the optimizer returned it (the same ellipse; theta then outside
[-pi/2, pi/2), the overlays still canonical). Plain nelder-mead, unconstrained, can end with R < 1,
which the swap maps back.
For the model files these hooks do nothing (no candidates; the parameters as they are): their fits
are what they were, bit for bit (checked against the code before: 1478 results, 12.4 million
values -- getModelResidual, the quick and the full prefit, getModelResponse, prefitOnly, whole fits
with the lean objective off and on, optim_info and the printed lines; every model, both precisions,
matlab on and off, single scan and concatenation with junk frames -- all equal; checked again after
the constraints of 2026-12-03 against the source before the elliptical model: the seven model files
under the three algorithms, both precisions, the quick and the full prefit -- paramsInfo, the
printed constraints, params, r2, r, the verbose lines, optim_info -- equal, and the application
side's differential test passes).

**The constraints (2026-12-03: the user's decision "Floor at 1 pixel").** They bind
levenberg-marquardt and nelder-mead-bnd; pRFv2's plain nelder-mead -- pRFGUI's default algorithm --
ignores constraints, as MATLAB's. **rfWidth's default minimum is one stimulus pixel**
(`models.stimulus_pixel`: the smallest spacing of the stimulus' x and y, over every run of a
concatenation; the user's stimulus images, 192 x 108 pixels: 0.14993 deg, x's -- y's is 0.15166):
a needle -- a minor SD far below a pixel, which noise often gives small pRFs ("Recovery and the
noise floor" below) -- becomes an ellipse with a minor SD of one pixel. setFitParams rounds every
constraint to 0.1 (`round(x*10)/10`, MATLAB's, kept for the model files and for x and y), which
would make this one 0.1 deg for his stimulus and 0 for pixels under 0.05 deg: it is put back
unrounded (`Model.unround_constraints`). rfWidth's paramMin stays 0, the absolute limit, so that
pRFGUI's constraint dialog (defaultConstraints off) can lower the floor, to 0 for needles narrower
than a pixel; the parameter's description says so, there and in the printed constraints
("(pRFFit) Parameter rfWidth [min:0.149929 max:Inf] (3:RF width (std of gaussian along its minor
axis, Conv_PRF_6's sigma; its default minimum is one stimulus pixel, 0 allows needles narrower than
a pixel))"). **sigmaRatio's minimum is 1**, AFNI's domain, and so is its paramMin: with a minimum
of 0, the port's until this decision, the canonical form swapped an end with R < 1 into (s R, 1/R,
theta + pi/2), whose minor SD s R lies below rfWidth's bound -- a 0.6-deg circle fitted with
rfWidth >= 1 and sigmaRatio <= 1.5 came back with an rfWidth of 0.35-0.52 -- and with the floor
would have defeated it. Why it was 0: at sigmaRatio's bound fminsearchbnd's transformation
`R = 1 + z^2` is flat -- z = 0 is a stationary point of nelder-mead-bnd's objective, not a barrier
--, and fminsearch's initial simplex moves a coordinate that is 0 by only 0.00025, so a start
exactly at R = 1 usually stays a circle: on the core tests' 8-direction bars (0.625-deg pixels),
with the circle candidate at R = 1, the R-1.5 truths at 0, 90, -80 and 45 degrees came back as
circles (sigmaRatio 1 to 1e-6) with the full prefit, R 1.2 at 0 and 45 degrees and R 2 at 0 with
the quick one (`test_nelder_mead_bnd_starts_above_sigma_ratio_1`; the same with the lean objective
off, single frames and the series perturbed by 1e-12). So a bounded algorithm's candidates start
**10 % above the lower bounds** of rfWidth and sigmaRatio (`START_MARGIN` = 0.1: the circle at
R = 1.1), and these seven are recovered (sigmaRatio within 1e-3, theta within 1e-2 rad). Why 0.1
(noise-free fits on those bars; margins of 0.01 to 0.5 tried): large enough that a circle's fit
finds its way back to R = 1 -- near a circle the objective is quartic in z (its excess grows as
(R - 1)^2 = z^4), and from margins of 0.01-0.05 some of nelder-mead-bnd's circles stalled where
they started (R - 1 = 0.011-0.051), from 1.1 every one ended within 4e-5 of 1 --; small enough that
the candidate still
stands for the circle in the shape grid's comparison -- a quarter of the way to the grid's next
ratio, 1.5, on a log scale; on 84 random truths with the full prefit it won the comparison on all
21 circles (the exact circle, for plain nelder-mead, on 20), its -corr within 1.2e-3 (median) of
the exact circle's. Larger margins did not do better. **What remains**: a simplex that comes down
to R = 1 from above -- from an elongated candidate or the circle's -- can still stop at the
stationary point, and nelder-mead-bnd then returns a circle for an ellipse, mostly a mild one.
Noise-free: of the 20 elliptical truths of the trap's test set (R 1.2, 1.5, 2, 3 at five
orientations) R 1.2 at -80 degrees with the full prefit and at 10 degrees with the quick one; of
two sets of 84 random truths (minor SD 0.7-2 deg, R 1-3; 0.96-deg steps, a disc) 0 and 2 with the
full prefit (R 1.14 and 1.32), 2 and 4 with the quick one (R 1.10-1.30, one 2.11, one 2.34), where
the minimum of 0 stopped none at R = 1. A restart from an end on the bound (once, from 1.1) removed
half of these in a trial, at a quarter more evaluations, and is not done. With noise, on bars like
the user's (0.15-deg pixels, the full prefit; 1-4 deg, R 1 and 2, noise 0 and 0.5, 240 fits), 7
ended at R = 1 -- all of them 4-deg circles at noise 0.5, where levenberg-marquardt's noise-inflated
sigmaRatios were 1.11-1.37 --, and the other fits matched levenberg-marquardt's (sigmaRatios a
median 1.5e-4 apart). levenberg-marquardt has no such trap (no transformation), but its circles now
end a hair above the bound (R - 1 up to 2e-4 noise-free; before, within 2e-9).

**Cardinal-only bars identify only the two marginal SDs.** A bar sweeping along x sees only the
RF's marginal along x, a Gaussian of variance (R s)^2 cos^2(theta) + s^2 sin^2(theta), and one
sweeping along y its marginal along y: horizontal and vertical bars alone identify these two SDs
and nothing more -- **the ratio and the orientation are both lost**, not only theta's sign. theta
and -theta give identical time courses, and so do an ellipse at 45 degrees and the circle with its
two marginal SDs, s sqrt((R^2 + 1)/2), up to a scale that the regression takes out
(`test_cardinal_bars_identify_only_the_two_marginal_sds`: to rounding, and within 1e-8 of the unit
time course -- the field's truncation of the tails); a one-parameter family of ratios and
orientations fits equally well. tools/prf_elliptical_recovery.py shows it ("Recovery and the noise
floor" below): noise-free R-2 ellipses at 35-55 degrees came back from cardinal bars with a median
sigmaRatio of 1.27. Wedges and rings, or diagonal bars, identify both. The user's sessions do: his
bar runs (143 frames: the 7T retinotopy session's stimfiles 6-11 of its earlier day and 9-12 of
its later one) sweep at 0, 45, 90 and 135 degrees, his 168-frame runs are not bars.

**Circles come back as circles (Lerma-Usabiaga, Winawer & Wandell 2021, J Neurosci 41:2420)** --
they found AFNI's corrected fits returning aspect ratios of 2.5-3 for noise-free circular ground
truth -- is a requirement here, tested on noise-free synthetic voxels (2.5 deg bars in eight
directions, 0.96 deg steps, a disc aperture, 0.625-deg pixels, the quick prefit;
`test_recovery_noise_free`, tolerances derived from the optimizer's: the end's objective excess
within 3 TolFun and each parameter within what that excess allows through the Hessian at the truth,
plus 3 TolX): **levenberg-marquardt** returns every ellipse (R 1.5, 2, 3 at -60, 0, 30, 75 degrees;
sizes 0.5-2 deg, the six of 0.5-0.7 deg with the floor lowered to 0) with every parameter within
2e-9,
and every circle with sigmaRatio within 2e-4 of 1 (its bound since 2026-12-03, near which its
reflective steps shrink); **nelder-mead** circles of 1-2 deg with sigmaRatio 1.000001 to 1.00003
and the ellipses of 1-2 deg within 1e-4 (theta within 0.005 deg). **No algorithm is recommended
for avoiding spurious ellipticity.** On these coarse pixels with the quick prefit nelder-mead can
end small RFs in a needle (a minor SD far below a pixel) from every start, and it sometimes stalls
(the centre off by 0.4-0.6 deg; in one single-precision case at the prefit's x0 = 0, which
fminsearch's initial simplex moves by only 0.00025 -- MATLAB's rule, kept): of 84 random noise-free
truths (0.4-2 deg, R 1-3, 1 deg steps) it failed 10, 9 of them needles (a minor SD under a pixel,
sigmaRatio 3.6-51) at 0.8 deg or less and one stall at 2 deg, where levenberg-marquardt failed none
and nelder-mead-bnd 5 (both with the floor lowered to 0; three of the five stopped at R = 1, above)
-- but with pRFGUI's default, the full prefit, none of the three failed one (pRF_gaussian's
nelder-mead recovers the same small circles either way). In the simulation with the user's 0.15-deg pixels and the full prefit ("Recovery and the
noise floor" below, without the floor) noise-free fits ended in a needle once in 1400 under
levenberg-marquardt and never in 1320 under nelder-mead, and with noise every algorithm gives
needles, on the same voxels. What does differ between them: **levenberg-marquardt and
nelder-mead-bnd honour the floor -- their needles end at a minor SD of one pixel --, plain
nelder-mead does not** (`test_nelder_mead_ignores_the_floor`: a 0.3-deg circle on 0.625-deg pixels
is fitted below it); nelder-mead-bnd can return a circle for a mild ellipse (above); and the time
per voxel ("Speed" below: with the disc levenberg-marquardt 224 ms, nelder-mead-bnd 167,
nelder-mead 246; on the full field 342, 275 and 280). The simulations of "Recovery and the noise
floor" ran without the floor. A paired spot check with it (its 8-direction bars of 0.15-deg pixels,
levenberg-marquardt, circles at noise 1, its first 20 voxels): the 16 needles at 0.5 deg (sigmaRatio
2.2-590) and the 7 at 1 deg (7-330) all ended at a minor SD of one pixel (0.150-0.152 deg) with
sigmaRatio 1.3-11.5 -- the median sigmaRatio 3.9 and 3.2, against 8.4 and 3.8 without the floor;
the other fits' sigmaRatio within 0.12 of theirs: the inflation by noise stays.

**Recovery and the noise floor (tools/prf_elliptical_recovery.py).** The tool runs Lerma-Usabiaga,
Winawer & Wandell's test on this model with noise: synthetic voxels with known pRFs (equal-area SD
0.5-4 deg, sigmaRatio 1-3, random orientation, centres at 2-8 deg eccentricity), the model's own
time courses at the truth (getModelResponse: pRF's HRF and filtering) plus Gaussian noise -- white,
or AR(1) with coefficient 0.3 -- of SD 0.5, 1 or 2 times the signal's (the truth's r2 about 0.8,
0.5, 0.2), fitted exactly as pRF Analysis (v2) fits a voxel (pRFFit through the driver's worker
pool, pRFGUI's defaults with the full prefit, the shape grid, the lean objective); the same voxels
-- centres, orientations, noise -- for every algorithm, size, ratio and noise level. The sandbox's
run of 2026-12-03 (10,440 fits, 20-50 voxels per condition): synthetic bars like his (3 deg wide,
8 directions, 143 frames, 0.15-deg pixels, a +-10.5-deg field), the same bars in the cardinal
directions only (bars4), and his stimuli from the 7T retinotopy session: Raw scan 5 (one bar
run, stimfile 9, 143 frames) and the Concatenation (8 runs, 1244 frames: wedges, rings, bars).
**Noise-free every circle came back circular -- the Lerma-Usabiaga test passed** -- (median
sigmaRatio 1.00, 95 % CI 1.00-1.00, in every condition; the largest error 4e-6 with
levenberg-marquardt, 3e-4 with nelder-mead, 8e-4 with nelder-mead-bnd on the 8-direction bars; one
needle in 1400 levenberg-marquardt fits: a 0.5-deg circle on Raw scan 5, sigmaRatio 10), and every
ellipse (R 1.5, 2, 3) was recovered where the stimulus identifies it -- not under cardinal bars
alone, below -- (sigmaRatio and theta exact in the median; the largest sigmaRatio error 6e-6 with
levenberg-marquardt, 3e-4 with nelder-mead but for one fit 0.09 off, 4e-3 with nelder-mead-bnd
but for one 0.99 off). **With noise sigmaRatio is inflated**, the more the smaller the pRF and the
larger the noise (table 1; at 0.5-1 deg the medians are needles'); an R-2 ellipse's median comes
back too large by 0.06 / 0.20 / 0.65 at 4 deg (theta's median error 3.5 / 6.7 / 12 deg) and by
0.14 / 0.54 / 2.1 at 2 deg (5.5 / 8.9 / 18 deg) on the 8-direction bars; AR(1) noise of the same
SD inflates a little more (2 deg, noise 0.5: 1.33 against 1.25).
nelder-mead gives the same on the same voxels except for the needles: where neither ends in one
(811 of the 1200 paired noisy fits on the 8-direction bars) the two sigmaRatios differ by a median
0.0008 (90 % within 0.025); needles come at about the same rate (363 and 382 of the 1200), but
where both are needles nelder-mead's sigmaRatio is the larger in 73 % (median 1.5 times
levenberg-marquardt's). Needles (a fitted minor SD under one pixel; levenberg-marquardt, circles
and R-2 ellipses, noise 0.5 / 1 / 2): 8-direction bars 47/73/75 % at 0.5 deg, 15/43/62 % at 1 deg,
0/7/32 % at 2 deg, 0/0/9 % at 4 deg; Raw scan 5 45/65/82, 0/20/60, 0/2/40, 0/0/18 %; the
Concatenation 7/18/45, 0/2/8 % and none at 2 and 4 deg. **Detectability** (table 2, the tool's
detectability table): an ellipse is called elliptical when its fitted sigmaRatio exceeds a cut
that a circle of the same condition exceeds with probability at most 5 % -- an order statistic of
the circles of the other voxels (the largest of 19-38, the second largest of 39-58), a bound that
holds whatever sigmaRatio's distribution, by exchangeability (`detection_cut`; an earlier ad-hoc
count's cut, the circles' own 95th percentile, a new circle exceeds up to 9.7 % of the time --
8.7 / 7.5 / 6.5 % for lognormal values at 20 / 30 / 50 circles); where the circles' needles reach
5 % the cut is itself a needle and ellipses are called only by ending in larger needles
(discarding the needles does not rescue it: the remaining circles' cut is then 2.2-34, or too few
remain for one). **Cardinal bars alone (bars4) identify only the RF's two marginal SDs**, along x
and along y: sigmaRatio and theta are both lost, an ellipse at 45 degrees looks like a circle.
Noise-free with levenberg-marquardt, R-2 ellipses whose axis lay within 10 degrees of x or y came
back with sigmaRatio's median 1.95-1.96, those at 35-55 degrees with 1.27 (1.02 to 3.8; theta 38
deg off in the median): the fits end anywhere on the family of ellipses with the same two
marginals (the 8-direction bars: exact). **His stimulus**: Raw scan 5 inflates about as the
synthetic 8-direction bars (a little less at noise 0.5-1, more at noise 2, with more needles); the
Concatenation, with 8.7 times the frames and wedges and rings, far less (2-deg circles at noise 1:
1.12, against 1.55 and 1.36), and an R-2 ellipse of 1 deg is called in 100 % of the voxels at
noise 0.5 and 60 % at noise 1 (the 8-direction bars: 16 % and 6 %). **Uncertain**: the sampling
error (20-50 voxels per condition: a median of 1.25 has the 95 % CI 1.18-1.29 at 50 voxels;
detection rates up to +-13 points at 50 voxels, +-17 at 30, +-20 at 20; the false-positive rate
of the one cut drawn is below 9 % (50 circles) to 15 % (20) with 95 % probability); the noise
(Gaussian, white or AR(1) 0.3, at fixed ratios of SD: physiological noise, drift beyond the
model's filtering and spatially correlated noise are not simulated); the model (the data are the
fitted model's own time courses: an HRF that differs from pRF's, a pRF that is not a Gaussian or a
compressive response would add biases this does not show); one seed; the sandbox's numpy and
OpenBLAS (a fit's end moves within the optimizer's tolerance on another computer).

Table 1, circles' median sigmaRatio with levenberg-marquardt, noise 0.5 / 1 / 2 (nelder-mead the
same where there are no needles):

| equal-area SD | 8-direction bars (50 voxels) | Raw scan 5 (20) | Concatenation (30) |
|---|---|---|---|
| 0.5 deg | 3.6 / 8.1 / 4.9 | 2.9 / 4.1 / 7.3 | 1.38 / 1.87 / 3.8 |
| 1 deg | 1.56 / 3.2 / 4.5 | 1.36 / 2.2 / 5.6 | 1.12 / 1.23 / 1.60 |
| 2 deg | 1.25 / 1.55 / 2.9 | 1.17 / 1.36 / 3.6 | 1.06 / 1.12 / 1.25 |
| 4 deg | 1.17 / 1.38 / 1.96 | 1.15 / 1.30 / 1.74 | 1.05 / 1.10 / 1.22 |

Table 2, detectability with levenberg-marquardt: % of R-2 ellipses (R 1.5 in brackets) called
elliptical at noise 0.5 / 1 / 2; * where the cut is a needle; - not run:

| equal-area SD | 8-direction bars | Raw scan 5 | Concatenation |
|---|---|---|---|
| 0.5 deg | 4* / 4* / 8* (4* / 4* / -) | 5* / 10* / 5* | 3* / 7* / 3* (3* / 3* / 3*) |
| 1 deg | 16* / 6* / 4* (6* / 4* / -) | 45 / 5* / 0* | 100 / 60 / 0* (70 / 17 / 0*) |
| 2 deg | 90 / 10* / 4* (44 / 8* / -) | 100 / 5 / 10* | 100 / 100 / 43 (100 / 83 / 3) |
| 4 deg | 100 / 70 / 8* (86 / 26 / -) | 100 / 65 / 10* | 100 / 100 / 73 (100 / 90 / 13) |

**Speed** (the sandbox, one thread, synthetic 143 x 192 pixels, 108 frames, 9 voxels -- a third
good, a third weak, a third noise; tools/prf_bench.py's stimulus, horizontal and vertical bars, so
that the shape is not identified there: the cost is what it shows): an evaluation of the elliptical
model's lean objective costs about the gaussian's (a disc aperture, 58 % of the pixels kept:
nelder-mead 0.58 against 0.56 ms, levenberg-marquardt 0.83 against 0.85; the full field 0.92
against 0.77 and 1.38 against 1.23), but a fit takes far more evaluations -- five parameters,
theta's valley, the 13 candidates --: per voxel with the disc nelder-mead 246 against 44 ms for the
gaussian (541 evaluations against 173), nelder-mead-bnd 167 against 53 (419 against 197),
levenberg-marquardt 224 against 28 (335 against 45); on the full field 280 against 81 (405 against
181), 275 against 95 (403 against 210) and 342 against 41 (314 against 44) -- measured 2026-12-03
with the floor and sigmaRatio's minimum 1 (which leave nelder-mead's fits as they were; with the
minimum 0 and no floor, levenberg-marquardt took 203 ms and 293 evaluations with the disc, 330 and
302 on the full field, nelder-mead-bnd 258 and 665, 323 and 436). The lean objective builds the
elliptical RF with the
model's own elliptical_rf at the coordinates of the pixels each run group keeps (made once per
operator), 11-16 % faster per voxel than the RF on the full grid with the kept pixels taken (the
same without dropped pixels), and only where both widths it divides by give a positive, finite
2*sd^2 (`Model.rf_widths`: the RF then has no NaN at any pixel -- a NaN at a dropped one would make
getModelResidual's products NaN), else getModelResidual for that evaluation.

**Reported**: pRFFit's fit has the fields x, y, std (rfWidth), sigmaRatio, theta, its params the
canonical five (levenberg-marquardt's and nelder-mead-bnd's within their constraints: the end as
the optimizer returned it where the canonical theta would leave a range the user set); the verbose
line ends "rfHalfWidth=... sigmaRatio=... theta=..." with rfHalfWidth
the overlay's equal-area SD s*sqrt(R) and theta in degrees (NaN for a circle); the interrogator's
figure title adds the shape. For the driver: `Model.extra_overlays` = ('sigmaRatio', 'theta',
'radialDeviation') and `Model.overlay_values(params, polarAngle)` -- rfHalfWidth s*sqrt(R),
sigmaRatio, theta in degrees in [-90, 90), radialDeviation = theta minus the centre's polar angle in
degrees, wrapped to [-90, 90) (0: the major axis radial, +-90 tangential); theta and
radialDeviation NaN where R is exactly 1 (and 0 or NaN); for the model files {'rfHalfWidth':
params[2]}, what pRF.m stores.

**The application side** (2026-12-03: `analysis/prf/driver.py`, `gui.py`, `plot/prfplot.py`;
`merge.py`'s code unchanged; tests/test_prf_elliptical_app.py, the dialog-row test of
tests/test_prf_reference.py, one GUI test in tests/test_gui.py):

* **Overlays.** An analysis of 'gaussian-elliptical' has seven: pRF.m's four -- r2, polarAngle
  (radians), eccentricity (degrees), rfHalfWidth (degrees: here the equal-area SD
  rfWidth*sqrt(sigmaRatio), the SD of the circle of the same area) -- and then the model's own
  (`Model.extra_overlays`, `driver.EXTRA_OVERLAY_SPECS`): **sigmaRatio** (the major SD over the
  minor, >= 1, no unit; range [1 4], clip [1 inf], MATLAB's cool(256): cyan round to magenta
  elongated), **theta** (degrees counter-clockwise from +x, in [-90, 90); range and clip [-90 90],
  hsv(256) -- an axial angle: hsv's cyclic map gives -90 and 90, the same orientation, the same
  colour) and **radialDeviation** (theta minus the centre's polar angle, degrees wrapped to
  [-90, 90): 0 radial, +-90 tangential; as theta); colormapType 'normal', interrogator pRFPlot,
  mergeFunction pRFMergeParams, the four's fields. Every value is the model's
  `overlay_values` of the fit's (canonical) parameters, computed as each block's results come
  in; the overlays are those of the scan's model (`driver.overlay_names`: one analysis, one
  model -- a continued analysis' own model decides, never the settings'), and prepare checks
  that each has display settings before anything is computed.
  **theta and radialDeviation are NaN only where sigmaRatio is exactly 1** (besides voxels
  without a fit) -- in practice only in a prefit-only run, whose fits are the prefit's circles: a
  nonlinear fit practically never ends at exactly 1 (2 of 960 noise-free simulated circles did,
  tools/prf_elliptical_recovery.py). A fitted circle comes back with a finite theta and
  radialDeviation: noise-free with a sigmaRatio a hair above 1 (the median excess 7e-11 with
  levenberg-marquardt, 1e-5 with nelder-mead, 4e-5 with nelder-mead-bnd) and an orientation that
  means nothing; with noise with a sigmaRatio of 1.03-2.4 (white noise of SD 0.5 times the
  signal's) or 1.06-3.3 (1 times; the 5-95 % range of the simulated circles that did not end as
  needles, every size, stimulus and algorithm) and the noise's orientation. **So the theta and
  radialDeviation maps are coloured for circles too: read them, and sigmaRatio itself, only
  where sigmaRatio exceeds the level tools/prf_elliptical_recovery.py gives for circles with the
  stimulus and noise in question** (mask them with sigmaRatio at that level).
  **The other rfTypes keep exactly four overlays with the same values**: rfHalfWidth comes from
  the same hook, whose default is params[2] -- the fit's std pRF.m stores, the same double
  (test_overlay_specs, test_existing_rftypes_keep_their_four_overlays) --; and the driver as it
  was before 'gaussian-elliptical' (test_differential_against_the_source_before, which runs when
  MRPY_PRF_SOURCE_BEFORE names that source's src folder: the old source in a process of its own,
  which checks that it imported that source and that it has no 'gaussian-elliptical'), on copies
  of the same mini session -- 12 voxels of Raw scans 1 and 2 and their concatenation by
  concatTSeries' defaults --, gave the same d, analysis (params and every overlay), messages,
  warnings and saved files but the dates in seventeen runs, the quick prefit unless said: on Raw
  scan 1 'gaussian' with nelder-mead (saved), with levenberg-marquardt (two workers), with
  nelder-mead-bnd (verbose) and with nelder-mead-bnd and the full prefit; 'gaussian-hdr' with
  levenberg-marquardt (one worker, and on 8 voxels two); 'gaussian-css' with nelder-mead;
  'gaussian-diffs' and 'gaussian-divs' (verbose) with levenberg-marquardt; 'gaussian-DoG-CSS'
  prefit only (saved), prefit only with matlab=True (MATLAB's divNorm) and with
  levenberg-marquardt; 'divNorm' with levenberg-marquardt; 'gaussian-css' with
  levenberg-marquardt on 4 voxels (saved) and its Continue (the other 8 voxels, two workers,
  saveAnalysis' Merge into its file); on the concatenation 'gaussian' (saved) and
  'gaussian-DoG-CSS', both with levenberg-marquardt. Not covered there: nelder-mead and
  nelder-mead-bnd for the rfTypes but 'gaussian' ('gaussian-css': nelder-mead only), the prefit
  only and matlab=True but for 'gaussian-DoG-CSS', the full prefit but for 'gaussian', more than
  two workers, a base or ROI restriction. A 1-ulp change in rfHalfWidth or one more warning
  fails it.
* **Messages**, each once per run, at the end of prepare (mlr.warn, as the other warnings of
  prepare: the command window and the GUI's status bar; never from a worker or the install):
  when the run saves, `driver.ELLIPTICAL_SAVE_NOTE`, "(pRF) 'gaussian-elliptical' is mrPyTools'
  own model (pRF_elliptical), which MATLAB's pRFv2 does not have: MATLAB's pRFPlot (a voxel's
  figure) and its Continue cannot use the analysis this run saves (they run pRF_divNorm, its
  prfModel's catch-all, and stop); MATLAB loads it and shows its overlays" -- read from pRFv2's
  and mrTools' code, not run in MATLAB: pRFPlot on a voxel the analysis holds stops in
  pRF_divNorm's getFitParams (params(6) of five); on a voxel it does not hold, and Continue
  (pRF.m:153, pRFFit's first call), divNorm's setParams gives eight parameters and getRFModel an
  empty RF for the unknown rfType, at which the first model response stops; loading (viewSet
  newAnalysis: defaultReconcileParams, newOverlay), pRFPlotROI's circles of rfHalfWidth (the
  equal-area SD) and View/Modify Params (pRFGUI's read-only display) depend on no model. Then --
  last, the one the status bar keeps -- whenever the run fits, with every algorithm (not for a
  prefit-only run, whose fits are circles), `driver.ELLIPTICAL_NOISE_WARNING`, "(pRF)
  'gaussian-elliptical': noise elongates fitted pRFs, with every algorithm. Simulated circles of
  1-2 deg came back with median sigmaRatios of 1.06-3.8 (noise 0.5-1 times the signal, r2
  0.5-0.8), and up to three quarters of the pRFs of 1 deg or less as needles (a minor SD under
  one pixel, a sigmaRatio mostly of 10 to several hundred). Read sigmaRatio, theta and
  radialDeviation only where sigmaRatio exceeds what tools/prf_elliptical_recovery.py gives for
  circles with your stimulus and noise" -- followed by `driver.ELLIPTICAL_FLOOR_SENTENCE`, the
  user's default floor of 2026-12-03: "By default levenberg-marquardt and nelder-mead-bnd keep
  the minor SD at one stimulus pixel or more (the constraint dialog can lower that minimum), so
  that their needles end as ellipses with a minor SD of about one pixel; nelder-mead ignores
  constraints". The
  evidence (tools/prf_elliptical_recovery.py, 10,440 synthetic fits -- run before the floor
  existed: with it, levenberg-marquardt's and nelder-mead-bnd's needles end at one pixel instead
  of below it; the noise inflation stays -- with his stimuli's 0.15-deg
  pixels and pRFGUI's full prefit; synthetic bars in 8 directions, the same in the cardinal
  directions only, one of his bar runs, his concatenation of eight runs): noise-free, needles in
  1 of 1400 levenberg-marquardt fits, 0 of 1320 nelder-mead, 0 of 800 nelder-mead-bnd; with
  noise of 0.5-1 times the signal, circles of 1-2 deg came back with median sigmaRatios from
  1.06 (the concatenation, 2 deg, noise 0.5) to 3.8 (the 8-direction bars, 1 deg, noise 1), and
  needles -- a fitted minor SD under one pixel; their sigmaRatio's median 21, 72 % of them 10 or
  more, 99 % under 500 -- in 7 % (the concatenation) to 45 % (the 8-direction bars) of the fits
  of pRFs of 1 deg or less, up to 76 % for 0.5 deg at noise 1, under levenberg-marquardt and
  nelder-mead alike on the same voxels (577 and 616 of 2560 paired noisy fits; the same voxel a
  needle or not under both in 96 % of the pairs; the median sigmaRatios of 44 of the 80
  conditions within 1 % of each other, the others mostly nelder-mead's larger, where needles
  dominate). On the mini session's 12 real voxels (one wedge-and-ring run) levenberg-marquardt
  and nelder-mead (nelder-mead-bnd not tried) ended nearly every voxel elongated: sigmaRatio
  16-4486 at all 12 with levenberg-marquardt and the quick prefit, 1.6-8620 with nelder-mead;
  1.0-185 and 1.0-7200 with the full prefit. **No
  algorithm is recommended**: the run used to recommend levenberg-marquardt, from the fitting
  core's 84 noise-free fits with the quick prefit on 0.625-deg pixels, where nelder-mead's
  needles go away with the full prefit.
* **Continue and saveAnalysis' Merge**: a continued elliptical analysis fits its new voxels with
  pRF_elliptical, and Merge joins all seven overlays as it joins the four -- saveAnalysis matches
  the overlays by name (their type), and pRFMergeParams' overlay branch knows no names: the new
  run's value where it has one, the file's elsewhere. One analysis never mixes models (the
  checks of "An analysis keeps its model"): continuing a 'gaussian' analysis with rfType
  'gaussian-elliptical', or an elliptical one with 'gaussian', is refused before anything is
  computed, and Merge of another model's analysis into a file holding an elliptical one refuses
  (ModelMismatch), the file unchanged.
* **pRFGUI**: 'gaussian-elliptical' is the rfType popup's last choice, after MATLAB's seven in
  their order (`gui.PORT_ONLY_RF_TYPES`; the default stays 'gaussian'), and the row's help adds a
  sentence (`gui.ELLIPTICAL_HELP`): "gaussian-elliptical (mrPyTools' own: MATLAB's pRFv2 cannot
  fit it, and its pRFPlot and Continue cannot use the analysis) fits an elliptical gaussian with
  Conv_PRF_6's parameterisation (Silson et al. 2018, corrected), in degrees: x, y, rfWidth (the
  std along the minor axis), sigmaRatio (the major std over the minor, at least 1) and theta (the
  major axis' angle counter-clockwise from horizontal, in radians; its overlay in degrees). Noise
  elongates the fits, with every algorithm, and small pRFs (1 deg or less) often end as needles:
  read the shape only where sigmaRatio exceeds what tools/prf_elliptical_recovery.py gives for
  circles with your stimulus." (AFNI's own images agree since 2026-12-04: the AFNI reference
  below; the help still makes no claim about a screen's orientation, which depends on how a
  stimulus dataset is laid out.)
  tests/test_prf_reference.py's dialog-row test compares MATLAB's recorded choices with the
  port's: MATLAB's seven, then this one.
* **pRFPlot**: the title's first line adds the voxel's sigmaRatio and theta (degrees; MATLAB's
  sprintf 'NaN' for a circle), read from their overlays as the four, after rfHalfWidth --
  "[x y z] r^2=... polarAngle=... eccentricity=... rfHalfWidth=... sigmaRatio=1.85 theta=35.20
  gaussian-elliptical [x=... y=...]" --, MATLAB's line unchanged for the other rfTypes; the RF
  panel shows the model's RF, elliptical_rf at the voxel's parameters. For an analysis whose
  model has a shape -- the overlays sigmaRatio and theta among its extra_overlays
  (`prfplot.SHAPE_OVERLAYS`), held by the analysis for the scan -- pRFPlotROI draws each voxel's
  1-SD ellipse at its centre from the voxel's overlays alone, those of the scan pRFPlot was
  called for: semi-axes rfHalfWidth*sqrt(sigmaRatio) along theta and rfHalfWidth/sqrt(sigmaRatio)
  across -- at the install d.params' rfWidth*sigmaRatio and rfWidth (to rounding) --, so that a
  voxel pRFPlot fitted later (one d does not hold, or any voxel with Shift: the new values go
  into the overlays only, d keeps the old fit) shows its new shape; a NaN theta (a circle, or a
  voxel refitted with Shift and an rfType without a shape) gives the circle of rfHalfWidth; at
  plotCircle's points (`prfplot.plot_ellipse`; the area of MATLAB's circle of rfHalfWidth). The
  other rfTypes keep MATLAB's circles; the eccentricity panel plots rfHalfWidth, the equal-area
  SD. A voxel fitted now gets rfHalfWidth and the model's own overlays from the fit's model's
  `overlay_values` (for the model files params[2], MATLAB's fit.std); with Shift and another
  rfType asked, the shape overlays the fit's model does not have get NaN there.

**The AFNI reference (suite afniprf6) -- run by the user on 2026-12-04: the corrected model
agrees, the pre-2018 one is identified.** validation/afni_prf6_check.sh (a POSIX sh script; README.md, "Elliptical pRF: the AFNI
reference") runs AFNI's get_afni_model_PRF_6 (Conv_PRF_6 v1.2) and, where AFNI has it,
get_afni_model_PRF_6_BAD (the pre-2018 model) on a 101 x 101 stimulus for 14 designed parameter
sets (validation/afni_prf6_cases.txt); tests/test_prf_elliptical_afni.py compares AFNI's own
Gaussian images and time courses with the port's. His run (AFNI_26.3.14 'Philip the Arab',
macos_13_ARM_clang, his Mac; validation/reference_afniprf6.nii and .json) proves for the
corrected model: **AFNI's pixel -> (x, y) mapping is the expected one** -- x from the first pixel
index and y from the second, -1 + 2k/(n-1) (model_conv_PRF_6.c's wscale = 2/(nx-1)), inferred
from the circular cases alone (one of 16 candidates fits) --; **every Gaussian image is
elliptical_rf's** at AFNI's parameters converted to that grid, to AFNI's float32 rounding, theta's
sign and the major axis' direction included (the elliptical cases reject theta negated, the
major axis along y at theta 0 and the image transposed); and **every time course is the port's
stimulus product exactly** -- A times the RF summed over each frame's mask over the RF's sum,
demeaned (AFNI's arithmetic as the test transcribes it reproduces 1156 of AFNI's 1162 printed
values exactly and the rest to 1e-6). So 'gaussian-elliptical' computes exactly the ellipse of
Conv_PRF_6 v1.2, the model of Silson et al.'s correction, in AFNI's own (x, y) coordinates of the
stimulus image. Whether AFNI's +y is up or down on a screen depends on how a stimulus dataset is
laid out (model_conv_PRF_6.c's help recommends an LSA dataset, 'keeping L and S as negatives':
then +y would point down on the screen and AFNI's counter-clockwise theta be clockwise in visual
space): a reader comparing Silson et al.'s published angles with the port's (x right, y up)
must check that layout. Two things his first run taught: AFNI 26 prints only '-- have nt = N'
on stdout and the time course on stderr, after its messages, as one line 'result: ...' (the test
and the sidecar's counting read it there since 2026-12-04); and **get_afni_model_PRF_6_BAD
crashed** (exit 139, a segfault) after "** PRF: dset nt = 83, tslen = 144": the pre-2018 program
takes no NT and assumes 144 stimulus frames (AFNI added NT to get_afni_model_PRF_6 alone, 21 Jul
2020). Since the script's version 4 the pre-2018 runs get the 83 designed frames followed by 61
blank ones (exactly 144; the corrected model keeps its 83), and its stand-in programs reproduce
both the crash and AFNI 26's output, so that the permanent self-tests would have caught both.
**The pre-2018 model** (his run of version 4, 2026-12-04 08:29: all 28 runs succeeded; the suite
passes whole, 8 of 8; recorded in the manifest): its convention is the one expected from the v1.2
help -- the ratio along y at theta 0, rotating clockwise, half the cross term -- identified among
eight candidates from AFNI's own images and its time courses (the first 83 of its 144 values, up
to one scale and one offset). So the parameters it reported describe another ellipse than the one
it drew -- what the original 2018 analyses fitted, before Silson et al.'s correction re-ran them
with the fixed code. The ellipses measured from AFNI's images (second moments, in AFNI's units;
the requested sigma is the minor SD):

| case | requested sigma, ratio, theta | v1.2 drew | pre-2018 drew |
|---|---|---|---|
| e_t0 | 0.080, 2.50, 0.0 deg | 0.0800, 2.50, 0.0 deg | 0.0799, 2.50, -90.0 deg |
| e_tp4 | 0.070, 3.00, 45.0 deg | 0.0700, 3.00, 45.0 deg | 0.0793, 1.53, 45.0 deg |
| e_tm4 | 0.070, 3.00, -45.0 deg | 0.0700, 3.00, -45.0 deg | 0.0793, 1.53, -45.0 deg |
| e_t15 | 0.100, 2.00, 85.9 deg | 0.1000, 2.00, 85.9 deg | 0.1000, 1.99, 2.0 deg |
| e_small | 0.025, 1.60, 17.2 deg | 0.0250, 1.60, 17.2 deg | 0.0255, 1.50, 80.6 deg |
| e_oblique | 0.060, 2.00, 68.8 deg | 0.0600, 2.00, 68.8 deg | 0.0622, 1.70, 12.3 deg |
| afni_help | 0.050, 5.00, 22.5 deg | 0.0500, 4.99, 22.5 deg | 0.0526, 2.53, 76.7 deg |

(The large cases, whose Gaussians run off the image, are left out of the moments.) At theta 0 or
90 deg the pre-2018 model only turned the ellipse by 90 deg; elsewhere it also shrank the ratio
(3 at 45 deg drew 1.53) and moved the orientation. Without get_afni_model_PRF_6_BAD (a cmake
build of AFNI may not make it) the sidecar says so and the two tests of the pre-2018 model skip.
