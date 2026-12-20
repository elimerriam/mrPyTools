# Tutorial 7: Population receptive fields (pRF)

[Tutorial 6](06_retinotopy.md) read the visual field maps from the *timing* of each voxel's
response to wedges and rings. A *population receptive field* (pRF) analysis fits a model of the
voxel instead: the part of the visual field that drives the neurons in the voxel, as a position
and a size, from which mrPyTools predicts the voxel's whole time series given the stimulus that
was on the screen at every moment. The positions give the same kind of maps as corAnal's, polar
angle and eccentricity, and the sizes tell how much of the visual field each voxel sees.

This tutorial fits pRFs to the retinotopy runs of the session from tutorials
[1](01_new_session.md), [2](02_motion_compensation.md), [3](03_alignment.md) and 6. You will:

1. link every run to its stimfile, and check the links,
2. concatenate the four runs,
3. draw a region of interest (ROI) over the responding cortex,
4. fit the pRFs in it (**pRF Analysis (v2)** in the Analysis menu),
5. read the maps r2, polarAngle, eccentricity and rfHalfWidth, with a threshold on r2,
6. look at a voxel's fit with the interrogator pRFPlot,
7. compare the maps with tutorial 6's, and
8. read the maps in a script.

You can stop after step 8. "Going further" then makes an ROI from tutorial 6's coherence and runs
the fit from scripts, reads the fitted parameters themselves, and covers speed, the other pRF
models, the library of hemodynamic responses and continuing an analysis. "If something goes
wrong" and "About the numbers" come last. Allow about an hour; the fits of the example's ROI take
seconds.

The examples continue tutorial 6's session, `~/data/s012320261204`: four runs made by mgl's
retinotopy program (mglRetinotopy, run by `mglDoRetinotopy` with its default settings), wedges
clockwise (CW), wedges counter-clockwise (CCW), rings expanding and rings contracting. Each run has
168 frames of 1.5 s, the first 8 of them junk frames; the runs are motion-compensated (group
MotionComp) and aligned, and tutorials 1 and 6 copied their stimfiles into `Etc`. Use your own
session and names. The numbers quoted come from a stand-in of this session ("About the numbers").

> **If you know MATLAB mrTools:** this is the lab's pRFv2 plugin (gru/plugins/pRFv2: `pRF`,
> `pRFGUI`, `pRFFit`, `pRFPlot`), not mrTools' own Plugin/pRF, which mrPyTools does not port, on
> the path of mrTools' pRF tutorial: concatenate without shifting or reversing, fit, read the
> overlays and pRFPlot. The analysis is saved as MATLAB saves it and opens in MATLAB. The junk
> frames (step 2) and the stimulus' coordinates (step 4) give numbers that differ from MATLAB's,
> and pRFPlot numbers the y axis of its pRF the right way up (step 6); docs/differences.md, "pRF
> analysis (v2)", lists every difference.

## What a pRF model is

**The model** (Dumoulin and Wandell, 2008, NeuroImage 39:647). Each voxel's population receptive
field is a two-dimensional Gaussian in the visual field: its centre **x**, **y**, in degrees of
visual angle from the fixation point (x to the right, y upwards), and its size **σ**, the
Gaussian's standard deviation in degrees, called rfWidth among the fitted parameters, rfHalfWidth
as an overlay (although the half width at half maximum is 1.18 σ) and "RF half width" in
pRFPlotROI. For every frame, the model takes the stimulus image shown then (1 where the stimulus
was, 0 elsewhere), multiplies it by the Gaussian and adds up the product: how much of the pRF the
stimulus covered. That time course, the "neural" response, is convolved with a hemodynamic
response function (HRF; MATLAB's dialogs call it the HDR), by default pRFv2's canonical one, a
gamma function that peaks 4 s after a brief stimulus. The result is the predicted BOLD time
series. The fit puts the prediction through the same filtering as the data, scales it and adds an
offset to match the voxel's time series, and looks for the x, y and σ whose prediction matches
best.

**The fit** has two stages, because its optimizer, Nelder-Mead's simplex search by default, only
searches near where it starts. A *prefit* first computes the predictions of 7623 pRFs, centres on
a grid of 33 × 33 positions over the central 80 % of the stimulus' width and height with 7 sizes
for each, and takes the one that correlates best with the voxel's time series. The optimizer then
moves x, y and σ from there until the correlation stops improving.

**What it gives**, as four overlays: **r2**, the square of that correlation, the fraction of the
time series' variance that the scaled prediction accounts for; **polarAngle**, the direction of
the centre from the fixation point, in radians (0 to the right, π/2 up, ±π to the left, −π/2
down); **eccentricity**, the centre's distance from the fixation point, √(x² + y²), in degrees;
and **rfHalfWidth**, σ in degrees.

**How it differs from corAnal.** corAnal measures when in the stimulus cycle each voxel responds:
polar angle from the wedges' runs, eccentricity from the rings'. A pRF fit uses all runs at once,
has the hemodynamic delay in its model (the HRF), measures the size as well, and works with any
stimulus whose images are known (wedges, rings, bars, or a mixture), not only with periodic ones.
In exchange it needs the stimulus exactly: the images, and when each was on the screen. Those come
from the stimfiles.

## Before you start

You need the session as tutorial 6 left it: the runs motion-compensated (group MotionComp), and
tutorial 6's corAnal of the averages, whose coherence map step 3 uses to see where to draw (step 7
uses the polar angle and eccentricity maps of tutorial 6's step 7). The four stimfiles must be in
`Etc`: tutorial 1 copied the first, tutorial 6 the other three.

**Where to type.** As in tutorial 6, the mrLoadRet window keeps the terminal it was started from
busy: type the other commands in a second terminal, with the mrPyTools environment activated there
too (the tutorials' README, "Conventions"). Save each Python script in a folder outside the
session (your home folder, say) under the name given, and run it there with `python <name>`.

**An earlier Concatenation group.** If the session already has a Concatenation group (made in
MATLAB, or by a first try of step 2), step 2's concatenation goes in after its scans, as scan 2,
3, ..., while this tutorial's dialogs and scripts use scan 1. Delete the old group first (**Edit >
Group > Delete Group**, with Concatenation selected; its files stay in the `Concatenation`
folder), or give step 2's newGroupName another name and use it wherever the tutorial says
Concatenation. A pRF analysis left in the folder makes step 4 ask how to save ("Running step 4
again").

**Disk space.** The concatenation is one file of 32-bit numbers as large as the four runs without
their junk frames: about 2 GB for the example's 104 × 104 × 72 voxels and 640 frames.

## Step 1: link every run to its stimfile

The pRF analysis reads each run's stimulus from the stimfile *linked* to the run in group Raw;
the MotionComp and Concatenation groups find the links through the runs they were made from.
`mrpytools init` linked the first run in tutorial 1, the only stimfile `Etc` held then; corAnal
needed none. Link all four now, in a terminal, with no mrLoadRet window open on the session (a
window keeps the session in memory and would not see the links):

```sh
mrpytools set-stimfile ~/data/s012320261204
```

It lists the scans of group Raw (each with its `Volumes=168`), then the stimfiles of `Etc`, each
with the scan it is linked to, its start and end times and the number of volumes the stimulus
program counted (Numvols), proposes a stimfile for each scan not linked yet (the stimfiles in
order, one per scan) and asks "Enter association array or (y to accept current, q to quit):". The
stimfiles' lines read:

```text
261204_stim01.mat->1 Time: 04-Dec-2026 15:02:11 (End: 04-Dec-2026 15:06:24) Numvols: 168 Scan: 160
261204_stim02.mat->2 Time: 04-Dec-2026 15:08:40 (End: 04-Dec-2026 15:12:53) Numvols: 168 Scan: 160
261204_stim03.mat->3 Time: 04-Dec-2026 15:15:02 (End: 04-Dec-2026 15:19:15) Numvols: 168 Scan: 160
261204_stim04.mat->4 Time: 04-Dec-2026 15:21:30 (End: 04-Dec-2026 15:25:43) Numvols: 168 Scan: 160
```

Each stimfile counted 168 volumes, the scans' `Volumes=` (Scan, 160, is what is left after the 8
junk frames), and they started a few minutes apart in the order of the runs: the guess is right.
Type `y`; it says "(setStimfile) Saving stimfile association". [Tutorial 4](04_event_related.md),
step 1, explains the listing in full, its flags, and how to type another association. In the
window, the same dialog is **Edit > Scan > Set Stimfiles...**, and links changed there are used at
the next fit; **Edit > Scan > Info** shows the stimfiles linked to the current scan, all four for
the concatenation of step 2.

**Check what each run got.** A wrong link, the CW run's stimfile given to the CCW run say, gives
no error: the model then predicts the wrong time course, and the fits come out poor or wrong.
mglRetinotopy writes what it showed into the stimfile: `stimulus.stimulusType` (1 wedges, 2
rings, 3 bars) and `stimulus.direction` (−1 for clockwise wedges and contracting rings, +1 for
counter-clockwise wedges and expanding rings). This script prints them for each run, next to the
run's description. It opens the session read-only. Save it as `check_stimfiles.py` and run it:

```python
import os

from mrpytools.core.mlr import close_session, open_session
from mrpytools.core.view import new_view, view_get
from mrpytools.io.matfile import loadmat

kinds = {1: "wedges", 2: "rings", 3: "bars"}    # mglRetinotopy's stimulus.stimulusType

open_session("~/data/s012320261204", read_only=True)     # reads only: writes nothing
v = new_view()
for scan in range(1, 5):                        # the runs: scans 1 to 4 of group Raw
    description = view_get(v, "description", scan, "Raw")
    paths = view_get(v, "stimFileName", scan, "Raw")      # the stimfiles linked to it
    if not paths:
        print(f"scan {scan} ({description}): no stimfile linked")
    for path in paths:
        s = loadmat(path)
        stimulus, myscreen = s["stimulus"], s["myscreen"]
        print(f"scan {scan} ({description}): {os.path.basename(path)}, "
              f"{kinds.get(int(stimulus.stimulusType), 'other')}, "
              f"direction {int(stimulus.direction):+d}, {int(myscreen.volnum)} volumes")
close_session()
```

For the example it prints:

```text
scan 1 (wedges CW): 261204_stim01.mat, wedges, direction -1, 168 volumes
scan 2 (wedges CCW): 261204_stim02.mat, wedges, direction +1, 168 volumes
scan 3 (rings expanding): 261204_stim03.mat, rings, direction +1, 168 volumes
scan 4 (rings contracting): 261204_stim04.mat, rings, direction -1, 168 volumes
```

**What mrPyTools makes of a stimfile.** mglRetinotopy saved its masks (the wedges, rings or bars,
in degrees) and, for every volume, which mask was on the screen. The analysis draws each volume's
image again from them, without mgl, on a screen of a tenth of the display's width and height (80
× 60 pixels for the example's 800 × 600), 168 images per run, one per volume, junk frames
included, and labels each pixel with its position in degrees. Step 4 shows how to look at them.

> **If you know MATLAB mrTools:** mrPyTools draws the images in numpy as mgl 2 did (99.96 to
> 99.99 % of the pixels equal the 7T images MATLAB saved), also today's wedge masks, on which
> MATLAB's redraw stops; saved images are read with their coordinates moved to the pixels' centres
> (step 4); a link changed in the open window is used at the next fit, where MATLAB kept the old
> images until mrLoadRet restarted. docs/differences.md, "pRF analysis (v2)".

**Open the window.** The pRF analysis is a plugin, which the mrLoadRet window loads when it starts
if it is selected. Open the session:

```sh
mrpytools gui ~/data/s012320261204
```

If the Analysis menu has no item **pRF Analysis (v2)** after Correlation Analysis, choose **Edit >
Select Plugins**, tick **pRFv2** in the dialog "Choose plugins you wish to install", click OK, then
quit (**File > Quit**) and open the session again. The choice is saved in your preferences
(`~/.mrDefaults.mat`), which MATLAB mrTools shares: make it while MATLAB's mrLoadRet is closed,
since mrLoadRet writes its own preferences back when it quits. MATLAB's pRFv2 plugin, if you have
it, is then selected too.

## Step 2: concatenate the four runs

The fit uses all four runs at once: concatenating them joins them end to end into one scan of a
new group, Concatenation. Choose the **MotionComp** group and **Analysis > Concatenate Time
Series**. Its dialog, "Set parameters", is described in [tutorial 4](04_event_related.md), step 2:
keep its defaults (filterType Detrend and highpass, filterCutoff 0.01, percentSignal ticked) and
click **OK**, then OK in the list of scans, "Select Scans", which has all four selected (its last
entry, All, selects every scan at once). The line
"(mlrImageHeaderLoad) Ignoring associated mat file ... because is not a MLR header" in the
terminal is harmless (tutorial 4, step 2). When it is done the group popup lists
**Concatenation**, whose one scan holds the four runs without their junk frames, 4 × 160 = 640
frames. `mrpytools info`, in the second terminal, shows it near the end of its output (the
example's scans have 104 × 104 × 72 voxels):

```sh
mrpytools info ~/data/s012320261204
```

```text
  group 'Concatenation': 1 scan(s)
    1: 'Concatenation of MotionComp: [1-4]' 104x104x72, 640 frames
```

**Why the default filtering suits.** Before joining the runs, the concatenation removes each run's
linear trend and its drifts slower than 0.01 Hz (one cycle in 100 s), and divides each run by its
mean, so that the four runs share one unit and one amplitude fits them all. The stimulus repeats
every 24 s (0.042 Hz), far above the cutoff, so the filter keeps the responses, and the analysis
puts every prediction through the same detrending and filter (its applyFiltering row, step 4).
Without filtering (filterType None) the drifts stay in the data, where no prediction can follow
them.

**Why not tutorial 6's averages.** Their second runs were reversed in time and shifted: their frames
follow no stimfile's order, and the pRF analysis refuses them ("If something goes wrong"). The model
needs the runs as they were acquired. (An average of runs that showed exactly the same stimulus,
without shift or reversal, is allowed: the analysis checks that their stimfiles agree.)

**Junk frames.** Each run's stimfile covers all 168 volumes, the 8 junk frames too, while the
concatenation kept 160 frames of each run. The model of each run is computed from all its 168
images and convolved with the HRF; then the first 8 frames of the prediction are dropped (the
concatenation records how many it dropped from each run). So the prediction of the first frames
kept still holds the responses to what was shown during the junk frames, and, unlike corAnal, the
pRF analysis does not need the frames kept to hold whole cycles: any number of junk frames works,
as long as the concatenation dropped them. The first volumes of a run, before the scanner's signal
has settled, should still be junk frames.

> **If you know MATLAB mrTools:** MATLAB's pRF tutorial turns the junk frames off. MATLAB's model
> files disagree on them: `pRF_gaussian.m` drops none, so on this concatenation its prediction is
> NaN and every fit fails (r2 NaN). Here every model drops each run's `totalJunkedFrames`;
> `pRF(v, params, matlab=True)` keeps MATLAB's rules (docs/differences.md, "The junk frames the
> models drop").

## Step 3: draw an ROI over the responding cortex

The fit takes a fraction of a second per voxel and process: for the hundreds of thousands of voxels
of a whole scan, inside and outside the brain, hours ("Going further" gives numbers). Restrict it to
the voxels you care about with an ROI.

**Where to draw.** Tutorial 6's coherence map shows where the cortex follows the stimulus. Choose
the **Averages** group; if its corAnal is not shown, load it with **File > Analysis > Load**
(`Averages/corAnal/corAnal.mat`). Choose the overlay **co**; below **Clipping overlays**, choose
co, type 0.3 into the **Min** field and press Return (tutorial 6, step 5). For the base image, the
example uses the mean image of the first motion-compensated run, whose voxels are the runs'
voxels, so that each square on the slice is one voxel of the analysis: choose the **MotionComp**
group, scan 1, then **File > Base anatomy > Use current scan** (frame 0, the mean of all frames),
and choose the **Averages** group again. Go to an axial slice that cuts through the coloured
regions: slice 9 of the stand-in's 18, where both hemispheres' regions show.

**Draw.** Choose **ROI > Create > Polygon**. The dialog "Create a new ROI" asks for a name (type
`visual`), a colour and notes. Then click the corners of a polygon around one hemisphere's
coloured region, a voxel outside it all round, and press Return to finish it (Esc cancels; with
the default roiPolygonMethod preference a double-click on the last corner finishes it too). Until
then its corners can be changed: drag one to move it (the arrow keys move the corner under the
pointer by a screen pixel), drag an edge to pull a new corner out of it, and Backspace removes the
corner under the pointer (or else the last one). A click on the first corner closes the outline; a
drag that starts inside a closed outline moves all of it. The pixels the polygon would take are
tinted while you draw, and the right end of the status bar counts them (F hides the tint). On a
larger image the
outline is easier to place: a pinch on the trackpad, the wheel of a mouse and
**View > Zoom In** zoom in, also while you draw (a Magic Mouse scrolls as a trackpad does: hold
Command to zoom with it); a two-finger scroll, or a drag with Space held, moves the zoomed image,
and **View > Zoom to Fit** shows all of it again. For the other
hemisphere's region choose **ROI > Add > Polygon** and draw around it the same way. A polygon
covers the voxels of the slice you drew it on; to add the region on other slices, go to them and
use **ROI > Add > Polygon** again. Save the ROI with **File > ROI > Save selected ROI(s)**: it
goes into `ROIs/visual.mat`. The window shows it again when you next open the session, and
"Continuing an analysis" extends it.

The example's ROI is the two polygons on slice 9: 128 voxels, 72 of them responding. On an
anatomy as base you draw the same way, at the anatomy's finer resolution; the analysis then takes
the voxel of the runs that each of the ROI's voxels falls in.

## Step 4: fit the pRFs

Choose the **Concatenation** group, then **pRF Analysis (v2)** in the Analysis menu. Whenever the
group shows an analysis (any analysis, not only a pRF one: MATLAB's rule), a dialog "Continue
existing analysis?" comes first: leave continueAnalysis unticked and click OK ("Going further"
shows what continuing does). The new Concatenation group shows none yet.

### The dialog: "Set pRF parameters"

The rows, from the top (hover over a row for its help):

| row | meaning |
|---|---|
| groupName | the group analysed: Concatenation |
| saveName | the analysis' name, and its file's: `pRF` saves `Concatenation/pRFAnal/pRF.mat` |
| restrict | the voxels fitted: an ROI the window has loaded (the current ROI is on top: `ROI: visual`), the voxels a flat map or surface base covers, or None, every voxel of the scan |
| numWorkers | how many processes fit voxels at the same time: by default all the computer's cores, which the row's help names (or the number you chose last in this session). Any number gives the same results; fewer leave the computer more responsive |
| rfType | the model: gaussian, the pRF described above (the default). "Going further" describes the others |
| betaEachScan | fit a separate amplitude for each run. Leave it unticked |
| algorithm | the optimizer: nelder-mead (the default; it ignores the constraints), levenberg-marquardt or nelder-mead-bnd (both keep the parameters within the constraints) |
| defaultConstraints | keep the centre within the stimulus image and the size positive (for the two algorithms that use constraints). Unticked, a dialog asks for the constraints |
| prefitOnly | stop after the prefit: a quick, coarse map, its r2 that of the prefit's pRF ("How long a fit takes") |
| quickPrefit | a prefit of 196 pRFs instead of 7623: faster, with a higher risk that the optimizer stops at a poorer fit |
| nestedStart | (mrPyTools' own) for models that contain the Gaussian: also start the fit from the Gaussian's fit ("Going further"). auto by default |
| verbose | print a line for every prefit pRF and every voxel fitted in the terminal. Untick it for a shorter output |
| yFlipStimulus, xFlipStimulus | flip the stimulus images up-down or left-right: for a display seen through a mirror or flipped by the projector ("If something goes wrong") |
| timeShiftStimulus | shift the stimulus by whole frames. Leave it at 0 |
| dispStim, dispStimScan | the button **Display stimulus**, and the scan whose images it shows (after the table) |
| hrfType | (mrPyTools' own) canonical, pRFv2's gamma HRF set by the next rows, or GLMsingle library ("Going further") |
| timelag, tau, exponent | the gamma HRF: 1 s, 0.6 s, 6 by default |
| diffOfGamma | subtract a second, later gamma (an undershoot), set by the next four rows |
| amplitudeRatio, timelag2, tau2, exponent2 | the second gamma (with diffOfGamma) |
| dispHDR | the button **Display HDR** shows the HRF these rows give |
| saveStimImage | save the stimulus images into the stimfiles, to read them next time instead of drawing them again. Leave it unticked: it rewrites your stimfiles |
| recomputeStimImage | draw the images again even when a stimfile holds saved ones |
| applyFiltering | put each prediction through the concatenation's filtering (step 2). Keep it ticked |
| stimImageDiffTolerance | for averages of runs: the percentage of frames whose images may differ between the averaged runs' stimfiles |
| crossval | (in mrPyTools) cross-validate the fits across runs, to compare models by how well they predict runs they were not fitted on (MATLAB's pRF ignores this box). Leave it unticked |
| crossvalFolds | (mrPyTools' own, with crossval) the number of folds: 4 by default, at most the number of runs |
| crossvalFullFit | (mrPyTools' own, with crossval) also fit all runs together: the analysis' usual maps. Ticked by default |

Keep the defaults: rfType gaussian, algorithm nelder-mead. **Check that restrict reads `ROI:
visual`.** It offers only the ROIs the window has loaded; with none it reads None, which fits every
voxel of the scan, for hours. If it reads None, click Cancel, load the ROI with **File > ROI >
Load** (`visual`) and start again.

Before you start the fit, click **Display stimulus** to see what the model will be given. A window,
mlrVol, shows the stimulus images of the concatenation, the four runs one after the other: 672
images (4 × 168) of 80 × 60 pixels in the example, white where the stimulus was. Its view titled
Axial shows one image as it was presented, X to the right and Y up; the arrows of the Z field step
from image to image, and **Animate Z** plays them. Check each run against its description: in the
example the first run's wedge turns clockwise and the second's counter-clockwise, the third run's
rings expand and the fourth's contract. A run that moves the other way than its description says
is linked to another run's stimfile (step 1's check). The images are what the program drew on the
screen: if the subject saw the screen mirrored (through a mirror, or a projector that flipped it),
tick yFlipStimulus (mirrored up-down) or xFlipStimulus (left-right), and the model gets, and
Display stimulus shows, what the subject saw. **Display HDR** draws the HRF from 0 to 25 s.

Click **OK**. A list, "Choose scans", shows the group's scans with none selected: select the
concatenation (`1:Concatenation of MotionComp: [1-4] (...)`) and click OK.

### The fit

The fit runs in the background with a progress bar; Cancel stops it and saves nothing. The
terminal says what it does. Here it is on a computer with 4 cores, shortened: without the
separator lines of = signs, the line of each of the 7623 prefit pRFs (after the fourth line), the
lines of the voxels (after the seventh; one is shown) and two lines, near the end, about the voxel
the analysis' record of the HRF is taken from:

```text
(pRF) Running on scans Concatenation:1 (restrict ROI: visual)
(pRFFit) Using precomputed stim image
(pRFFit) !!! Fit constraints ignored for algorithm: nelder-mead (if you want to constrain the fits, then use: levenberg-marquardtnelder-mead-bnd) !!!
(pRFFit) Computing 7623 prefit model responses using 1 processors
(pRF) This computer has 4 cores; fitting with up to 4 processes
(pRF) Scan Concatenation:1 (restrict ROI: visual) running on 4 processor(s)
(pRF) Computing gaussian fits using nelder-mead for 128 voxels
Voxel  36/128: [10 12  9] r2=0.44 polarAngle= -19.1 eccentricity=   2.7 rfHalfWidth=   1.4
(pRF) Fitting 128 voxels took 2 sec 852 ms.
(pRF) Fitting for Concatenation:1 took in total: 4 sec 236 ms
(viewSet:newOverlay) Installing overlays for pRF
Saving /Users/you/data/s012320261204/Concatenation/pRFAnal/pRF.mat...done
```

The second line says that the images Display stimulus drew are used (without it: "(pRFFit)
Computing stim image"). The third is MATLAB's own line, its list of algorithms run together: with
nelder-mead the constraints are not used. The computer's line names your cores. When the fit ends,
the Analysis popup shows **pRF** with its four overlays, and **Analysis > View/Modify Params &
Recompute** shows the settings it was run with (it does not recompute: pRF analyses are run again
from the menu).

**Running step 4 again** with the same saveName asks how to save, after the fit: a dialog "pRF.mat
already exists" offers Merge (preselected), Rename or Overwrite. Merge puts the new fits in place
of the old ones of the same voxels and keeps the other old voxels; it is refused for the fits of
another model or of other settings. Rename asks for a new file name, Overwrite replaces the file.
Simplest: give each new fit its own saveName.

> **If you know MATLAB mrTools:** this is `pRFGUI` and `pRF` (parfor is a pool of processes here,
> sized by numWorkers). **The stimulus' coordinates differ:** pRFv2 labels the pixels from edge to
> edge of the display, stretching positions and sizes by N/(N−1): 80/79 (1.3 %) in x and 60/59
> (1.7 %) in y here, 0.8 % in x and 2.0 % in y on the lab's 7T stimuli. mrPyTools uses the centres
> of the pixels mgl drew (`matlab=True`: MATLAB's grid); docs/differences.md, "The stimulus'
> coordinates". MATLAB's **Display stimulus** shows the images upside down: pRFGUI flips them in y
> once more ("Flipping image in y dimension so that appears in mlrVol the way it was presented"),
> so a clockwise wedge turns counter-clockwise there (`matlab=True` keeps MATLAB's).

## Step 5: the maps

**r2.** Choose the overlay **r2**: dark red for the lowest value shown on the slice through orange
and yellow to white for the highest (the colours are stretched over the slice's values, so compare
voxels by clicking them rather than by their colours on different slices). In the stand-in, the
ROI's 72 responding voxels have r2 from 0.34 to 0.52, its 56 voxels without a response at most
0.02.

**What noise alone reaches.** A voxel without any response still gets some r2: the fit chooses,
among all positions and sizes, the pRF whose prediction best matches its noise. How much does not
depend on the noise's size (r2 is a correlation) but on how the noise is correlated from frame to
frame, the number of frames, the filtering and the model's flexibility. In the example's
concatenation of 640 frames, simulated noise reached r2 of about 0.01 on average, a few hundredths
at most ("About the numbers"). A few hundred simulated voxels say little about the highest r2 that
the hundreds of thousands of voxels without a response in a whole brain reach, and the HRF library
and the models with more parameters let noise reach higher r2. Look at your own voxels without a
response (outside the brain, or in a region the stimulus does not drive) to see what noise reaches
in your data.

**The threshold.** To keep only the voxels the model fits, below **Clipping overlays** choose r2,
type 0.1 into the **Min** field and press Return. With **Clip across overlays** ticked (it is, by
default), every overlay of the analysis is then drawn only where r2 passes it. 0.1 suits the
example's ROI, far above what its noise reached; do not carry it over to a whole brain, the HRF
library or the models with more parameters.

**polarAngle** is coloured with the hsv colormap from −π to π: red to the left (±π), yellow-green
down (−π/2), cyan to the right (0), blue-violet up (π/2). (Tutorial 6's polarAngle map runs from 0°
to 360°, red to the right: the same angles in other colours.) In the stand-in the left hemisphere's
block covers the right half of the visual field and the right hemisphere's the left half, polar
angle changing along x across each block.

**eccentricity** (copper, 0° to 15°) grows from the back of each block to its front. Only
eccentricities within the stimulus are measured: the stimulus never reached beyond its outer
radius, 11.25° in the example (the stimfile's `stimulus.maxRadius`), and centres beyond it belong
to voxels the stimulus barely drives.

**rfHalfWidth** (pink, 0° to 15°) grows with eccentricity, but the stand-in's sizes, 0.8° to 2.1°,
take only the darkest seventh of the colours. To see them, choose rfHalfWidth, open **Edit >
Overlay > Edit Overlay** and type `[0 3]` into overlayRange; or click voxels (step 6).

## Step 6: a voxel's fit (pRFPlot)

Tick **Plots > Interrogate Overlay**; for the pRF analysis' overlays the interrogator field at the
bottom of the window says pRFPlot. Click a voxel of the ROI. A graph window opens:

- At the top, the voxel's time series (black dots: the concatenation's 640 frames, the runs
  separated by dotted lines) with the model's prediction in red. The title gives the voxel, r2, the
  polar angle in degrees, the eccentricity, rfHalfWidth, the model, the centre's x and y, and on a
  second line the correlation of each run with the prediction. For voxel [10 12 9] of the example:
  "[10 12 9] r^2=0.44 polarAngle=-19.09 eccentricity=2.70 rfHalfWidth=1.39 gaussian [x=2.55
  y=-0.88]" and "0.63 0.65 0.69 0.69".
- At the right, the pRF on the stimulus' degrees, x to the right and y up as in the visual field
  (the axes' numbers are the pRF's x and y), and above it the HRF ("lag: 1.00 tau: 0.60").
- At the bottom, five consecutive stimulus images in grey with the pRF in red over them, drawn the
  same way: the frames under the grey rectangle in the time series. Move the mouse over the time
  series and the rectangle and the images follow it: the prediction rises when the stimulus covers
  the pRF, a few seconds later (the HRF's delay).

A good fit follows the time series' rises and falls in every run; a voxel without a response has a
flat or erratic prediction and a low r2.

> **If you know MATLAB mrTools:** MATLAB's pRFPlot draws the pRF and the stimulus images right side
> up but numbers their y axis upside down, from −h/2 at the top to +h/2 at the bottom: a pRF in the
> upper field sits next to a negative number (the title's x and y are right). mrPyTools numbers it
> upwards; `matlab=True` keeps MATLAB's.

A click on a voxel the analysis did not fit, outside the ROI, fits it there and then: the terminal
shows its prefit lines, pRFFit's own window shows the fit (not pRFPlot's), and the voxel's values
are added to the maps shown, not to the analysis' file. Shift-click a voxel to fit it again with
the dialog's settings asked anew; its values then replace the overlays' at that voxel (not saved
either).

When the voxel is inside a loaded ROI, a second window, pRFPlotROI, shows the ROI's voxels whose r2
passes the overlay's Min: their pRFs as circles of radius rfHalfWidth (darker for higher r2), their
centres, and rfHalfWidth against eccentricity with a line. The pRFs of a visual area grow with
eccentricity. The line is fitted to the voxels within 6° only, each weighted by its r2, and the
window gives no numbers for it: in the example it goes from 0.49° at the fixation point with a
slope of 0.21.

## Step 7: pRF and corAnal

The two analyses measure the same maps in different ways, so they should agree where both fit
well. This script compares, voxel by voxel, the pRF's polar angle and eccentricity with those of
tutorial 6's step 7 (the analysis `retinotopy` it saved in the Averages group; the averages and the
concatenation have the same voxels). It opens the session read-only. Save it as `compare_maps.py`
and run it:

```python
import numpy as np

from mrpytools.core.mlr import close_session, open_session
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.edit.filesave import load_analysis

cutoff = 0.1                            # r2 below it: left out (step 5)

open_session("~/data/s012320261204", read_only=True)     # reads only: writes nothing
v = new_view()


def overlay(name):
    """The map ``name`` of scan 1 in the current group's analysis."""
    return view_get(v, "overlayData", 1, view_get(v, "overlayNum", name))


view_set(v, "curGroup", "Concatenation")
load_analysis(v, "pRFAnal/pRF.mat")             # step 4's analysis
r2 = overlay("r2")
prf_angle = np.degrees(overlay("polarAngle")) % 360     # radians -> degrees, 0 to 360
prf_eccentricity = overlay("eccentricity")
view_set(v, "curGroup", "Averages")
load_analysis(v, "retinotopy/retinotopy.mat")   # tutorial 6's maps (its step 7)
cor_angle = overlay("polarAngle")
cor_eccentricity = overlay("eccentricity")
close_session()

both = (r2 >= cutoff) & np.isfinite(cor_angle) & np.isfinite(cor_eccentricity)
angle = (prf_angle - cor_angle + 180) % 360 - 180      # the shorter way round the circle
eccentricity = prf_eccentricity - cor_eccentricity
print(f"{both.sum()} voxels in both maps")
print(f"polar angle, pRF - corAnal: median {np.median(angle[both]):+.1f} deg, "
      f"90 % within {np.percentile(np.abs(angle[both]), 90):.1f} deg")
print(f"eccentricity, pRF - corAnal: median {np.median(eccentricity[both]):+.2f} deg, "
      f"90 % within {np.percentile(np.abs(eccentricity[both]), 90):.2f} deg")
```

For the example it prints:

```text
72 voxels in both maps
polar angle, pRF - corAnal: median +0.3 deg, 90 % within 4.4 deg
eccentricity, pRF - corAnal: median -0.18 deg, 90 % within 0.37 deg
```

The polar angles agree to a few degrees. corAnal's eccentricities are larger, by about 0.2°, and
the stand-in, whose truth is known, says which analysis is off: its pRF eccentricities are right on
average (median error 0.01°), corAnal's too large (median 0.13°). The reason is geometric, not the
hemodynamic delay. A ring that sweeps over a pRF covers more of the pRF's outer half than of its
inner half, because the ring's circumference grows with its radius; so the response peaks when the
ring is a little beyond the pRF's centre, by about σ²/(2 × eccentricity). On the stand-in's runs
without noise, corAnal's eccentricities come out 0.17° to 0.20° too large from 1.5° to 5.8° (the
median over the 288 responding voxels: 0.18°), and too small near the edge of the display, where
part of the pRF is never stimulated. The pRF model, fitted to the stimulus' images, has this
geometry in it. Where pRFs are large for their eccentricity, σ = 2° at 4° say, the formula gives
0.5°: differences of that size are normal. Much larger ones point to a problem in one of the
analyses (a wrong stimfile, a wrong shift in tutorial 6).

## Step 8: the maps in a script

For your own figures and statistics, the overlays are maps of the scan's size, NaN outside the ROI
fitted: r2, polarAngle (radians), eccentricity and rfHalfWidth (degrees). This script reads them,
as step 7's does, lists a few voxels and fits a line to the pRF size against eccentricity. Save it
as `prf_results.py` and run it:

```python
import numpy as np

from mrpytools.core.mlr import close_session, open_session
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.edit.filesave import load_analysis

cutoff = 0.1                            # r2 below it: left out (step 5)

open_session("~/data/s012320261204", read_only=True)     # reads only: writes nothing
v = new_view()
view_set(v, "curGroup", "Concatenation")
load_analysis(v, "pRFAnal/pRF.mat")             # step 4's analysis


def overlay(name):
    """The map ``name`` of scan 1 in the current group's analysis (NaN outside the ROI)."""
    return view_get(v, "overlayData", 1, view_get(v, "overlayNum", name))


r2, eccentricity, width = overlay("r2"), overlay("eccentricity"), overlay("rfHalfWidth")
angle = np.degrees(overlay("polarAngle"))      # radians -> degrees
close_session()

good = r2 >= cutoff                     # (NaN, outside the ROI, is never >= cutoff)
print(f"{np.isfinite(r2).sum()} voxels fitted, {good.sum()} with r2 >= {cutoff}")
for i, j, k in np.argwhere(good)[:3]:   # the first three, as indices counted from 0
    print(f"voxel [{i + 1} {j + 1} {k + 1}]: polar angle {angle[i, j, k]:.1f} deg, "
          f"eccentricity {eccentricity[i, j, k]:.2f} deg, width {width[i, j, k]:.2f} deg, "
          f"r2 {r2[i, j, k]:.2f}")
slope, intercept = np.polyfit(eccentricity[good], width[good], 1)
print(f"pRF width = {intercept:.2f} + {slope:.2f} x eccentricity (deg)")
```

For the example it prints:

```text
128 voxels fitted, 72 with r2 >= 0.1
voxel [7 10 9]: polar angle 75.1 deg, eccentricity 1.39 deg, width 0.74 deg, r2 0.44
voxel [7 11 9]: polar angle 71.0 deg, eccentricity 2.17 deg, width 0.93 deg, r2 0.40
voxel [7 12 9]: polar angle 78.9 deg, eccentricity 2.69 deg, width 1.00 deg, r2 0.44
pRF width = 0.54 + 0.19 x eccentricity (deg)
```

What the script uses:

- `np.argwhere(good)` lists the voxels where `good` is true, one row of three indices each,
  counted from 0: add 1 for the numbers the window shows.
- Its line takes every voxel above the cutoff, unweighted. pRFPlotROI's (step 6) takes only those
  within 6°, weighted by r2, so the two differ: 0.54 + 0.19 against 0.49 + 0.21 here.
- A line fitted to voxels chosen by their r2 in the same data is fine for a look, as here. For
  statistics, keep in mind that voxels chosen so are those whose noise happened to help the fit.

> **If you know MATLAB mrTools:** in MATLAB, `v = loadAnalysis(v, 'pRFAnal/pRF.mat')` and
> `r2 = viewGet(v, 'overlayData', 1, viewGet(v, 'overlayNum', 'r2'))`; `np.argwhere(good)` is
> `[i, j, k] = ind2sub(size(good), find(good))`, counting from 0.

**You can stop here.** You have fitted pRFs to the voxels of a region, read their maps and a voxel's
fit, and read the maps in a script. The sections below go further.

## Going further

### An ROI from tutorial 6's coherence, and the fit from a script

Drawing is slow for many slices. An ROI can also be made from a map: here the voxels whose
coherence was at least 0.3 in both of tutorial 6's averages. The script saves it as
`ROIs/coherent.mat`, which the window, if it is open, loads with **File > ROI > Load**. Save it as
`coherent_roi.py` and run it:

```python
import numpy as np

from mrpytools.core.mlr import close_session, open_session
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.edit.filesave import load_analysis
from mrpytools.roi.ops import new_roi, save_roi

threshold = 0.3                         # co at least this in both averages (tutorial 6, step 5)

open_session("~/data/s012320261204")
v = new_view()
view_set(v, "curGroup", "Averages")
load_analysis(v, "corAnal/corAnal.mat")         # tutorial 6's corAnal of the two averages
co = view_get(v, "overlayNum", "co")
wedges = view_get(v, "overlayData", 1, co)      # scan 1: the wedges' average
rings = view_get(v, "overlayData", 2, co)       # scan 2: the rings' average
i, j, k = np.nonzero((wedges >= threshold) & (rings >= threshold))   # counted from 0
coords = np.vstack([i + 1, j + 1, k + 1, np.ones(i.size)])          # numbered from 1
new_roi(v, name="coherent", xform=view_get(v, "scanSform", 1),
        voxel_size=view_get(v, "scanVoxelSize", 1), coords=coords)
saved = save_roi(v, "coherent")                 # ROIs/coherent.mat (None: not saved)
close_session()
if saved:
    print(f"ROI coherent: {i.size} voxels, saved in ROIs/coherent.mat")
else:
    print("ROIs/coherent.mat exists already and was kept: give the ROI another name to save it")
```

It prints `ROI coherent: 288 voxels, saved in ROIs/coherent.mat` for the example: the 288
responding voxels of all four slices, and no other (tutorial 6, step 5: voxels without a response
pass 0.3 in one average now and then, almost never in both). Run again, it keeps the existing file
and says so. The ROI holds the voxels of the scans; it shows on any base, like a drawn one.

The fit itself can run from a script too, for instance on a computer left to work overnight. This
one fits the ROI `coherent` with the dialog's defaults as a new analysis, `pRFcoherent`, saved
beside the first (in the window, **File > Analysis > Load** shows it:
`Concatenation/pRFAnal/pRFcoherent.mat`). The window may stay open; the script writes only the
analysis' file. Save it as `fit_coherent.py` and run it:

```python
from mrpytools.analysis.prf.driver import pRF
from mrpytools.core.mlr import close_session, open_session
from mrpytools.core.ui import configure_logging
from mrpytools.core.view import new_view, view_set
from mrpytools.roi.ops import load_roi

configure_logging(log_file=None)        # print the messages in the terminal

open_session("~/data/s012320261204")
v = new_view()
view_set(v, "curGroup", "Concatenation")
load_roi(v, ["coherent"])                       # ROIs/coherent.mat
params = pRF(v, justGetParams=1, defaultParams=1, scanList=[1])   # the dialog's defaults
params.saveName = "pRFcoherent"
params.restrict = "ROI: coherent"
params.pRFFit.verbose = 0               # no line for each prefit pRF and each voxel
pRF(v, params)
close_session()
```

`params` holds the dialog's rows under their names: groupName, saveName, restrict and numWorkers
in `params` itself, the rows from rfType down in `params.pRFFit` (`params.pRFFit.rfType`,
`params.pRFFit.algorithm`, ...). A second run with the same saveName merges its fits into the
file, as the window's Merge does ("Running step 4 again"): the terminal says "(saveAnalysis)
Merging with old analysis".

> **If you know MATLAB mrTools:** in MATLAB the fit is `v = loadROI(v, 'coherent');` then
> `[v, params] = pRF(v, [], 'justGetParams=1', 'defaultParams=1', 'scanList=1');`, the same two
> fields set, and `v = pRF(v, params);`. The ROI is `roi = makeEmptyROI(v);` with `roi.coords` and
> `roi.name = 'coherent'` set, then `v = viewSet(v, 'newROI', roi); saveROI(v, 'coherent');`.

### The fitted parameters

The overlays hold what the four maps show. The fits themselves are in the analysis' `d`, one per
scan: `d.params`, one column per voxel fitted (for the gaussian x, y and σ, rfWidth, in degrees),
in the order of `d.linearCoords`, the voxels' positions in the scan counted from 1 down the columns
(MATLAB's linear indices); `d.r`, the correlation of each run with the prediction, one row per
voxel; `d.paramsInfo.paramNames`, the parameters' names; `d.stim`, the stimulus images the fit
used; `d.concatInfo`, the concatenation's runs. This script lists three voxels' fits. Save it as
`prf_fits.py` and run it:

```python
import numpy as np

from mrpytools.core.mlr import close_session, open_session
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.edit.filesave import load_analysis

open_session("~/data/s012320261204", read_only=True)     # reads only: writes nothing
v = new_view()
view_set(v, "curGroup", "Concatenation")
load_analysis(v, "pRFAnal/pRF.mat")             # step 4's analysis
d = view_get(v, "d", 1)                         # its fits of scan 1
r2 = view_get(v, "overlayData", 1, view_get(v, "overlayNum", "r2"))      # step 8's map
close_session()

print("parameters:", ", ".join(np.ravel(d.paramsInfo.paramNames)))
x, y, width = np.asarray(d.params)[:3]          # degrees: one column per voxel fitted
voxels = np.unravel_index(np.ravel(d.linearCoords).astype(int) - 1, r2.shape, order="F")
r = np.asarray(d.r)                             # each run's correlation: one row per voxel
for n in np.flatnonzero(r2[voxels] >= 0.1)[:3]:         # the first three with r2 >= 0.1
    i, j, k = (int(c[n]) + 1 for c in voxels)
    print(f"voxel [{i} {j} {k}]: x {x[n]:.2f} y {y[n]:.2f} width {width[n]:.2f} deg, "
          f"runs {' '.join(f'{c:.2f}' for c in r[n])}")
```

For the example it prints:

```text
parameters: x, y, rfWidth
voxel [7 10 9]: x 0.36 y 1.34 width 0.74 deg, runs 0.58 0.59 0.73 0.72
voxel [7 11 9]: x 0.71 y 2.05 width 0.93 deg, runs 0.50 0.65 0.71 0.66
voxel [7 12 9]: x 0.52 y 2.64 width 1.00 deg, runs 0.56 0.65 0.70 0.72
```

> **If you know MATLAB mrTools:** `d = viewGet(v, 'd', 1)`; `np.asarray(d.params)[:3]` is
> `d.params(1:3,:)`, `np.unravel_index` with `order="F"` and one subtracted is `ind2sub`, and
> `np.flatnonzero` is `find` (Python's indices count from 0).

### How long a fit takes, and making it faster

The terminal's "(pRF) Fitting … voxels took …" tells how long your ROI took; a larger region takes
proportionally longer. For a first estimate on your computer, time a small ROI and multiply. As an
example of the scale, on the lab's Mac (Apple M1 Ultra, 20 cores) mrPyTools' benchmark
(tools/prf_bench.py, its record of 2026-12-03) fitted the Gaussian with nelder-mead at 45 ms per
voxel with one process and 8 ms with 20, on synthetic voxels of 108 frames. Each voxel takes
several times longer on a concatenation of a thousand frames or more, longer for models with more
parameters (divNorm many times longer), about twice as long with the nested start, and the HRF
library adds a prefit 20 times larger. A whole brain at 7T holds hundreds of thousands of voxels:
hours.

What helps:

- **Restrict** to the voxels you need, an ROI of the cortex or of the visual cortex; never None on
  a whole scan, which fits every voxel of the image, outside the head too.
- **numWorkers**: all the cores by default (the row allows no more). Each process fits voxels on
  its own, so the same results come out with any number.
- **quickPrefit** shortens the prefit (196 pRFs instead of 7623), which matters for small ROIs; the
  optimizer then starts further from the best fit and may stop at a poorer one.
- **prefitOnly** skips the optimizer: a coarse map in a fraction of the time, enough to see where to
  draw ROIs. Its r2 is the fit's r2 at the prefit's pRF, close to the full fit's and never above
  it: 0.335 to 0.519 on the example's responding voxels, against 0.339 to 0.525, and at most 0.017
  for those without a response.
- **Continue** ("Continuing an analysis", below) fits a large region in pieces.

> **If you know MATLAB mrTools:** pRFv2's cluster runner (pRFSplit, pRFRunSplits, mlrRunPRF) is not
> ported: numWorkers and Continue take its place, and the interrogator pRFFit fits single voxels.
> The optimizer's model is computed on the pixels the stimulus ever covers, the filtering as
> matrices: in the benchmark 2.2 to 2.7 times faster than MATLAB's way per voxel with one process,
> 1.4 to 1.6 times with 20, with the same fits within the optimizer's tolerance in voxels with
> signal. MATLAB's prefitOnly r2 on a concatenation is some ten thousand times smaller (3.2e-5 to
> 5.5e-5 on the example's responding voxels; `matlab=True` gives it); prefit-only analyses made
> before 2026-12-08 keep their old values, so do not continue one with today's.

### Other pRF models

The rfType row offers MATLAB's seven models and two of mrPyTools' own. Each fits x and y like the
Gaussian, and more:

| rfType | the model and its parameters |
|---|---|
| gaussian | the Gaussian: x, y, rfWidth (σ) |
| gaussian-hdr | the Gaussian, and the HRF's timelag and tau fitted for each voxel |
| gaussian-css | compressive spatial summation (Kay et al., 2013): the stimulus overlap raised to an exponent css (below 1: compressive) before the HRF |
| gaussian-diffs | a centre minus a wider surround Gaussian: surroundRatio (surround σ over centre σ), centerGain, surroundGain |
| gaussian-divs | the centre divided by 1 plus a surround: surroundRatio, surroundGain |
| gaussian-DoG-CSS | centre and surround each convolved with the HRF, weighted, summed and raised to an exponent (pRF_DoG_CSS.m): surroundWidth, centerAmplitude, surroundAmplitude, exponent |
| divNorm | divisive normalization (Aqil, Knapen and Dumoulin, 2021), the division after the HRF: centerWidth, surroundWidth, centerAmplitude, surroundAmplitude, actConst, divConst |
| gaussian-elliptical | (mrPyTools' own) an elliptical Gaussian (Silson et al., 2018): rfWidth (the minor axis' σ), sigmaRatio (major σ over minor, 1 for a circle), theta (the major axis' angle); three more overlays, sigmaRatio, theta and radialDeviation |
| divNorm-neural | (mrPyTools' own) divNorm with the division before the HRF, whose denominator stays positive while its surround gain and divisive constant do |

Every model has the four overlays (rfHalfWidth is the centre's σ; for the elliptical model the σ of
the circle of the same area). Models with more parameters need **levenberg-marquardt** or
**nelder-mead-bnd**, which keep the parameters within their constraints: with nelder-mead the HRF
parameters of gaussian-hdr, an exponent or a gain can run off to values that mean nothing. They
also take longer: try them on a small ROI first, each under a saveName of its own ("Running step 4
again": with `pRF`, Overwrite would replace step 4's fits).

**The nested start** (mrPyTools' own row, nestedStart). Every other model contains the Gaussian as a
special case: gaussian-css at exponent 1, gaussian-DoG-CSS at surround amplitude 0 and exponent 1,
the other surround and normalization models at surround gain 0, gaussian-hdr with the canonical
HRF, the elliptical as a circle. Yet its fit can stop in a local optimum below the Gaussian's. With
nestedStart on, each voxel is fitted as a Gaussian first, then the model from its usual start and
from the Gaussian's fit, and the better fit is kept: no voxel's fit ends below the Gaussian it
contains, for about twice the time. auto, the default, turns it on for divNorm-neural only (with
levenberg-marquardt or nelder-mead-bnd); MATLAB's models are fitted as MATLAB fits them, and
gaussian-elliptical without it.

**A model's extra parameters need care.** Choose gaussian-elliptical with nelder-mead-bnd in the
dialog and fit the ROI `visual` again under the saveName `pRFelliptical`. The stand-in's pRFs are
circles, yet the fitted sigmaRatio of its 72 responding voxels is 2.2 in the median and more than 5
in a tenth of them, while their r2 rose by at most 0.007 over the Gaussian's. That is noise, made
large by the stimulus: wedges and rings measure a pRF's width only along and across the radius, so
an ellipse elongated obliquely looks to them almost like a circle. An ellipse of sigmaRatio 2 at
45° to the radius predicts nearly the time course of a slightly larger circle (1 − r² of 0.0007 in
the median), where one along or across the radius differs 6 to 10 times more (0.007 and 0.0045).
Without noise the elliptical fits return the circles (sigmaRatio 1.000, r2 1.000000). Bars that
sweep in several directions measure the shape. Read a model's extra parameters only where they are
determined (for the elliptical model the terminal says how, at the start of the fit), and compare
models by how well they predict runs they were not fitted to (cross-validation across runs), not by
r2 on the data they were fitted to: a model with more parameters always fits the same data at least
as well.

> **If you know MATLAB mrTools:** 'gaussian-DoG-CSS' fits pRF_DoG_CSS.m here (MATLAB's pRFv2 fits
> divNorm for it) with a power that keeps the drive's sign, and levenberg-marquardt computes its
> model in double precision. MATLAB's pRFPlot and Continue cannot use analyses of mrPyTools' own
> models; the runs say so when they save.

### The HRF library

The canonical HRF is the same for every voxel, but real HRFs differ between voxels and regions.
With hrfType **GLMsingle library** each voxel's HRF is chosen from the 20 HRFs of GLMsingle's
library (Prince et al., 2022), derived from the Natural Scenes Dataset and ordered from the
earliest-peaking to the latest: the prefit is computed with each of the 20, the best pRF and HRF
together start the fit, and after the fit the 20 are checked again (a better one: the fit is done
once more with it). The analysis gets a fifth overlay, **hrfIndex** (1 to 20), and pRFPlot draws the
voxel's HRF ("HRF k of 20 (GLMsingle)"). timelag, tau, exponent and the second gamma's rows are not
used; gaussian-hdr, which fits its own HRF, cannot be combined with it. To try it, fit the ROI
`visual` again with hrfType GLMsingle library under the saveName `pRFlibrary`.

It costs memory and time: the prefit is 20 times larger, 390 MB for the example's 640 frames
(7623 pRFs × 20 HRFs × 640 frames × 4 bytes) and 0.76 GB for a concatenation of 1244 frames.
The stand-in's responses were made with the canonical HRF, and the library chose its HRF 7 or 8 for
every responding voxel of the ROI, with r2 within 0.01 of the canonical fit's; the voxels without a
response got any of the 20. Read hrfIndex only where r2 is high.

### Continuing an analysis

A large region can be fitted in pieces, and an ROI you extend need not be fitted again from the
start. Add slice 10 to the ROI `visual`: choose the **Averages** group, where co shows the coloured
regions (step 3), go to slice 10, draw **ROI > Add > Polygon** around each region and save the ROI
(**File > ROI > Save selected ROI(s)**). Then choose the **Concatenation** group, with the pRF
analysis shown, and **pRF Analysis (v2)** in the Analysis menu. In the dialog "Continue existing
analysis?", tick **continueAnalysis**, choose the analysis in continueWhich (`pRF`) and the voxels
in restrict (`ROI: visual`), and click OK. The run uses the analysis' own settings, fits only the
voxels it does not hold yet ("(pRF) Dropping 128 voxels that have been already computed", then 128
new ones), and saves them merged into `pRF.mat` ("(saveAnalysis) Merging with old analysis"): 256
voxels in the example. One analysis holds the fits of one model with one set of settings: merging
the fits of another model or of other settings into it is refused, with a message that says why.

## If something goes wrong

**The Analysis menu has no pRF Analysis (v2).** The plugin is not selected: step 1, "Open the
window".

**"(pRFFit) No stimfile linked to scan …"**, or a message beginning "(pRFFit) This scan is a
concatenation of 4 runs, but ..." that names the runs: a run of the concatenation has no stimfile,
or two. Link one stimfile to each run in group Raw (step 1, with the window closed); there is no
need to concatenate again.

**"(pRFGetStimImageFromStimfile:checkStimfile) The stimfile does not appear to have been created by
mglRetinotopy"**: a run is linked to the stimfile of another experiment, whose stimulus the
analysis cannot draw. Link the run to its retinotopy stimfile (step 1's check).

**"(pRFFit) Data length of … for scan … (concatNum:…) does not match stimfile length …"**: a run's
frames do not pair with its stimfile's volumes less its junk frames: a stimfile of another run, a
scanner stopped before the stimulus program (or the other way round), or frames left out at the
end of a run (an nFrames smaller than the run's frames less its junk frames: tutorial 1). That
run's model is then resampled from the time 0, before the stimulus' first image, so it is NaN,
and the filtering spreads the NaN over the run: every voxel's r2 is NaN. (For the runs after the
first, the "data length" printed is where the run ends in the concatenation: MATLAB's message.)
Check the links and the volumes (step 1; tutorial 4, "If something goes wrong", explains how to
find out what happened to a stimfile).

**The fit announces hundreds of thousands of voxels** ("(pRF) Computing … fits using … for …
voxels": all 778752 of the example's 104 × 104 × 72) and would run for hours: restrict was None,
every voxel of the scan. Cancel it, load the ROI and check restrict (step 4).

**The fits are poor everywhere** (low r2 in the responding cortex, corAnal's coherence fine): a
wrong stimfile for some run (step 1's check), a stimulus program whose timing does not match the
runs, or a filter that removed the responses (a filterCutoff above the stimulus' frequency). A run
whose correlations (the second line of pRFPlot's title) are much lower than the others' points at
that run.

**Display stimulus shows the wrong motion**: a run's wedge turns the other way than its description
says, its rings contract where the description says expanding, or the two wedge runs turn the same
way. That run is linked to another run's stimfile: step 1's check prints each run's direction.
(With yFlipStimulus or xFlipStimulus ticked every wedge turns the other way than its description
says: the flip mirrors the images, as the mirror did for the subject.)

**The polar angles are mirrored** (the left hemisphere's map in the left visual field) **or upside
down**: the subject saw the display through a mirror, or the projector flipped it. Fit again with
xFlipStimulus or yFlipStimulus ticked. Each hemisphere sees the opposite half of the visual field,
and the upper visual field lies below the calcarine sulcus: compare with the anatomy.

**r2 is NaN for some voxels**: "(pRFFit) Nan found in tSeries for voxel … Abandoning fit" for voxels
without data in some frames (at the edges of the volume, which motion compensation could not fill:
tutorial 4, step 4); their other maps are NaN too, so they do not show. **For every voxel**: a run
whose frames do not pair with its stimfile ("Data length", above), or MATLAB's rules
(`matlab=True`), with which the gaussian's model of a concatenation of runs with junk frames is NaN
(step 2).

**r2 is 0 for some voxels**: voxels without a response whose fit ended where the prediction is
flat, a pRF outside the stimulus or smaller than a pixel of the stimulus image: the model explains
nothing, and the threshold on r2 hides them. (MATLAB computes 0/0 there, up to rounding: NaN on
some computers, and mrTools lets a NaN through a threshold, so in MATLAB such a voxel can show with
its polar angle.)

**"(pRF) No voxels to analyze with current restriction"**: the ROI chosen in restrict has no voxel
in the scan (an empty ROI, or one drawn on a base of another session), or a base chosen in
restrict is not loaded.

**"Analysis … not found."** when a script loads `pRFAnal/pRF.mat` or `retinotopy/retinotopy.mat`:
step 4 has not saved the pRF analysis in the Concatenation group, or tutorial 6's step 7 has not
saved its maps in the Averages group, or the script set another group.

**The window asks whether to overwrite `mrSession.mat`**: links were saved by a terminal command
(step 1) while the window had the session open. Overwrite would remove them: Cancel, quit the
window (**File > Quit**) and open the session again.

**"(pRFFit) Component scan … has a shiftList that is non-zero (…). pRFFit does not handle non-zero
shifts in averages."** (or "... has a reverseList that is non-zero ..."): you chose one of tutorial
6's averages, whose runs were shifted and reversed. Fit the concatenation of the runs (step 2).

**"pRF analysis (v2): not run -- the session is open read-only"**: the window was opened with
`--read-only`, in which nothing is written into the session. Open it without.

## About the numbers

The numbers this tutorial shows were computed by the test suite (tests/test_tutorial_prf.py and
tests/test_tutorial_prf_further.py) on tutorial 6's stand-in of this session: a slab of
28 × 24 × 18 voxels of 3 mm in which two blocks of 6 × 6 × 4 voxels respond, each voxel with a
known Gaussian pRF between 1.5° and 8.1° from the fixation point, of size 0.5° + 0.2 ×
eccentricity, its response made with the model this tutorial fits, plus noise that is independent
from frame to frame and from voxel to voxel. Voxel coordinates are the stand-in's; its scans are
smaller than the example's 104 × 104 × 72 voxels.

- **Against the truth** (step 5): the responding voxels' fitted centres come within 0.8° of the
  true ones and their sizes within 0.9°; on the same runs without the noise they would come within
  0.03° and 0.06°, the small difference that remains coming from motion compensation's resampling,
  which mixes a little of each voxel's neighbours into it.
- **Step 6's voxel** [10 12 9] has the true pRF polar angle −15°, eccentricity 2.94°, size 1.09°:
  the fit's differences are the noise's. pRFPlotROI's line (0.49° + 0.21 × eccentricity) and
  step 8's (0.54° + 0.19 × eccentricity) estimate the truth, 0.5 + 0.2 × eccentricity.
- **Noise alone** (step 5): 200 series of noise, independent from frame to frame and processed as
  the concatenation processes the data, fitted with this analysis' settings, reached r2 of 0.008 on
  average; 9 in 10 stayed below 0.015, the highest reached 0.025. With a correlation of 0.3 between
  neighbouring frames, the average rose to 0.013, 9 in 10 stayed below 0.023 and the highest reached
  0.044. Two hundred series describe the noise to about one voxel in 200.

## What's next

The pRF maps, like corAnal's, show best on the cortical surface and on flat maps, where the
boundaries between visual areas are drawn along the reversals of polar angle: a later tutorial
covers surfaces and flat maps.
