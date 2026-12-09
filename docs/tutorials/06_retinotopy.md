# Tutorial 6: Retinotopy with corAnal

Each early visual area of the cortex holds a map of the visual field: neighbouring points of the
field are seen by neighbouring points of the cortex. *Retinotopic mapping* measures those maps.
This tutorial analyses the classic design, *phase-encoded* (or *travelling-wave*) retinotopy (Engel
et al., 1994, Nature 369:525; Sereno et al., 1995, Science 268:889; a review: Wandell, Dumoulin and
Brewer, 2007, Neuron 56:366). The subject looks at a cross at the centre of the screen, doing a
small task on it, while a stimulus moves slowly and periodically through the visual field: a wedge
that rotates around the cross maps *polar angle* (the direction from the fixation point), a ring
that expands from it maps *eccentricity* (the distance from it). A voxel responds once per cycle,
when the stimulus passes the part of the field it sees, and *when* in the cycle it responds (its
*phase*) tells where that part of the field is. mrTools' *correlation analysis*, corAnal, measures
for every voxel the response at the stimulus' frequency: how strong it is, when it comes, and how
much of the voxel's time series it accounts for. mgl's `mglDoRetinotopy` runs such an experiment,
calling `mglRetinotopy` once per run: wedges clockwise (CW), wedges counter-clockwise (CCW), rings
expanding, rings contracting.

You will:

1. run corAnal on the single runs, to see them and to measure what the averaging needs,
2. choose by how much to shift the reversed runs,
3. average the runs in pairs, one of each pair reversed in time,
4. run corAnal on the averages,
5. read its maps (co, amp and ph) on slices, with a threshold on co,
6. look at a voxel's response with the interrogator corAnalPlot, and
7. turn the phases into maps of polar angle and eccentricity in a script, and show them.

At the end you'll find steps 1, 3 and 4 as a script, what to do when something goes wrong, and
how the numbers shown were made. Allow about an hour; the computing takes a few minutes at most.

The examples continue tutorial 1's session, `~/data/s012320261204`, as tutorials 2 and 3 left it:
four runs made by `mglDoRetinotopy` with its default settings (in the order above), each 168
frames of 1.5 s, the first 8 of them junk frames; the runs motion-compensated (group MotionComp)
and aligned to the subject's canonical volume. Use your own session and names. The numbers quoted
come from a stand-in of this session ("About the numbers", at the end).

> **If you know MATLAB mrTools:** this is mrTools' retinotopy tutorial (`averageTSeries`, `corAnal`
> with its overlays co, amp and ph, the interrogator `corAnalPlot`), with the same files. Its shift
> of 2 frames on every scan does not suit today's mglRetinotopy: step 2 says why, and what to use.

## What corAnal computes

**One cycle.** mglRetinotopy's wedge is a quarter of a disc (90°) that steps around the fixation
point by 22.5° at every frame, a full turn in 16 frames: one *cycle* of 24 s at a frame period of
1.5 s. Its ring steps outwards in the same way, 16 rings per cycle. A run shows 10 cycles after an
initial half cycle, 168 frames in all. The half cycle lets the responses settle; its 8 frames are
the run's junk frames, and the 160 frames analysed hold exactly 10 cycles.

**The stimulus' frequency.** A voxel that responds to the stimulus follows it: its time series
repeats every 16 frames, 10 times. corAnal takes each voxel's time series without the junk frames,
divides it by its mean and removes its slow drifts (converting it to percent signal change), and
splits it into sinusoids by a Fourier transform, one per frequency from 1 to 80 cycles per run (80
is half the number of frames, the fastest possible). It looks at the one of 10 cycles per run, the
stimulus' frequency:

- **amp**, its amplitude: half the peak-to-trough swing of that sinusoid, in percent signal
  change;
- **ph**, its phase, an angle from 0 to 2π (a cycle of 16 frames is 2π, a frame π/8). corAnal fits
  the sinusoid as a sine (the default), and ph is where in the cycle that sine rises through zero;
  the fitted response peaks a quarter of a cycle (4 frames) later;
- **co**, the *coherence*: the amplitude at the stimulus' frequency divided by the square root of
  the sum of the squared amplitudes at all frequencies. It is 1 for a time series that is a pure
  sinusoid at the stimulus' frequency and close to 0 for one that does not follow the stimulus.
  For noise alone, its amplitude is spread over the 80 frequencies and co is about
  1/√80 ≈ 0.1; step 5 says how far above that chance alone takes it.

So the analysis works only when the frames analysed hold a whole number of cycles, and that
number, **ncycles**, is the one setting you must give it: 10 here.

**The phase is time, and time is position.** The wedge passes a voxel's part of the visual field
at one moment of each cycle, so the phase of the wedges' runs measures polar angle, and the phase
of the rings' runs eccentricity. But the response comes a few seconds after the stimulus: the
*hemodynamic delay*, about 4 to 6 s, which differs between voxels and adds to every phase.
Averaging the runs in pairs (steps 2 and 3) replaces each voxel's own delay by one delay, the same
for every voxel and known from the averaging, which step 7 subtracts.

## The stimulus' timing

mglRetinotopy begins each run in the middle of a cycle. Its first trial shows the second half of a
cycle in 7 steps, on volumes 1 to 7, and its 10 cycles of 16 steps begin at volume 8. The 8 junk
frames end one volume later, so the 160 frames analysed (volumes 9 to 168) begin one step into a
cycle. This *lead* of one step matters twice. At the first frame analysed, the CW wedge has made
one step of its cycle (step 7). And reversed in time, a CCW run shows at every frame the wedge the
CW run showed two frames earlier, since the lead counts once from each end of the run; the
contracting rings' run, reversed, is likewise an expanding run two frames behind the real one
(step 2). "Before you start" reads the timing from your stimfiles.

## Before you start

You need the session as tutorial 3 left it: the runs motion-compensated (group MotionComp) and, to
show the maps on the canonical volume, aligned. corAnal does not read stimfiles, but this tutorial
does, below and in step 7. If you copied only the first run's stimfile into `Etc` in tutorial 1,
copy the others now, one file per command, keeping their names (the next tutorial's pRF analysis
reads them too, linked to their runs as tutorial 4, step 1, shows):

```sh
cp -n ~/stimfiles/261204_stim02.mat ~/data/s012320261204/Etc/261204_stim02.mat
cp -n ~/stimfiles/261204_stim03.mat ~/data/s012320261204/Etc/261204_stim03.mat
cp -n ~/stimfiles/261204_stim04.mat ~/data/s012320261204/Etc/261204_stim04.mat
```

**Where to type.** The mrLoadRet window keeps the terminal it was started from busy. Type the other
commands in a second terminal, with the mrPyTools environment activated there too (the tutorials'
README, "Conventions"). Save each Python script in a folder outside the session (your home folder,
say) under the name given, and run it there with `python <name>`.

**Check the stimfiles.** This script prints each stimfile's stimulus, its direction (mglRetinotopy's
-1 is CW for wedges and contracting for rings, +1 CCW and expanding), the volumes it counted and
the volume its whole cycles begin at. Save it as `retinotopy_stimfiles.py`:

```python
import os

from mrpytools.analysis.stimvol import get_task_parameters
from mrpytools.io.matfile import loadmat

etc = os.path.expanduser("~/data/s012320261204/Etc")
for name in ("261204_stim01.mat", "261204_stim02.mat", "261204_stim03.mat", "261204_stim04.mat"):
    s = loadmat(os.path.join(etc, name))
    stimulus = s["stimulus"]
    kind = {1: "wedges", 2: "rings"}[int(stimulus.stimulusType)]
    trials = get_task_parameters(s["myscreen"], s["task"][0, -1])[0]   # mglRetinotopy's task
    first_cycle = int(trials.trialVolume.flat[1])                       # its second trial
    print(f"{name}: {kind}, direction {int(stimulus.direction):+d}, "
          f"{int(s['myscreen'].volnum)} volumes, cycles from volume {first_cycle}")
```

For the example it prints:

```text
261204_stim01.mat: wedges, direction -1, 168 volumes, cycles from volume 8
261204_stim02.mat: wedges, direction +1, 168 volumes, cycles from volume 8
261204_stim03.mat: rings, direction +1, 168 volumes, cycles from volume 8
261204_stim04.mat: rings, direction -1, 168 volumes, cycles from volume 8
```

Each stimfile should be the run its scan's description says, counting as many volumes as the run
has frames. With J junk frames and cycles from volume c, the lead is J + 1 - c steps: 1 here.

**An earlier Averages group.** If the session already has an Averages group (made in MATLAB, or by
a first try of step 3), step 3's averages go in after its scans, as scans 3, 4, ..., while this
tutorial's scripts read scans 1 and 2. Give them a group of their own (step 3's **ave group**: New;
in a script, `params.aveGroupName`) and use its name wherever the tutorial says Averages. Likewise,
if your MotionComp group holds more runs, use your scan numbers where the tutorial uses 1 to 4
(`mrpytools info` lists them).

Open the session:

```sh
mrpytools gui ~/data/s012320261204
```

To see the maps on the subject's anatomy, load the canonical volume with **File > Base anatomy >
Load** (`~/data/freesurfer/s0123/surfRelax/s0123_mprage_pp.img`, as in tutorial 3, step 6), or
the session anatomy, `Anatomy/anat_t1.nii`.

## Step 1: corAnal of the single runs

Choose the **MotionComp** group in the group popup, then **Analysis > Correlation Analysis**.

### The dialog: "corAnal: MotionComp"

The dialog is a table with one row per scan of the group:

| column | meaning |
|---|---|
| Scan | the scan's number and description |
| (Re-)compute | analyse this scan. A scan left unticked keeps the results it has from an earlier run of corAnal (none at first) |
| # cycles | ncycles: the number of stimulus cycles in the frames analysed, 10 here. It starts at 0, and a scan with 0 is skipped |
| detrend | how slow drifts are removed: Highpass (the default; below), Linear, Quadratic (a straight line or a parabola fitted and removed) or None |
| spatialnorm | Divide by mean (the default): each voxel's time series is divided by its mean, so that amp is in percent signal change. None leaves the scanner's units |
| trigonometricFunction | Sine (the default) or Cosine: whether ph is the phase of a sine or of a cosine. Keep Sine: the ph of the two differs by a quarter of a cycle |

Tick **(Re-)compute** and type 10 into **# cycles** in the first row, select that row, and click
**Copy selected row to all scans**: every scan gets the first one's settings. Click **OK**.

The default detrend, Highpass, subtracts from each time series a smoothed copy of itself: two
running means over one stimulus cycle (16 frames here, the frames divided by ncycles), which leave
out the stimulus' frequency and its harmonics but keep drifts slower than a cycle. It needs the
right ncycles too: with a wrong one it takes out part of the response.

corAnal runs in the background with a progress bar. Then the Analysis popup shows **corAnal**, and
the **Overlays** list its three overlays, **co**, **amp** and **ph**, one map of each per scan.
The analysis is saved in `MotionComp/corAnal/corAnal.mat`. Running corAnal again on this group
shows the table with the analysis' last settings, the scans computed then ticked again: scans you
leave ticked are computed again, the others keep their maps.

In the stand-in, co is 0.61 on average in the responding voxels of each run and about 0.1
elsewhere. Each run already shows its map, but with the hemodynamic delay in its phase: the CW and
the CCW runs give different phases for the same voxel (the wedge turns the other way), and so do
the expanding and the contracting runs.

> **If you know MATLAB mrTools:** MATLAB's corAnalGUI shows one scan at a time, with arrows to
> step through the scans and a Copy button; here the scans are the rows of one table, with the
> same settings and the same results (`corAnal` with `corAnalReconcileParams` and
> `corAnalMergeParams`).

## Step 2: by how much to shift the reversed runs

**Why reverse.** In a CW run a voxel responds a few seconds after the wedge has passed its part of
the field; by then the wedge has turned on, so the run's phase puts the voxel too far clockwise.
Reversed in time, the CCW run turns clockwise too, but its responses come *before* the wedge
passes, by as much: it puts the voxel too far counter-clockwise. The two runs err by the same
delay in opposite directions, so in their average each voxel's own delay cancels, leaving one
delay that depends only on how the runs were lined up. Average Time Series lines them up by a
circular *shift* of the reversed run (frames moved past the end come back at the start, keeping
whole cycles), made before the reversal: a shift of s frames moves the reversed run's responses s
frames *earlier*. In frames of the CW run, with a delay of d frames:

| | CW run | CCW run, reversed | reversed, shifted by s |
|---|---|---|---|
| the wedge passes the voxel's field | p | p + 2 | p + 2 − s |
| the response peaks | p + d | p + 2 − d | p + 2 − d − s |

(the 2 frames are the stimulus' timing). The two responses peak together when s = 2 − 2d: for a
delay of 3 frames (4.5 s), s = −4. The rings are the same, with the contracting run reversed.

**What the average holds.** A voxel with a delay of its own, d<sub>v</sub>, responds
d<sub>v</sub> frames after the wedge in the CW run and 2d − d<sub>v</sub> frames after it in the
shifted reversed run, so their average peaks d frames after the wedge, whatever d<sub>v</sub>: the
average's phase is the CW run's phase for the delay the shift assumes, d = (2 − s)/2 frames, in
every voxel. A voxel whose delay is D frames away from d keeps its phase but loses amplitude, its
two responses peaking 2D frames apart: the average keeps cos(πD/8) of their amplitude, 0.92 for a
delay one frame (1.5 s) away from d, 0.71 for two frames, nothing for four. Hence the shift should
match the typical delay. The slices of a frame are acquired one after another, which makes a
voxel's delay look shorter by its slice's place in the frame: up to half a frame either way from
the middle slice, a part of each voxel's own delay that costs at most 1 - cos(π/16), 2 %, of its
amplitude.

**Which shift.** Standard models of the hemodynamic response put its delay at this stimulus'
frequency between about 3 frames (4.6 s: Glover's model, and pRF's canonical one) and 3.8 frames
(5.6 s: SPM's double gamma, the GLM's default), that is shifts of -4 to -5.5; with slice timing and
the subject's own response, expect between about -3 and -6.5 at a frame period of 1.5 s. If you
only use the window, take `-4` and check it in step 4. Better, measure it from the single runs'
phases of step 1: a sine of phase ph, shifted by s frames and then reversed, has the phase
−ph − π − (1 + s)π/8 (160 frames being 10 whole cycles), the CW run's phase when s = −1 −
(ph<sub>CW</sub> + ph<sub>CCW</sub> + π)·8/π. This script averages that over the voxels that follow
the stimulus well in both runs (co at least 0.3: step 5). It opens the session read-only, so the
mrLoadRet window may stay open. Save it as `retinotopy_shift.py` and run it:

```python
import numpy as np

from mrpytools.core.mlr import close_session, open_session
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.edit.filesave import load_analysis

open_session("~/data/s012320261204", read_only=True)     # reads only: writes nothing
v = new_view()
view_set(v, "curGroup", "MotionComp")
load_analysis(v, "corAnal/corAnal.mat")         # step 1's analysis, in the group's folder


def overlay(name, scan):
    """corAnal's map ``name`` (co, amp or ph) for a scan of the group."""
    return view_get(v, "overlayData", scan, view_get(v, "overlayNum", name))


step = np.pi / 8                    # a frame, in radians of phase: a cycle is 16 frames
for name, forward, backward in (("wedges", 1, 2), ("rings", 3, 4)):
    good = (overlay("co", forward) >= 0.3) & (overlay("co", backward) >= 0.3)
    total = overlay("ph", forward) + overlay("ph", backward)
    mean = np.angle(np.mean(np.exp(1j * total[good])))     # the voxels' mean, as an angle
    shift = (-1 - (mean + np.pi) / step + 12) % 16 - 12    # between -12 and 4 frames
    print(f"{name}: shift {shift:.1f} frames ({good.sum()} voxels with co >= 0.3 in both runs)")
close_session()
```

For the example it prints:

```text
wedges: shift -4.1 frames (288 voxels with co >= 0.3 in both runs)
rings: shift -4.1 frames (288 voxels with co >= 0.3 in both runs)
```

so the shift is -4, as derived: the stand-in's responses have a delay of 3.05 frames (4.6 s).
Round to whole frames (Average Time Series shifts by whole frames only). Shifts 16 frames apart
make the same average but give step 7 delays 8 frames apart: the script prints the shift between
-12 and 4, a delay between -1 and 7 frames. Both pairs should give about the same shift; if yours
differ by many frames, or few voxels pass, look at the single runs' maps ("If something goes
wrong").

**Compare amp, not co.** To test shifts by trial averages, compare their **amp** in the responding
voxels: it is largest at the right shift and falls as cos(πD/8). co misleads: an average slightly
out of step cancels the response's harmonics more than its fundamental, which co measures against
all of them. In the stand-in without its noise, the wedges' average has co 0.90 at the right
shift, -4, but 0.94 at -6 and 0.99 at -8, where amp has fallen from 0.82 % to 0.76 % and 0.59 %.
With the noise, co stays at 0.71 from -6 to -3 while amp peaks at -4.

> **If you know MATLAB mrTools:** the reversal and the circular shift are averageTSeries': junk
> frames dropped, `circshift` by the shift, `flipdim` for a reversed scan, then the mean. MATLAB's
> retinotopy tutorial (gru.stanford.edu/doku.php/mrtools/tutorialsretinotopy) says to "include
> all CW and CCW scans, set their shift to 2 volumes (approximate compensation for hemodynamic lag)
> and then reverse all the CCW scans", warning that the exact shift depends on the hemodynamic lag
> and on the runs' starting phases. Shifting *every* scan by k moves the CW run k frames later and
> the reversed CCW run k frames earlier: a shift of 2k of the reversed run alone, every phase
> moved by k frames. With today's mglRetinotopy timing (the stand-in's, and real 7T stimfiles' of
> 2024), +2 on every scan puts the runs half a cycle apart: their responses cancel, and the
> stand-in's averages keep 2 to 4 % of the amplitude. -2 on every scan is this tutorial's average
> moved 2 frames earlier: as strong, its phases holding a delay of 1 frame, not 3.

## Step 3: average the runs

With the **MotionComp** group selected, choose **Analysis > Average Time Series**.

### The dialog: "averageTSeries"

Its controls, from the top:

| control | meaning |
|---|---|
| ave group | the group that receives the average: Averages (made if the session has none), another group, or New to name one |
| interpolation method | how a scan is resampled when its position differs from the base scan's (scans of a MotionComp group are all in the base scan's position: no resampling) |
| base scan | the scan whose position and voxels the average takes |
| Scan | which scan the settings below are for; the arrows **<** and **>** step through the scans |
| Copy | gives every scan the shown scan's include, shift and reverse |
| (description) | the shown scan's description |
| include in average | whether the shown scan is averaged |
| shift | the shown scan's circular shift, in frames (step 2) |
| reverse | reverse the shown scan in time (after the shift) |

At first every scan is included, with shift 0 and reverse unticked. For the wedges' average:

1. The dialog shows scan 1 (wedges CW): keep it included, shift 0, reverse unticked.
2. Click **>** (scan 2). Check that its description says wedges CCW, then tick **reverse** and type
   `-4` into **shift** (press Return or Tab, so that the value is taken).
3. Click **>** (scan 3) and untick **include in average**; click **>** again (scan 4) and untick
   it too. Click **OK**.

Then choose **Analysis > Average Time Series** again for the rings' average. The dialog starts
afresh: untick **include in average** for scans 1 and 2, keep scan 3 (rings expanding) as it is,
check that scan 4 says rings contracting, tick its **reverse** and type `-4` into its **shift**.
Click **OK**. With several runs of a kind, put every CW and CCW run into one average, every CCW run
reversed and shifted by the same `-4`, the rings likewise; in the script at the end:
`scan_list=[1, 2, 5, 6]`, `params.shiftList = np.array([[0, -4, 0, -4]])` and
`params.reverseList = np.array([[0, 1, 0, 1]])`.

The group popup now lists **Averages**, with two scans, each of 160 frames without junk frames
(they were dropped before averaging):
`Average from MotionComp of scans: 1  2` and
`Average from MotionComp of scans: 3  4`. `mrpytools info` lists them near the end of its output:

```sh
mrpytools info ~/data/s012320261204
```

```text
  group 'Averages': 2 scan(s)
    1: 'Average from MotionComp of scans: 1  2' 104x104x72, 160 frames
    2: 'Average from MotionComp of scans: 3  4' 104x104x72, 160 frames
```

Running the command again adds another scan to the Averages group. To start over, delete the
group (**Edit > Group > Delete Group**, with Averages selected); its files stay in `Averages`
until you delete them yourself.

> **If you know MATLAB mrTools:** this is averageTSeriesGUI's figure, with the same controls. A
> shift that is no number keeps the old one (MATLAB stores NaN, which fails later), a typeset minus
> sign (−) counts as a minus, and where some runs have no data in a voxel (outside a resampled field
> of view) the average divides by the number of runs that have (MATLAB divides by all of them).
> docs/differences.md lists the details.

## Step 4: corAnal of the averages

Choose the **Averages** group, then **Analysis > Correlation Analysis**. In the table, tick
**(Re-)compute** and type 10 into **# cycles** for both scans (or set the first and copy it), and
click **OK**. The analysis is saved in `Averages/corAnal/corAnal.mat`, the overlays are co, amp
and ph again, one map per average.

In the stand-in the responding voxels' co is now 0.71 on average for the wedges and 0.73 for the
rings, up from 0.61 for single runs: the noise of the two runs averages out. Their amp stays where
it was in the single runs, 0.82 % for the wedges and 0.84 % for the rings, the two runs' responses
adding up. Yours should do the same: co higher than the single runs', amp about the same. If amp
has dropped, the shift does not match the delay ("The averages' co is lower than the single
runs'", below).

## Step 5: the maps on slices

**co.** Choose the overlay **co**. It is coloured with the jet colormap from 0 (dark blue) to 1
(dark red). The responding blocks stand out, the rest of the brain is around 0.1. To keep only the
voxels that follow the stimulus, set a threshold: below **Clipping overlays**, choose co, type 0.3
into the **Min** field and press Return.

**ph, with the threshold.** Now choose the overlay **ph**. With **Clip across overlays** ticked
(it is, by default, for corAnal), every overlay of the analysis clips the one shown, so ph too is
drawn only where co is at least 0.3, and the noise's random phases disappear. ph is coloured with
the hsv colormap from 0 to 2π: red, yellow, green, cyan, blue, magenta and back to red over one
cycle. On the wedges' average (scan 1) the colours change steadily across each block: in the
stand-in, polar angle changes from one side of a block to the other, through almost half of the
colour wheel in each hemisphere, since each hemisphere sees the opposite half of the visual field.
On the rings' average (scan 2) they change from the back of a block to its front, from the fovea
outwards. Move the scan slider to switch between the two maps. Because the colours wrap around,
red at one edge of a map and red at the other are the same phase; step 7 turns ph into angles.

**amp** shows the responses' amplitude, about 0.8 % in the stand-in's responding voxels. It is
useful to compare regions; the threshold on co applies to it too.

**Real maps** are folded with the cortex. Each hemisphere maps the opposite half of the visual
field. In V1 the upper field lies below the calcarine sulcus and the lower field above it, polar
angle running from one vertical meridian on the lower bank to the other on the upper bank; it
reverses direction at the border with V2 (a vertical meridian) and again between V2 and V3 (a
horizontal meridian). Eccentricity runs from the occipital pole (the fovea) forwards. Slices show
pieces of these maps; flat maps, the subject of a later tutorial, show them whole.

**The threshold is a display choice**, not a test. With noise that is independent from frame to
frame, co of a voxel without a response is about 0.10 on average (0.10 in the stand-in's voxels
without a response between the responding blocks), and passes 0.2 with a probability of 5 % and
0.3 with a probability of 0.1 %, computed for corAnal's statistic itself, with its detrending, by
simulating noise. Of the stand-in's 11808 voxels without a response, 25 pass 0.3 in the wedges'
average and 10 in the rings'. Chance accounts for about 9 of each (the 10112 and 9752 of them with
data in every frame, times 0.0009). Of the wedges' others, 10 lie right next to a block, where
motion compensation's resampling carries a little of the block's response; its estimates of the
head's position, pulled a little by the strong responses, also add some stimulus-locked change
where the image has strong contrasts (see "co is high in a few voxels outside the visual cortex").
Real fMRI noise, moreover, is correlated over neighbouring frames, which puts more of it at slow
frequencies, the stimulus' among them: simulated for noise in which each frame keeps 0.3 of the
one before (an AR(1) process), co passes 0.3 with a probability of about 2 % instead of 0.1 %, and
0.2 with about 19 % instead of 5 %. Judge a map by its structure, smooth bands of phase in a region
of neighbouring voxels, more than by single voxels above the threshold.

## Step 6: a voxel's response (corAnalPlot)

Tick **Plots > Interrogate Overlay**; for corAnal's overlays the interrogator field at the bottom
of the window says corAnalPlot. Click a voxel of a responding block. A graph window opens:

- At the top, the voxel's time series in the scan shown, as corAnal saw it (percent signal
  change, its slow drifts removed), with the fitted sinusoid in red. The title gives the voxel (in
  the scan's coordinates), its co, amp and ph, and the scan's description: "Times series from
  voxel [10 12 9]  co=0.701480 amp=0.880786 ph(Sine)=0.700790 (40 deg)", say ("Times series" is
  MATLAB's own spelling).
- At the bottom left, the mean cycle: the 10 cycles averaged, with their standard error, and the
  sinusoid over one cycle (each point at the middle of its frame).
- At the bottom right, the magnitude of the time series' Fourier transform at each frequency
  (component 10, the stimulus', in red: 80 times amp, for 160 frames), the mean of the fastest
  third of the frequencies (green) as the noise level, and their ratio, the contrast-to-noise ratio
  (CNR).

A response that follows the stimulus has a clean mean cycle and one tall component at 10 in the
spectrum; a voxel without a response has a flat, noisy mean cycle and no component standing out.
With the click inside a loaded ROI, the graphs show the mean of the ROI's voxels, with error bars
across voxels; a Shift-click shows the voxel alone.

> **If you know MATLAB mrTools:** this is corAnalPlot. Its ROI error bars are the standard error,
> across the ROI's voxels, of each voxel's own percent signal change (MATLAB's divides the spread
> of the voxels' raw intensities by the ROI's mean, which mostly measures their different
> baselines; docs/differences.md).

## Step 7: polar angle and eccentricity

The phase is the time in the cycle at which a response peaks; the stimulus tells where it was at
that time, which turns ph into polar angle (from the wedges' average) and eccentricity (from the
rings'). Three things are needed:

- **The delay** the average's phase holds: d = (2 − s)/2 = 3 frames for the shift s = −4 (step 2).
  The fitted response peaks a quarter of a cycle after ph, at frame (ph + π/2)/(π/8) of the cycle,
  and its stimulus came d frames earlier.
- **Where the wedge was** at each frame. mglRetinotopy's 16 wedges are centred at 90°, 112.5°,
  135°, ...: polar angle measured counter-clockwise from the right horizontal meridian, so 90° is
  straight up. A CW run shows them in the order 16, 15, 14, ..., each cycle starting with wedge 16
  (67.5°). One step into a cycle (the lead), the first frame analysed (volume 9) shows the wedge
  centred at 45°, and every frame turns it by 22.5° clockwise.
- **Where the ring was.** The expanding run shows rings 1, 2, 3, ... from volume 8, so frame n of a
  cycle (n = 0 for the first frame analysed) shows ring (n + 1) mod 16 + 1. The stimfile records
  each ring's outer radius (`stimulus.ringRadiusMax`) and the rings' width (`stimulus.ringSize`,
  4.3° here). A voxel is inside a ring from when the ring's outer edge reaches the voxel's
  eccentricity until its inner edge does, so its response is centred on the ring whose centre
  (outer radius minus half the width) is at that eccentricity. Eccentricity is read only between
  the stimulus' inner and outer radius (`stimulus.minRadius`, `stimulus.maxRadius`): ring 16 lies
  beyond the outer one, and ring 1 within the inner one.

The script computes both maps and saves them as overlays of a new analysis, `retinotopy`, in the
Averages group (`mr_disp_overlay` with `saveName`: nothing is shown, the analysis is written into
the session; see the user guide [mr_disp_overlay](../mr_disp_overlay.md)). It first checks that
the rings' stimfile is the expanding run's. The mrLoadRet window may stay open. Save it as
`retinotopy_maps.py` and run it:

```python
import os

import numpy as np

from mrpytools.analysis.dispoverlay import mr_disp_overlay
from mrpytools.core.mlr import close_session, open_session
from mrpytools.core.ui import configure_logging
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.edit.filesave import load_analysis
from mrpytools.io.matfile import loadmat

configure_logging(log_file=None)        # print mrPyTools' messages in the terminal

home = os.path.expanduser("~/data/s012320261204")
shift = -4                              # the shift of the reversed runs (step 2)
threshold = 0.3                         # co below it: no angle or eccentricity (step 5)

open_session(home)
v = new_view()
view_set(v, "curGroup", "Averages")
load_analysis(v, "corAnal/corAnal.mat")         # step 4's analysis


def overlay(name, scan):
    """corAnal's map ``name`` (co, amp or ph) for a scan of the group."""
    return view_get(v, "overlayData", scan, view_get(v, "overlayNum", name))


step = np.pi / 8                        # a frame, in radians of phase: a cycle is 16 frames
delay = (2 - shift) / 2                 # the delay the average's phase holds: 3 frames

# polar angle, from the wedges' average (scan 1): at frame 0 of a cycle the CW wedge is centred
# at 45 degrees, and it turns clockwise by 22.5 degrees per frame
frame = (overlay("ph", 1) + np.pi / 2) / step - delay   # the frame whose wedge it responds to
angle = (45 - 22.5 * frame) % 360
angle[overlay("co", 1) < threshold] = np.nan

# eccentricity, from the rings' average (scan 2): frame n of a cycle of the expanding run shows
# ring (n + 1) % 16 + 1, whose centre is its outer radius minus half the rings' width
stimulus = loadmat(os.path.join(home, "Etc", "261204_stim03.mat"))["stimulus"]
if (stimulus.stimulusType, stimulus.direction) != (2, 1):
    raise SystemExit("261204_stim03.mat is not the expanding rings' stimfile")
centre = np.ravel(stimulus.ringRadiusMax) - stimulus.ringSize / 2
frames = np.arange(15)                  # frames 0-14 show rings 2-16 (later ones: ring 1)
frame = ((overlay("ph", 2) + np.pi / 2) / step - delay) % 16
eccentricity = np.interp(frame, frames, centre[frames + 1], right=np.nan)
outside = (eccentricity < stimulus.minRadius) | (eccentricity > stimulus.maxRadius)
eccentricity[outside | (overlay("co", 2) < threshold)] = np.nan

print(f"{np.isfinite(angle).sum()} voxels with a polar angle, "
      f"{np.isfinite(eccentricity).sum()} with an eccentricity")
mr_disp_overlay([angle, eccentricity], 1, "Averages", None, saveName="retinotopy",
                analName="retinotopy", overlayNames=["polarAngle", "eccentricity"],
                cmap=["hsv", "jet"], colormapType="normal", range=[[0, 360], [0, 12]])
close_session()
```

For the example it prints `313 voxels with a polar angle, 296 with an eccentricity`: the 288
responding voxels, and the voxels without a response that passed the threshold (step 5), but for
two of the rings' whose phase points outside the rings drawn. Then comes the line of the save,
"Saving …/Averages/retinotopy/retinotopy.mat...done". In the stand-in, whose receptive fields are
known, the responding voxels' polar angles come within 12° of the true ones and their
eccentricities within 0.8°; on the same runs without their noise they would be within 2° and 0.3°.
The eccentricities are biased outwards, for a geometric reason: a ring covers more of a receptive
field's outer half than of its inner half (its circumference grows with its radius), so the
response peaks when the ring is a little beyond the field's centre, by about σ²/(2 × eccentricity)
for a field of size σ. On the stand-in's runs without noise and motion, the script's
eccentricities are 0.17° to 0.20° too large from 1.5° to 5.8° (the median over the responding
voxels: 0.18°), and too small near the edge of the display, where part of the field is never
stimulated; tutorial 7's pRF fits have this geometry in their model.
The eccentricities are in the degrees mgl computed from the display's size and distance recorded
in the stimfile (`myscreen.displaySize`, `myscreen.displayDistance`): if those were wrong at the
scanner, so are they.

In the window, choose the Averages group and load the maps with **File > Analysis > Load**:
`Averages/retinotopy/retinotopy.mat`. The overlay **polarAngle** is coloured with hsv from 0° to
360° (red to the right, yellow-green straight up, cyan to the left, blue-magenta straight down),
**eccentricity** with jet from 0° to 12°; both are drawn only where co passed the threshold, and
on scan 1 (the script gives them to scan 1). To try other settings, run the script again with
another `saveName`: the same name saves over the existing file, which, with the overwritePolicy
preference at its default (Ask), merges the two. A script cannot reach the window of
`mrpytools gui`, a program of its own; to look at maps before saving them, compute them in
IPython, where `mr_disp_overlay` opens a window of its own (the user guide shows how).

The script's numbers belong to this stimulus: mglDoRetinotopy's defaults, 8 junk frames (a lead
of one step) and the reversed runs shifted by -4. With a lead of L steps ("Before you start"), the
reversed runs are 2L frames behind, the shift is 2L − 2d and the delay the average holds
(2L − s)/2; the CW wedge is centred at 67.5° − 22.5° × L at the first frame analysed, and frame n
shows ring (n + L) mod 16 + 1.

> **If you know MATLAB mrTools:** MATLAB's tutorial reads the phase maps by their colours and goes
> on to flat maps, where the meridians are drawn by hand. `mr_disp_overlay` is `mrDispOverlay`,
> and `loadmat` reads a stimfile as MATLAB's `load` does. In the Python, indices count from 0
> (`centre[frames + 1]` is MATLAB's `centre(frames + 2)`), `%` is `mod`, `np.ravel` turns the
> stimfile's 1 × 16 row into a plain vector, and `np.interp` is `interp1`, with `right=np.nan`
> giving NaN past the last frame.

## Steps 1, 3 and 4 from a script

For many sessions, or to record exactly what was done, the analyses can run from a script
*instead of* the dialogs (running both would add a second pair of averages). Quit the session's
mrLoadRet window first (**File > Quit**): the window keeps the session in memory and does not see
the groups and analyses a script adds (tutorial 4, step 1, says more).

```python
import numpy as np

from mrpytools.analysis.average import average_tseries
from mrpytools.analysis.coranal import cor_anal
from mrpytools.core.mlr import close_session, open_session
from mrpytools.core.ui import configure_logging
from mrpytools.core.view import new_view, view_set

configure_logging(log_file=None)        # print the messages in the terminal

open_session("~/data/s012320261204")
v = new_view()

# step 1: corAnal of the four runs of group MotionComp, 10 cycles each
view_set(v, "curGroup", "MotionComp")
params = cor_anal(v, just_get_params=True, default_params=True)
params.recompute[:] = 1                 # (Re-)compute: every scan
params.ncycles[:] = 10                  # # cycles: 10 for every scan
cor_anal(v, params)

# step 3: the wedges' and the rings' averages, the second run of each pair reversed and
# shifted by -4 frames
for scans in ([1, 2], [3, 4]):
    params = average_tseries(v, just_get_params=True, default_params=True, scan_list=scans)
    params.shiftList = np.array([[0, -4]])
    params.reverseList = np.array([[0, 1]])
    average_tseries(v, params)

# step 4: corAnal of the two averages
view_set(v, "curGroup", "Averages")
params = cor_anal(v, just_get_params=True, default_params=True)
params.recompute[:] = 1
params.ncycles[:] = 10
cor_anal(v, params)
close_session()
```

`params` holds the dialogs' settings under their names: for corAnal one entry per scan of the
group in `params.recompute`, `params.ncycles`, `params.detrend`, `params.spatialnorm` and
`params.trigonometricFunction`; for the average `params.scanList` (the scans averaged),
`params.shiftList` and `params.reverseList` (one entry per scan of the list), `params.baseScan`,
`params.aveGroupName` and `params.description`.

> **If you know MATLAB mrTools:** the MATLAB version is
>
> ```matlab
> cd ~/data/s012320261204
> v = newView;
> v = viewSet(v, 'curGroup', 'MotionComp');
> [v, params] = corAnal(v, [], 'justGetParams=1', 'defaultParams=1');
> params.recompute(:) = 1;
> params.ncycles(:) = 10;
> v = corAnal(v, params);
> [v, params] = averageTSeries(v, [], 'justGetParams=1', 'defaultParams=1', 'scanList=[1 2]');
> params.shiftList = [0 -4];
> params.reverseList = [0 1];
> v = averageTSeries(v, params);
> ```
>
> and the same for the rings and the averages' corAnal. With `tseriesfiles` `'any'`, shiftList and
> reverseList hold one entry per scan of the group (docs/differences.md).

## If something goes wrong

**The maps are noise, co is low everywhere.** First check that the frames analysed hold whole
cycles. ncycles must be the number of cycles in the frames *after* the junk frames: 10 here. With
a wrong ncycles corAnal measures another frequency, where the voxels have nothing, and its
Highpass detrending, which follows ncycles, removes part of the response. The junk frames must be
the initial half cycle, 8 frames here: with 7, the 161 frames analysed hold ten cycles and a
frame, corAnal's 10 cycles per run are no longer exactly the stimulus', and corAnalPlot refuses
the scan. Then check the stimulus timing: a run whose stimulus program started late, or stopped
early, has cycles that do not line up with the frames. "Check the stimfiles" (before step 1)
prints the volumes each stimfile counted. `mrpytools set-stimfile` lists them too (tutorial 4),
but it asks which stimfile goes with each run and saves the links on y: answer q to leave without
saving.

**"(corAnal:computeCorrelationAnalysis) !!! Scan … has ncycles set to 0"**: the scan's # cycles
was left at 0 in the table, and its maps are empty. Run corAnal again with 10.

**corAnalPlot says "(corAnalPlot) Scan has … frames, not evenly divisible by … cycles"** and draws
nothing: the scan's frames are not a whole number of cycles; see the first entry.

**The averages' co is lower than the single runs'**, or their amp has dropped. The shift does not
match the delay, or the runs were reversed wrongly: reversing both runs of a pair, or neither,
gives an average whose responses cancel in part. Check the scans' descriptions in the dialog, and
measure the shift with step 2's script or compare trial averages' amp (step 2; "Testing shifts",
below). A shift of the wrong sign (4 instead of -4) puts the two runs 8 frames, half a cycle,
apart: cos(π·4/8) = 0, and co and amp stay low. (Reversing the CW run instead of the CCW run gives
an average as good, but its phases run the other way, and step 7's polar angles come out wrong.)

**The shift box shows 0 again** after you typed into it: what you typed was not a number (a letter,
say); type `-4` with the keyboard's minus key and press Return.

**CW and CCW are swapped** (the runs' descriptions do not match what was shown): the averages' co
is fine but the polar angles run backwards and are offset. "Check the stimfiles" prints each
stimfile's direction.

**Upper and lower, or left and right, are swapped in the maps.** A mirror or the projector flipped
the image; mgl records the flips it was told of in `myscreen.flipHV`. Check against the anatomy:
the left hemisphere must map the right half of the visual field, V1's lower bank the upper field.

**Old maps, or the wrong scans.** The session had an Averages group before step 3, and the new
averages went in after its scans ("Before you start").

**"Can not average these scans because they have different numFrames"**: the runs averaged have
different numbers of frames, or of junk frames. Give every run of a pair the same junk frames
(**Edit > Scan > Info** shows them).

**The window asks whether to overwrite `mrSession.mat`**: a script changed the session (steps 1, 3
and 4 make groups) while the window had it open. Overwrite would remove what the script made:
Cancel, quit the window (**File > Quit**) and open the session again.

**"Analysis … not found."** when a script loads `corAnal/corAnal.mat`: corAnal has not run on that
group (step 1 for MotionComp, step 4 for Averages), or the script set another group.

**High co and amp, late phases, along a line or the edge of the brain**: large veins drain blood
from a wide region, so their response is strong and comes late. Such voxels follow the cortical
surface or the venous sinuses; read the map around them, not from them.

**co is high in a few voxels outside the visual cortex.** At sharp boundaries of the image
(between the brain and the background, around the ventricles), motion compensation can add a small
change that follows the stimulus: its estimate of the head's position is pulled a little by the
strong responses, and resampling with it moves the boundary in step with the stimulus (tutorial 5,
step 4). Such voxels form thin rims along the boundaries, not smooth bands of phase.

**Voxels at the edges of the slab, or a whole first or last slice, have co 0 and no amp or ph**:
motion compensation left them without data in some frames (tutorial 4, step 4), and corAnal gives
a time series with a missing frame a coherence of 0.

**Another frame period or cycle length.** With V volumes per cycle a frame is 2π/V of phase and a
wedge step 360°/V: change 16 and `np.pi / 8` in the scripts; the shift is then about 2 − 2 ×
delay/frame period. The stimfile's maskPhase trace records the mask each volume showed (**Edit >
Scan > Edit Stimfile** draws a stimfile's traces).

**Testing shifts.** Make the trial averages in a group of their own (**ave group**: New), run
corAnal on it, compare amp, then delete the group (**Edit > Group > Delete Group**): each average
is a new file as large as a run.

## About the numbers

The numbers this tutorial shows were computed by the test suite (tests/test_tutorial_retinotopy.py)
on a stand-in of this session: tutorials 1-3's synthetic head, its runs a slab of 28 × 24 × 18
voxels of 3 mm through the back of the head, in which two blocks of 6 × 6 × 4 voxels respond, one
in each hemisphere. Every responding voxel has a known receptive field, between 1.5° and 8° from
the fixation point, and the noise is independent from frame to frame and from voxel to voxel.
Voxel coordinates are the stand-in's. Its stimfiles are written as mglRetinotopy writes them: the
stimulus mrPyTools' pRF reader draws from them is, volume by volume, the one it draws from real
mglRetinotopy stimfiles recorded at 7T in 2024 (the test compares them where those are at hand).

## What's next

[Tutorial 7](07_prf.md) fits population receptive fields (each voxel's position and size in the
visual field) to the same runs, from their stimfiles. Showing the maps on the cortical surface and
on flat maps will come in a later tutorial.
