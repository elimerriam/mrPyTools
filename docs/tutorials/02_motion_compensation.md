# Tutorial 2: Correct head motion

Heads move during a scan, even in good subjects: a fraction of a millimetre from one volume to the
next, sometimes more. A voxel that moves picks up signal from its neighbours, which blurs maps and
adds noise that analyses mistake for responses. *Motion compensation* estimates, for every frame of
every run, how the head moved relative to one reference image, then resamples each frame to undo
the movement. This tutorial runs it on the session from [tutorial 1](01_new_session.md) and shows
how to check the result. Allow about fifteen minutes of your time. The computing takes longer:
about two seconds per frame on our test machine, so roughly half an hour for this session, during
which the mrLoadRet window is busy.

You will:

1. look at the runs before correcting them,
2. run **Full Motion Comp**, choosing its settings (including slice-time correction, which you
   will usually want off),
3. check the estimated motion and the corrected images, and
4. see how to do the same from a script.

The examples continue tutorial 1's session, `~/data/s012320261204`, with its four retinotopy runs
of 168 frames, 8 of them junk frames.

> **If you know MATLAB mrTools:** this is **Analysis > Motion Compensation**, MATLAB's
> `motionComp`, with the same dialog (motionCompGUImrParams), the same defaults and the same
> output. Its motion estimates were checked against MATLAB's; they agree to rounding error.

## What motion compensation does

Motion compensation needs a reference, the *base image*: one frame of one run (the *base scan*),
or the mean of that run's frames. It treats the head as rigid, so a frame differs from the
reference by three translations and three rotations. It finds those six numbers for every frame,
resamples the frame accordingly, and writes the corrected runs as the scans of a new group,
**MotionComp**. The Raw group stays exactly as it was, so you can always start again. With each
corrected run it saves the motion it estimated (a `.mat` file next to the run in
`MotionComp/TSeries`), which you can plot.

The **Analysis > Motion Compensation** menu has four commands for this:

| command | what it does |
|---|---|
| Full Motion Comp | corrects the base scan within itself, then aligns every frame of every run, the base scan's included, to the corrected base scan's mean image. All runs end up in register with each other. This is the one to use. |
| Within Scans | aligns each run's frames to that run's own base frame; the runs are not aligned to each other |
| Between Scans | aligns each run as a whole (one transform per run) to the base scan; movement within a run is not corrected |
| Slice Time Correction (only) | slice-time correction alone, with no motion estimates |

(Its fifth item, Apply MotionComp Transforms, applies transforms estimated earlier to other runs:
it is not needed here.) The runs Full Motion Comp makes keep all their frames, junk frames
included, and the junkFrames and nFrames you set in tutorial 1, so later steps leave out the same
frames. They are stored as 32-bit floating-point numbers, often twice the size of the raw runs:
check that the disk has room.

## Step 1: look at your runs first

Open the session and choose the **Raw** group in the group popup at the top of the window:

```sh
mrpytools gui ~/data/s012320261204
```

**Plots > Display EPI Images** opens a viewer for the current group's runs, one slice and frame at
a time or as a montage, with a movie over the frames. Play a movie of a run and watch for sudden
jumps of the whole head, and for single frames that look different from their neighbours (spikes;
**Plots > Spike detection** looks for them systematically). Note runs that look much worse than the
others: you can leave them out of motion compensation in step 2, or drop them later.

## Step 2: run Full Motion Comp

With the Raw group selected, choose **Analysis > Motion Compensation > Full Motion Comp**. The
dialog **"Set motionComp parameters"** opens with mrTools' default settings. If you also use MATLAB
mrTools, it opens instead with the settings MATLAB's motionComp last saved in `~/.mrDefaults.mat`,
which mrPyTools reads. Two settings matter here:

- Untick **sliceTimeCorrection**, unless you have checked your slice order (next section).
- Set **baseFrame** to **mean**.

Leave the others as they are unless you have a reason. The table says what each one does, in the
dialog's order, and hovering over a field shows its help text.

| field | meaning |
|---|---|
| motionCompGroupName | the group that receives the corrected runs: MotionComp, or "Make a new group" to give it another name (not Raw) |
| interpMethod | how frames are resampled: linear (the default), or nearest, cubic, spline |
| baseScan | the run used as reference. Choose the run acquired closest in time to your session anatomy (often the first), which helps the alignment in tutorial 3 |
| baseFrame | the reference image for correcting the base scan: its first frame after the junk frames (the default), its last frame, or the mean of its frames. The mean is less noisy and a good choice. Every run is then aligned to the mean of the corrected base scan |
| niters | iterations of the motion estimate for each frame; more may help for high-resolution images |
| sliceTimeCorrection | slice-time correction during the resampling, **on by default: untick it** unless you have checked your slice order (below) |
| sliceTimeString | the time within each frame that slice-time correction shifts to: beginning, middle or end of TR |
| driftCorrection | divides each frame by its mean intensity before estimating motion, so that intensity changes over time do not look like movement (only for the estimate; the corrected runs are made from the original images) |
| tSmooth | temporal smoothing before estimating motion, for very noisy data; 0 is off |
| gradIntensityCorrection | corrects uneven image intensity (e.g. near surface coils, or at 7 tesla) before estimating motion, using the crop region |
| crop | **Set crop region** (available when gradIntensityCorrection is ticked): a box drawn on the base scan's first frame, following the prompts in its window. gradIntensityCorrection samples the intensities inside it, and the motion estimate then uses only the voxels inside the box, even if you untick gradIntensityCorrection afterwards. So draw it around most of the brain, not a small part of it |
| robust | an outlier-resistant motion estimate, for noisy images with many outliers (it can only be changed while gradIntensityCorrection is ticked) |
| include | whether the run shown is corrected (untick a run to leave it out) |
| scanNum | which run the include box applies to; its arrows step through the runs |
| tseriesfiles | the file of the run shown (read-only) |
| descriptions | the description the corrected run will get, with "Full " added in front (read-only) |

When an ROI is loaded, two more rows appear: **useMask** and **maskROI** restrict the motion
estimate to the voxels of that ROI.

### Slice-time correction: untick it unless you know your slice order

An EPI volume is acquired one slice (or one group of slices) at a time, so within a frame the
slices are measured at different times. Slice-time correction shifts each slice's time series to a
common time within the frame. To do that, it must know when each slice was acquired. mrTools does
not read this from the files. It takes the slice order from the **site** preference
(**Edit > Preferences**) and spreads the slices evenly over the frame:

- `NYU`, which is mrTools' default, means interleaved slices in Siemens' order: the odd slices,
  then the even ones (the even ones first when the number of slices is even). No warning appears,
  even when your order is different.
- `Nottingham` means a Philips 7-tesla interleave.
- Any other site means slices in order 1, 2, 3, …, with the warning "(viewGet) Slice ordering is
  unknown for this site".

dcm2niix records the real slice times in its `.json` file next to each run (SliceTiming, in
seconds from the start of the frame). mrTools does not use them, but you can read them to see
which case you are in. Repeated values mean that several slices are acquired at once (multiband),
which none of the orders above describe. A correction with the wrong times does not remove the
timing differences between slices: it replaces them with other errors, of up to a frame, that
differ from slice to slice. So untick **sliceTimeCorrection** unless your slices were acquired one
at a time in one of the orders above.

### Running it

Click **OK**. A progress bar shows each run being estimated and then resampled; the base scan is
processed twice (once to make the reference, once with the other runs). The window is busy until
the end, and it cannot be cancelled once started. When it finishes, the group popup lists
**MotionComp**, with one scan per run, described as `Full motion comp of Raw scan 1: wedges CW`
and so on.

Running motion compensation again adds the new scans to the MotionComp group next to the old ones.
To start over, delete the old group first (**Edit > Group > Delete Group**, with MotionComp
selected), or choose "Make a new group" in motionCompGroupName. Delete Group takes the group out
of the session; its files stay in `MotionComp/TSeries`, next to those of a new run.

## Step 3: check the result

**The estimated motion.** Select the MotionComp group and a scan, then choose
**Plots > Motion Correction Matrices**. The figure plots the motion found for each frame (image
number) of that run, relative to the corrected base scan's mean image:

- **Translation parameters**, in voxels, along x, y and z;
- **Shear parameters**, which for a rigid movement simply follow the rotations;
- **Rotation**, the total rotation angle in degrees.

For a cooperative subject, expect smooth drifts, translations under a voxel and rotations under
about a degree. The first eight points are the junk frames and may stand apart. For runs other
than the base scan, a constant offset is just that run's position relative to the base scan,
which motion compensation corrects. Sudden jumps of a voxel or more are worth a closer look:
motion compensation lines the frames up again, but it cannot undo the signal changes that the
movement itself causes. A run with many such jumps may be better left out.

**The corrected images.** With MotionComp selected, open **Plots > Display EPI Images** again and
play a movie: the brain should now stay in place. Compare with the same run in the Raw group. The
edges of the corrected images may flicker: where a frame was moved, voxels that came from outside
the image have no data.

The session now has both groups. In a second terminal (activate the mrPyTools environment there
too), `mrpytools info` lists them. Near the end of its output:

```sh
mrpytools info ~/data/s012320261204
```

```text
  group 'MotionComp': 4 scan(s)
    1: 'Full motion comp of Raw scan 1: wedges CW' 104x104x72, 160 frames
    2: 'Full motion comp of Raw scan 2: wedges CCW' 104x104x72, 160 frames
    3: 'Full motion comp of Raw scan 3: rings expanding' 104x104x72, 160 frames
    4: 'Full motion comp of Raw scan 4: rings contracting' 104x104x72, 160 frames
```

From now on, work with the MotionComp group: the alignment in [tutorial 3](03_alignment.md), then
averaging, concatenating and analysing.

> **If you know MATLAB mrTools:** mrPyTools reads the settings MATLAB's motionComp saves in
> `~/.mrDefaults.mat`, but keeps its own only in memory, so the dialog starts from the settings
> you last used in this program. The help texts of crop and robust are MATLAB's, and wrong in
> MATLAB too: the crop region limits the motion estimate, and robust makes the motion estimate
> robust, not the intensity correction. The crop region is drawn in a window that leaves the
> dialog usable. **Plots > Motion Correction Matrices** is MATLAB's `dispmotioncorrect`.
> docs/differences.md lists every difference (search for "motion comp").

## The same from a script

For many sessions, or to record exactly what was done, run motion compensation from Python
*instead of* step 2 (running both would give the MotionComp group eight scans). Close the
session's mrLoadRet window first, so that only one program writes the session. Save these lines
in a file and run it with `python` in the mrPyTools environment, as in tutorial 1:

```python
from mrpytools.analysis.motioncomp import motion_comp
from mrpytools.core.mlr import close_session, open_session
from mrpytools.core.ui import configure_logging
from mrpytools.core.view import new_view, view_set

configure_logging(log_file=None)        # print the messages in the terminal

open_session("~/data/s012320261204")
v = new_view()
view_set(v, "curGroup", "Raw")

# the dialog's settings without showing it: its starting values (see step 2)
params = motion_comp(v, just_get_params=True, default_params=True)
params.sliceTimeCorrection = 0          # see "Slice-time correction" above
params.baseFrame = "mean"
params.gradIntensityCorrection = 0      # set what matters: MATLAB's saved
params.robust = 0                       # settings may be the starting values
params.niters = 10

motion_comp(v, params)
close_session()
```

`params` holds the dialog's fields under the same names, and `params.targetScans` the runs to
correct (all of them by default; `[1, 2, 4]` would leave out run 3). Like the dialog, the script
adds its scans to an existing MotionComp group.

> **If you know MATLAB mrTools:** the MATLAB version is
>
> ```matlab
> cd ~/data/s012320261204
> v = newView;
> v = viewSet(v, 'curGroup', 'Raw');
> [v, params] = motionComp(v, [], 'justGetParams=1', 'defaultParams=1');
> params.sliceTimeCorrection = 0;
> params.baseFrame = 'mean';
> v = motionComp(v, params);
> ```

## If something goes wrong

**"(viewGet) Slice ordering is unknown for this site"**: slice-time correction was on. Run motion
compensation again with sliceTimeCorrection unticked, after deleting the MotionComp group.

**"Motion compensation requires at least 8 slices"**: the runs are too thin a slab for the 3-D
motion estimate. Leave such runs out (untick them in the include rows), or correct them with
another program before making the session.

**"(motionComp) Ignoring scan … Motion compensation requires the datasize to match the base scan"**:
runs with a different matrix size (for example a localizer with other slices) cannot be aligned to
the base scan this way. Untick them in the include rows, and correct them separately if you need
them, with one of them as base scan.

**The estimates jump around or the corrected movie still moves**: uneven intensity across the
image (surface coils, 7 tesla) can mislead the estimate. Tick gradIntensityCorrection, draw a crop
region around the brain with **Set crop region**, and try robust for noisy images.

## What's next

[Tutorial 3](03_alignment.md) aligns the session to the subject's anatomy, so that results can be
shown on the subject's high-resolution volume, its surfaces and flat maps.
