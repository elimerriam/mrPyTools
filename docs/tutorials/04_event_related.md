# Tutorial 4: Event-related analysis

In an event-related experiment, short stimuli (*events*) of a few kinds (*conditions*) follow each
other in random order, a few seconds apart. The brain's response to each event lasts much longer
than that, about 20 seconds, so the responses to successive events overlap in the time series.
mrTools' event-related analysis separates them: for every voxel it estimates the average response
to each condition, frame by frame after the event, a method called *deconvolution*. This tutorial
runs it on a session prepared as in tutorials [1](01_new_session.md), [2](02_motion_compensation.md)
and [3](03_alignment.md), with the timing of the events taken from the stimulus files that
[mgl](https://github.com/justingardner/mgl) wrote. Allow about half an hour. The computing itself
takes a minute or two for a typical session.

You will:

1. link each run to the stimulus file of its experiment,
2. concatenate the runs into one scan,
3. run the event-related analysis,
4. look at its r2 map,
5. look at the estimated responses of a voxel and of a region of interest (ROI), and
6. read the ROI's time series and the analysis' results in a Python script.

At the end you'll find the same steps as a script, what to do without mgl, and what to do when
something goes wrong.

The examples use a made-up session, `~/data/s012320261211` (subject s0123, scanned on 11 December
2026), from a contrast experiment: gratings of 25, 50 or 100 % contrast, in one of two
orientations, each shown for 1.5 s in random order, a new one every 4.5 to 7.5 s. It has four runs
of 128 frames of 104 × 104 × 72 voxels (2 mm) with a frame period (TR) of 1.5 s, the first 8 of
them junk frames, and it went through tutorials 1 to 3: made with `mrpytools init`,
motion-compensated (group MotionComp) and aligned to the subject's canonical volume. Use your own
session and names. The outputs shown below were computed by the test suite
(tests/test_tutorials.py) on a small stand-in of this session, 24 × 24 × 10 voxels of 3 mm with
made-up responses and mild noise: the numbers computed from the data -- voxel coordinates, counts
of voxels, r2 values, responses -- are the stand-in's, the sizes of the files and images the
example's.

> **If you know MATLAB mrTools:** this is the path of mrTools' event-related tutorial:
> `concatTSeries`, `eventRelated` and its interrogator `eventRelatedPlot`, then `loadROITSeries`
> in a script, with the same dialogs and files. The estimated responses differ from MATLAB's by a
> few percent, because mrPyTools removes the linear trend from the model as concatTSeries removed
> it from the data (step 3 says more). Linking the stimfiles uses the lab's `setStimfile` (from
> the gru repository), which mrPyTools includes as a terminal command and as a dialog in the
> window.

## What the analysis does

**Conditions.** The stimulus program records every trial and the value each of its variables had
in it. You choose one variable, and each of its values becomes a condition: here `contrast`, with
the conditions contrast=25, contrast=50 and contrast=100.

**Deconvolution.** The analysis assumes that the responses to overlapping events add up, and that
every event of a condition evokes the same response. It then estimates, for each condition, the
response in each frame after the event, from the event's own frame (lag 0) to `hdrlen` seconds
later. That is one unknown per condition and lag, here 3 conditions × 17 lags, all fitted at once
to the voxel's time series by least squares. No shape is assumed for the response: each estimate
is the condition's average response at that lag, with the overlapping responses of neighbouring
events accounted for, in percent signal change (relative to the mean of each run). Each estimate
comes with its standard error. These assume noise that is independent from frame to frame; real
fMRI noise is correlated over neighbouring frames, which usually makes them somewhat too small.

**r2** is the fraction of the voxel's time-series variance that the estimated responses account
for: 0 for none, 1 for all. Even a voxel without any response gets some: with k unknowns and n
frames, pure noise gives on average about k/n, here 51/480 ≈ 0.11. Single voxels scatter around
that average: with noise that is independent from frame to frame, 99 % of them stay below 0.17
here. Real fMRI noise, correlated over neighbouring frames, raises the average a little and widens
the scatter a lot: when the correlation is strong, a few percent of the voxels without any
response pass 0.2. So judge r2 against that, not against 0, expect isolated voxels above any
threshold by chance, and trust clusters of neighbouring voxels more than single ones.

**Why concatenate.** All runs go into one analysis, so that every event contributes to the
estimates. Concatenation joins the runs end to end as one scan of a new group, Concatenation.
Before joining them it drops each run's junk frames, removes each run's linear trend and its slow
drifts, and divides each run by its mean, so that differences in overall intensity between runs
do not matter. The drifts are removed by a high-pass filter, 0.01 Hz by default: it removes
everything slower than one cycle in 100 s and weakens what is a little faster -- in the example's
runs (180 s each) a drift with a period of 90 s keeps 2 % of its amplitude, one of 60 s 59 % and
one of 45 s 95 % -- and passes periods of 40 s and shorter almost unchanged (at least 98 %). The
concatenation records where each run starts, so a response is never carried over into the next
run, and how many junk frames each run lost, so the stimulus files' volume numbers land on the
right frames. With the analysis' applyFiltering option (step 3) the model of the responses goes
through the same steps, its linear trend removed and the same filter applied, so that they do not
distort the estimated responses.

**Junk frames and volume numbers.** mgl numbers the volumes from the first one it receives from
the scanner, junk frames included. The analysis subtracts each run's junk frames from these
numbers: with 8 junk frames, an event in volume 13 is in the run's fifth analysed frame. Events
during the junk frames are left out, but their responses reach into the first analysed frames,
where the model does not expect them; so the stimulus program should start its trials after the
junk frames, as here (the first trial 4 frames after them).

## Before you start

You need the session after tutorials 1 to 3 (the alignment is needed only to show the results on
the canonical volume) and the stimulus files of its runs. mgl saves one file per run it ran,
named `yymmdd_stimNN.mat`, numbered in the order they were saved that day. A run you started and
stopped, for a test or because something went wrong, usually has a file too. The example's are in
`~/stimfiles`:

```text
261211_stim01.mat   261211_stim02.mat   261211_stim03.mat   261211_stim04.mat   261211_stim05.mat
```

Here the third run was stopped after a few volumes and started again, so the four runs of the
session are stimfiles 1, 2, 4 and 5.

## Step 1: link the stimfiles to the runs

The analysis reads the events of each run from the stimfile *linked* to it. The links are stored
in `mrSession.mat`, for the runs of group Raw, and the later groups (MotionComp, Concatenation)
find them through the runs they were made from. So you link each run once, in group Raw, and it
does not matter whether you do it before or after concatenating.

If you copied the stimfiles into `Etc` in [tutorial 1](01_new_session.md), `mrpytools init`
linked them already (its stimFile list), and below you only check the links. Otherwise copy them
now, one file per command, keeping their names:

```sh
cp -n ~/stimfiles/261211_stim01.mat ~/data/s012320261211/Etc/261211_stim01.mat
cp -n ~/stimfiles/261211_stim02.mat ~/data/s012320261211/Etc/261211_stim02.mat
cp -n ~/stimfiles/261211_stim03.mat ~/data/s012320261211/Etc/261211_stim03.mat
cp -n ~/stimfiles/261211_stim04.mat ~/data/s012320261211/Etc/261211_stim04.mat
cp -n ~/stimfiles/261211_stim05.mat ~/data/s012320261211/Etc/261211_stim05.mat
```

Copy the stopped run's file too: it does no harm, and the listing below shows how to tell it from
a complete run.

If the mrLoadRet window shows this session, quit it first (**File > Quit**), or link the
stimfiles in the window instead, with **Edit > Scan > Set Stimfiles...** (below). The window keeps
the session it opened in memory and does not read `mrSession.mat` again, so it would not see links
saved by the terminal command: its analysis would find no stimfiles, and when it next saves the
session (Concatenate does) it asks whether to overwrite `mrSession.mat`; Overwrite would remove the
links. Then type:

```sh
mrpytools set-stimfile ~/data/s012320261211
```

It prints the scans of group Raw, each ending with its number of frames, junk frames included
(`Volumes=128`), then every stimfile in `Etc`, each with the scans linked to it, the times it
started and ended, and the number of volumes the stimulus program counted (Numvols), followed by
the number of frames that each of those scans has after its junk frames (Scan). For scans not
linked yet it proposes a guess: the stimfiles in order, one per scan, passing over a stimfile
that counted at most a tenth of the scan's volumes (a run stopped after a few volumes, or a
test). The output ends like this (the last scan of group Raw, then the stimfiles):

```text
4: contrast 4
   Filename: run04.nii GroupName: Raw
   junkFrames=[8] totalJunkedFrames=[0]
   voxelSize=[2.0 2.0 2.0] TR=1.5000 Dims: [104 104 72] Volumes=128
261211_stim01.mat->1 Time: 11-Dec-2026 10:15:02 (End: 11-Dec-2026 10:18:15) Numvols: 128 Scan: 120
261211_stim02.mat->2 Time: 11-Dec-2026 10:20:31 (End: 11-Dec-2026 10:23:44) Numvols: 128 Scan: 120
261211_stim03.mat Time: 11-Dec-2026 10:24:58 (End: 11-Dec-2026 10:25:12) Numvols: 9
261211_stim04.mat->3 Time: 11-Dec-2026 10:26:05 (End: 11-Dec-2026 10:29:18) Numvols: 128 Scan: 120
261211_stim05.mat->4 Time: 11-Dec-2026 10:31:40 (End: 11-Dec-2026 10:34:53) Numvols: 128 Scan: 120
To change the association, make an array that contains the
stimfile number associated with each scan. Enter a 0 for a
scan that is not associated with any stimfile.
One number for each of the 4 scans of group Raw, e.g. [1 2 4 5] (the association shown above); -1 keeps a scan's current link.
Scans 1, 2, 3 and 4 are not linked now: the stimfiles shown for them are a guess by order -- the stimfiles in order, one per scan, skipping 261211_stim03.mat (9 volumes, at most a tenth of scan 3's 128).
Enter association array or (y to accept current, q to quit):
```

Check the guess before you accept it. A run's stimfile counts every volume of the run, junk
frames included, so for a complete run Numvols is the scan's `Volumes=`, 128 here (Scan, 120, is
what is left after the 8 junk frames). The start times help too: one stimfile per run, in the order
of the runs, a few minutes apart; the stopped run started and ended within seconds. When a
stimfile in the association does not have its scan's number of volumes, a line after the
stimfiles says so. To see one, type the association of a guess by order alone, each scan with the
stimfile of its number (what MATLAB's setStimfile guesses), and press Return:

```text
1 2 3 4
```

The list is shown again with these links, and the line that flags scan 3:

```text
261211_stim01.mat->1 Time: 11-Dec-2026 10:15:02 (End: 11-Dec-2026 10:18:15) Numvols: 128 Scan: 120
261211_stim02.mat->2 Time: 11-Dec-2026 10:20:31 (End: 11-Dec-2026 10:23:44) Numvols: 128 Scan: 120
261211_stim03.mat->3 Time: 11-Dec-2026 10:24:58 (End: 11-Dec-2026 10:25:12) Numvols: 9 Scan: 120
261211_stim04.mat->4 Time: 11-Dec-2026 10:26:05 (End: 11-Dec-2026 10:29:18) Numvols: 128 Scan: 120
261211_stim05.mat Time: 11-Dec-2026 10:31:40 (End: 11-Dec-2026 10:34:53) Numvols: 128
Scan 3 has 128 volumes, junk frames included, but 261211_stim03.mat counted 9 (a stopped run, missed volume pulses or another run's stimfile?)
Enter association array or (y to accept current, q to quit):
```

Put it right by typing the stimfile number of each scan, in scan order -- here the first guess:

```text
1 2 4 5
```

The list comes again as at first, without a flag line. Type `y` to save the links in
`mrSession.mat` (it says "(setStimfile) Saving stimfile association"), or `q` to quit without
saving. A flag does not stop `y`: it saves what is shown. An answer it cannot use (a typo, a
number no stimfile has, too few numbers) is refused with a message, and it asks again. Run the
command again whenever you want to see the links.

The guess passes over a stopped run only when it counted few volumes. A run stopped half-way is
taken by the guess, and the flag line is then your cue to type the numbers yourself; "If something
goes wrong" (below) says how to find out what happened to a stimfile that does not fit its run.

In the mrLoadRet window the same dialog is **Edit > Scan > Set Stimfiles...**: one popup per scan
of group Raw, listing every stimfile with its volume count and times; an entry that does not fit
the popup's scan ends with "-- fewer than the scan's 128" (or "more"). **Edit > Scan > Info** shows
the stimfiles linked to the current scan, whatever its group; for a scan of the Concatenation group
it lists those of all its runs.

> **If you know MATLAB mrTools:** `mrpytools set-stimfile` is the lab's `setStimfile`, with its
> listing and question. Its guess passes over stimfiles with few volumes, as mrInit's stimFile
> list does, and it flags stimfiles that do not fit their scans (MATLAB's setStimfile does
> neither: one stopped run there shifts every later guess). It refuses answers that MATLAB's
> would save wrongly (typos, numbers no stimfile has, too few numbers) and saves once at the end.
> **Edit > Scan > Set Stimfiles...** has no MATLAB counterpart: MATLAB's window links one scan at
> a time, with Edit > Scan > Link Stimfile, which mrPyTools has too. docs/differences.md,
> "setStimfile", lists the differences.

## Step 2: concatenate the runs

Open the session:

```sh
mrpytools gui ~/data/s012320261211
```

Choose the **MotionComp** group in the group popup, then **Analysis > Concatenate Time Series**.

### The dialog: "Set parameters"

| field | meaning |
|---|---|
| groupName | the group whose scans are concatenated: MotionComp |
| newGroupName | the group that receives the concatenation, Concatenation by default (made if it does not exist) |
| description | the new scan's description; `[x...x]` is replaced by the group and the scans, e.g. `Concatenation of MotionComp: [1-4]` |
| filterType | Detrend and highpass (the default), Detrend only, or None |
| filterCutoff | the high-pass filter's cutoff in Hz, 0.01 by default (see "What the analysis does"). It must lie well below the rate of your events; for event-related designs the default is right |
| percentSignal | divide each run by its mean (on by default; keep it on) |
| warp | (only when the scans' alignments differ, e.g. runs from two sessions) resample every scan into one base scan's voxels |
| warpInterpMethod | (with warp) how the scans are resampled |
| projectOutMeanVector | removes a global signal, the mean time series of an ROI, from the data. Leave it off |

Click **OK**. A list of the group's scans, "Select Scans", opens with all of them selected (its last
entry, All, selects every scan at once): keep
them (to leave a run out, select the others: click one, Shift-click another for a range,
Cmd-click to add or remove one) and click OK. The terminal says "(concatTSeries) Loading scan 1
from MotionComp", and so on for each run. With the first run comes a line "(mlrImageHeaderLoad)
Ignoring associated mat file ... because is not a MLR header", which is harmless: the `.mat` file
beside the run holds motion compensation's settings, not an image header. When it is done the
group popup lists **Concatenation**, whose one scan holds the four runs, 4 × 120 = 480 frames.
`mrpytools info`, in a second terminal, shows it near the end of its output:

```sh
mrpytools info ~/data/s012320261211
```

```text
  group 'Concatenation': 1 scan(s)
    1: 'Concatenation of MotionComp: [1-4]' 104x104x72, 480 frames
```

The concatenation is one file of 32-bit numbers as large as all its runs together without their
junk frames: 1.5 GB for the example's four runs. Make sure the disk has room.

Running the command again adds another scan to the Concatenation group. To start over, select
the Concatenation group and delete it with **Edit > Group > Delete Group**, or give newGroupName
another name. Delete Group leaves the group's files in the `Concatenation` folder, the analysis of
step 3 among them: when you analyse the new concatenation, step 3 asks how to save over the old
`erAnal.mat`; choose Overwrite.

> **If you know MATLAB mrTools:** this is `concatTSeries` with the same dialog and output (the
> tSense notch filter is not offered in the dialog).

## Step 3: run the event-related analysis

Choose the **Concatenation** group, then **Analysis > Event Related Analysis**. Two dialogs
follow, with a list of the scans, "Choose Scans", between them.

### The first dialog: "Event Related Parameters"

| field | meaning |
|---|---|
| groupName | the group to analyse; the current group comes first: Concatenation |
| saveName | the analysis' name, and the name of its file in the group's `erAnal` folder: erAnal |
| applyFiltering | put the model through the concatenation's processing too: each run's linear trend removed, then the same high-pass filter. Keep it ticked |

Then the list of the group's scans, "Choose Scans", all selected: here the one concatenation.
Click OK.

### The second dialog: "Set parameters", for each scan

It comes once for each scan analysed. When you analyse several scans, its sameForAll box, ticked
by default, gives every scan the first one's settings, so that it comes only once.

| field | meaning |
|---|---|
| scan | which scan these settings are for (not editable) |
| description | the analysis' description |
| hdrlen | how long after each event the response is estimated, in seconds: 25 by default, 17 frames at a TR of 1.5 s. It must cover the whole response, including its undershoot; a longer one adds unknowns and noise |
| preprocess | leave it empty |
| taskNum | (only when the stimulus program ran several tasks at once) the task whose trials are the events, 1 by default. Many of the lab's programs run mgl's fixation task (made by `fixStairInitTask`) beside the stimulus: the stimulus is task 2 when the program made the fixation task first (`[task{1} myscreen] = fixStairInitTask(myscreen)`), task 1 when it made it second |
| phaseNum | (only when the task has several phases) the phase whose trials are the events, 1 by default; a program that shows its stimulus in a later phase (after a phase of instructions, say) needs that phase's number |
| segmentNum | (only when the trials have several segments) the segment whose start is the event: 1, the start of the trial, unless your stimulus came later in the trial |
| varname | the variable whose values are the conditions |
| sameForAll | (only when several scans are analysed) use these settings for every scan |

For varname, hover over the field: its help lists the stimulus program's variables, here
`contrast, orientation`. The field starts with the first of them in alphabetical order, which is
not always the one you want, so check it. Type `contrast`. `orientation` would give two conditions
(each mixing all contrasts), and `contrast_x_orientation` six (every combination). The help also
offers a comma, `contrast,orientation`, for one set of conditions per variable, here five: but
then every trial counts in two conditions, its contrast and its orientation, and the analysis
cannot tell those apart. It says "(getr2) Design covariance matrix (85x85) is rank 68. Using
pseudo-inverse to invert." and its estimates mean little. Use one variable, or `_x_`.

Click **OK**. The analysis runs in the background with a progress bar; the window stays usable.
The terminal reports how many trials of each condition each run's stimfile holds, for example
"(getStimvolFromVarname) contrast=25: 8 trials" (24 trials per run here), which is worth a look.
Before them, each run gives the line "(getStimvolFromVarname) Found one task with multiple
phases - extracting phase: 1". It is harmless: mgl's way of saying that the stimfile holds one
task. When the analysis ends, the Analysis popup shows **erAnal** with one overlay, **r2**. The
analysis is saved in `Concatenation/erAnal/erAnal.mat` (`mrpytools info` now lists it under the
Concatenation group: `analysis file: Concatenation/erAnal/erAnal.mat`); the window shows it again
when the session next opens, and **File > Analysis > Load** reads it from that file at any time.

> **If you know MATLAB mrTools:** this is `eventRelated` with `eventRelatedGUI`'s dialogs. One
> difference changes the numbers: MATLAB's makescm filters the model without removing the linear
> trend that concatTSeries removed from the data, which biases its responses: by up to 2.3 % here,
> by a few percent in general, and by 20 % and more in simulations where the events of each run
> stop well before its end, most with filterType 'Detrend only'. mrPyTools removes the trend from
> the model too, so its responses differ from MATLAB's by that much; `event_related(v, params,
> matlab=True)` computes MATLAB's, and the analysis records which it holds
> (`params.mrpytoolsStatistics`, 'corrected' or 'matlab'). docs/differences.md, "The model
> detrended like the data (2026-12-06)", has the details. The preprocess field's commands
> (`eventRelatedPreProcess`) are not supported. Unlike MATLAB, mrPyTools refuses to analyse a
> concatenation in which a run has no stimfile, or two ("If something goes wrong", below): MATLAB
> then puts the events of each later run into the run before it, without a word.

## Step 4: look at the r2 map

The r2 map is drawn on the base anatomy. To see it on the canonical volume, load that with
**File > Base anatomy > Load** (the alignment of tutorial 3 puts it in place). For a quick look
without an anatomy, use the mean of a motion-compensated run: choose the MotionComp group, then
**File > Base anatomy > Use current scan** (it asks for a frame: 0 for the mean of all), then
choose the Concatenation group again. (Use current scan on the Concatenation group itself shows
nothing useful: the concatenation divided every voxel by its mean, so its mean frame is 1
everywhere.)

r2 is shown from dark red for the lowest value in the slice, through orange and yellow, to white
for the highest. Every voxel with r2 at or above the overlay's **Min** is coloured, so at first,
with Min at 0, everything is. Below **Clipping overlays**, type 0.2 into the Min field and press
Return: only voxels whose responses account for at least a fifth of their variance remain. Choose
your Min well above the r2 of voxels that should not respond (outside the brain, or regions your
stimulus does not drive): their average is about 0.11 here, but single voxels scatter above it by
chance (see "What the analysis does"), so expect some isolated coloured voxels at any Min and
trust clusters. The colours are stretched over the values shown in the slice, so compare voxels by
clicking them (next step) rather than by their colour on different slices. Voxels at the edges of
the volume, often the whole first or last slice, may stay blank: motion compensation left them
without data in some frames, and they have no r2.

In this experiment you would expect the visual cortex, at the back of the head, to light up. A
map without any structure, with r2 near the noise level everywhere, means the events are not where
the analysis assumes: check the links and the junk frames (step 1).

## Step 5: the responses of a voxel and of an ROI

Tick **Plots > Interrogate Overlay**, then click a voxel with a high r2. A graph window opens with
two panels, and a third once you click inside an ROI:

- At the top, the voxel's time series (for a concatenation, in units of each run's mean, around
  1), with a vertical line at every event, coloured by condition. The legend gives the number of
  events of each condition, e.g. "contrast=25 (n=32)".
- At the bottom left, the voxel's estimated responses, one curve per condition, with their
  standard errors as error bars. The title gives the voxel (in the scan's voxel coordinates) and
  its r2, e.g. "Voxel (12,12,5): r2=0.400". The time axis is the time after the event, each point
  at the middle of its frame (0.75 s, 2.25 s, ...).
- At the bottom right, the mean response of the ROI you clicked in (below).

A good response peaks about 5 s after the event, then falls back, often below zero (the
undershoot), and returns to zero 15 to 25 s after the event.

**Drawing an ROI.** Choose **ROI > Create > Polygon**. A dialog, "Create a new ROI", asks for a
name (type `visual`), a colour and notes. Then click the corners of the region on the image and
press Return to finish the polygon (Esc cancels; with the default roiPolygonMethod preference a
double-click on the last corner finishes it too). Until then its corners can be changed: drag one
to move it (the arrow keys move the corner under the pointer by a screen pixel), drag an edge to
pull a new corner out of it, and Backspace removes the corner under the pointer (or else the last
one). A click on the first corner closes the outline; a drag that starts inside a closed outline
moves all of it. The pixels the polygon would take are tinted while you draw, and the right end of
the status bar counts them (F hides the tint). A small region is easier to outline on a larger
image: a
pinch on the trackpad, the wheel of a mouse and **View > Zoom In** zoom in, also while a polygon
is being drawn (a Magic Mouse scrolls as a trackpad does: hold Command to zoom with it); a
two-finger scroll, or a drag with Space held, moves the zoomed image, and
**View > Zoom to Fit** shows all of it again. A polygon covers the voxels of the slice you drew
it on: to add the same region on other slices, go to the next slice and use
**ROI > Add > Polygon**. (**ROI > Create > Rectangle** and the other tools work the same way;
**ROI > Create > Freehand** takes an outline traced with the button held, and
**ROI > Create > Brush** paints the voxels -- **ROI > Subtract > Brush** rubs them out.)
Save the ROI with **File > ROI > Save selected ROI(s)**: it goes into the session's `ROIs` folder
as `visual.mat`, where the script of step 6 finds it.

Now click a voxel inside the ROI. The bottom-right panel shows the mean of the estimated responses
of the ROI's voxels whose r2 is at least Min, and its title says how many those are, e.g.
"visual (n=144/256)": 144 of the ROI's 256 voxels. Changing Min changes which voxels count. A
Shift-click on the voxel leaves the ROI panel out. This panel has no error bars: step 6 computes
them.

> **If you know MATLAB mrTools:** this is `eventRelatedPlot`. Its buttons are not there: the
> time series is always drawn (MATLAB draws it for scans of up to 500 frames and shows a button,
> "Plot the time series", for longer ones), "Compute error bars" is the second part of step 6's
> script, and "Save data to workspace" is replaced by the script.

## Step 6: the ROI in a script

A script can read what the analysis computed and the ROI's own time series, for your own figures
and statistics. Save these lines in a file, say `roi_responses.py`, and run it with `python` in
the mrPyTools environment (as in tutorial 1). The script only reads the session's files, so the
mrLoadRet window may stay open, but save the ROI there first (step 5).

```python
import os

import numpy as np

from mrpytools.core.mlr import close_session, open_session
from mrpytools.core.ui import configure_logging
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.edit.filesave import load_analysis
from mrpytools.io.roitseries import load_roi_tseries

configure_logging(log_file=None)        # print the messages in the terminal

home = os.path.expanduser("~/data/s012320261211")
cutoff = 0.2                            # the r2 cutoff, as Min in step 4

open_session(home)
v = new_view()
view_set(v, "curGroup", "Concatenation")

# the analysis of step 3, loaded as File > Analysis > Load does (the path is taken in the
# group's folder, Concatenation)
load_analysis(v, "erAnal/erAnal.mat")
d = view_get(v, "d", 1)                 # its results for scan 1 of the group
if d is None:
    raise SystemExit("No analysis loaded: see the message above")
r2 = view_get(v, "overlayData", 1)      # the r2 map of scan 1

# the ROI's voxels in scan 1 of the concatenation, and their time series
roi = load_roi_tseries(v, "visual", 1, "Concatenation")
close_session()
x, y, z = (roi.scanCoords - 1).astype(int)          # 0-based voxel indices
good = r2[x, y, z] >= cutoff
print(f"{roi.name}: {good.sum()} of {int(roi.n)} voxels have r2 >= {cutoff}")
if not good.any():
    raise SystemExit("No voxel of the ROI reaches the cutoff: lower it, or check the ROI")

# 1) the mean of those voxels' estimated responses: the ROI panel of step 5
ehdr = np.asarray(d.ehdr)[x[good], y[good], z[good]]     # voxels x conditions x lags
mean_response = ehdr.mean(axis=0)                        # conditions x lags

# 2) the same responses fitted to the voxels' mean time series, with standard errors
tc = roi.tSeries[good].mean(axis=0)                      # the mean time series
pct = 100 * (tc - tc.mean()) / tc.mean()                 # in percent signal change
scm = np.asarray(d.scm)                                  # the model: frames x columns
est, *_ = np.linalg.lstsq(scm, pct, rcond=None)
resid = pct - scm @ est
dof = len(pct) - scm.shape[1]
ste = np.sqrt(np.diag(np.linalg.inv(scm.T @ scm)) * (resid @ resid) / dof)
nhdr, hdrlen = int(d.nhdr), int(d.hdrlen)                # conditions, lags
est, ste = est.reshape(nhdr, hdrlen), ste.reshape(nhdr, hdrlen)
print(f"parts 1 and 2 differ by at most {np.abs(est - mean_response).max():.3f} %")

time = float(d.tr) * np.arange(hdrlen) + float(d.tr) / 2     # the middle of each frame
for name, e, s in zip(np.ravel(d.stimNames), est, ste):
    k = int(np.argmax(e))
    print(f"{name}: peak {e[k]:.2f} +/- {s[k]:.2f} % at {time[k]:.2f} s")
```

For the example it prints, after mrPyTools' own messages ("Loading analysis: ..." and the lines in
parentheses):

```text
visual: 144 of 256 voxels have r2 >= 0.2
parts 1 and 2 differ by at most 0.000 %
contrast=25: peak 0.97 +/- 0.01 % at 5.25 s
contrast=50: peak 1.47 +/- 0.01 % at 5.25 s
contrast=100: peak 1.95 +/- 0.01 % at 5.25 s
```

The example's standard errors are small because its made-up noise is mild and independent between
voxels and between frames. Expect larger ones from real data: their noise is larger, and
correlated between neighbouring voxels, so that averaging 144 of them reduces it much less, and
between neighbouring frames, which these standard errors do not take into account.

What the script uses:

- `load_analysis` is File > Analysis > Load; a relative path is taken in the current group's
  folder. `load_roi_tseries` reads the ROI `visual` from the session's `ROIs` folder (it does not
  need to be loaded in a window) and returns `roi.scanCoords`, its voxels in the scan (3 × n,
  numbered from 1, as in MATLAB), `roi.tSeries`, their time series (n × frames), and `roi.n`. It
  leaves out voxels whose time series hold NaN (edge voxels that motion compensation left without
  data), so n can be smaller than the count the window shows. `help(load_roi_tseries)` describes
  all its options.
- `d` holds the analysis' results for the scan: `d.ehdr`, the estimated responses of every voxel
  (x × y × z × conditions × lags), `d.ehdrste` their standard errors, `d.stimNames` the
  conditions, `d.nhdr` their number, `d.stimvol` the frames of their events (one array per
  condition, numbered from 1 in the concatenation, junk frames left out), `d.scm` the model
  (frames × columns, one column per condition and lag, grouped by condition: every lag of the
  first condition, then of the second, ...), `d.hdrlen` the number of lags and `d.tr` the frame
  period.
- Part 2 is the deconvolution itself, done by hand on one time series: least squares with the
  model `d.scm`, and the residuals for the standard errors, under the same assumption as in "What
  the analysis does". It gives the same responses as part 1, as the script's second line shows:
  the concatenation divided each voxel's runs by their mean, so the mean of the voxels' percent
  signal changes is the percent signal change of their mean.

**Choosing voxels for statistics.** Voxels chosen by their r2 in the same data are the ones whose
noise happened to look most like a response: the mean response of those voxels comes out too
large, and its error bars too small, most for weakly responding voxels near the cutoff. That is
fine for a look at the responses, not for statistics (comparing conditions, reporting amplitudes):
for those, choose the voxels with independent data, a localizer scan or runs other than the ones
you estimate the responses from.

> **If you know MATLAB mrTools:** the MATLAB version of the script's first part is
>
> ```matlab
> cd ~/data/s012320261211
> v = newView;
> v = viewSet(v, 'curGroup', 'Concatenation');
> v = loadAnalysis(v, 'erAnal/erAnal.mat');
> d = viewGet(v, 'd', 1);
> r2 = viewGet(v, 'overlayData', 1);
> roi = loadROITSeries(v, 'visual', 1, 'Concatenation');
> ```
>
> `load_analysis` is `loadAnalysis`, and `load_roi_tseries` is `loadROITSeries` with all its
> options, in MATLAB's order and with 1-based numbers, but it never changes the view's ROIs. Part
> 2 is what eventRelatedPlot's "Compute error bars" button does (getr2timecourse), which mrPyTools
> also has as `event_related_error_bars(v, scan, roi, cutoff)` in `mrpytools.plot.interrogators`;
> the button and that function take the voxels with r2 above the cutoff, where the ROI panel and
> this script take those at or above it.

## Steps 1 to 3 from a script

For many sessions, or to record exactly what was done, the linking, the concatenation and the
analysis can run from a script *instead of* steps 1 to 3 (running both would add a second scan to
the Concatenation group). Quit the session's mrLoadRet window first (**File > Quit**). The
stimfiles must be in `Etc` (the `cp -n` commands of step 1).

```python
from mrpytools.analysis.concat import concat_tseries
from mrpytools.analysis.eventrelated import event_related
from mrpytools.core.mlr import close_session, open_session
from mrpytools.core.ui import configure_logging
from mrpytools.core.view import new_view, view_set
from mrpytools.edit.setstimfile import set_stimfile

configure_logging(log_file=None)        # print the messages in the terminal

home = "~/data/s012320261211"

# step 1: stimfiles 1, 2, 4 and 5 to scans 1 to 4 of group Raw (prints the listing, saves)
set_stimfile(home, association=[1, 2, 4, 5])

open_session(home)
v = new_view()

# step 2: the dialog's default settings, all the scans of group MotionComp
view_set(v, "curGroup", "MotionComp")
params = concat_tseries(v, just_get_params=True, default_params=True)
concat_tseries(v, params)

# step 3: the dialogs' default settings, with the variable chosen
view_set(v, "curGroup", "Concatenation")
params = event_related(v, just_get_params=True, default_params=True)
params.scanParams[0, 0].stimvolVarInfo.varname = "contrast"     # the settings of scan 1
event_related(v, params)
close_session()
```

`params` holds the dialogs' fields under the same names: for the concatenation, e.g.
`params.filterCutoff` and `params.scanList` (the scans, all by default); for the analysis,
`params.applyFiltering`, and for each scan its `params.scanParams[0, s - 1]`, with `hdrlen` and,
in `stimvolVarInfo`, `varname`, `taskNum` and `segmentNum`. `set_stimfile` prints the listing of
step 1, flag lines included, and saves without a question: read the flags. A wrong association
(a number no stimfile has, too few numbers) raises an error and saves nothing.

> **If you know MATLAB mrTools:** the MATLAB version is
>
> ```matlab
> cd ~/data/s012320261211
> v = newView;
> v = viewSet(v, 'curGroup', 'MotionComp');
> [v, params] = concatTSeries(v, [], 'justGetParams=1', 'defaultParams=1');
> v = concatTSeries(v, params);
> v = viewSet(v, 'curGroup', 'Concatenation');
> [v, params] = eventRelated(v, [], 'justGetParams=1', 'defaultParams=1');
> params.scanParams{1}.stimvolVarInfo.varname = 'contrast';
> v = eventRelated(v, params);
> ```
>
> after `setStimfile` in the session folder, answering `[1 2 4 5]` and `y`. For MATLAB's numbers
> in mrPyTools, `event_related(v, params, matlab=True)` (step 3).

## Without mgl

If your experiment did not run with mgl, give mrPyTools the times of the events in a file per
run: a `.mat` file in `Etc` holding `mylog`, a struct whose field `stimtimes_s` is a list with one
array per condition, the onset times of its events in seconds from the start of the run's first
volume (junk frames included), and `stimNames`, the conditions' names. For example, for run 1:

```python
import os

import numpy as np

from mrpytools.io.matfile import savemat

etc = os.path.expanduser("~/data/s012320261211/Etc")
names = ["contrast=25", "contrast=50", "contrast=100"]
onsets = {                                 # each run's onset times of each condition (in the
    1: [[19.5, 37.5, 61.5],                # order of names), in seconds from the start of the
        [25.5, 49.5],                      # run's first volume, junk frames included
        [31.5, 55.5, 72.0]],
}                                          # (and runs 2, 3 and 4 the same way)
for run, times in onsets.items():
    path = os.path.join(etc, f"run{run:02d}_events.mat")
    if os.path.exists(path):
        raise SystemExit(f"{path} exists already: nothing written")
    savemat(path, {"mylog": {"stimtimes_s": [np.asarray(t, float) for t in times]},
                   "stimNames": names})
```

Each event goes into the volume whose start is nearest to its time (a time exactly half-way goes
to the later volume), and the analysis subtracts the junk frames as it does for mgl stimfiles.
The event-related analysis uses the onsets only; a field `stimdurations_s` with the events'
durations, laid out like `stimtimes_s`, is read by GLM analysis (v2).

Link each file to its run of group Raw, with the mrLoadRet window closed (**File > Quit**):

```python
from mrpytools.core.mlr import close_session, open_session
from mrpytools.core.view import new_view, view_set

open_session("~/data/s012320261211")
v = new_view()
for run in range(1, 5):                  # scan n of group Raw: runNN_events.mat (saved at once)
    view_set(v, "stimFileName", f"run{run:02d}_events.mat", run, "Raw")
close_session()
```

In the window, the same is **Edit > Scan > Link Stimfile** on each run of group Raw. (`mrpytools
set-stimfile` lists only files named like mgl's stimfiles; it keeps the links of other files.) In
step 3 the second dialog then has no varname: the files define the conditions, named by
`stimNames` (1, 2, 3, ... without it).

Two other kinds of file are read the same way: a *stimvol* file, holding `stimvol`, one array per
condition of the volume numbers of its events (counted from 1 for the run's first volume, junk
frames included), and `stimNames` -- run 1's events above are the volumes `[14, 26, 42]`,
`[18, 34]` and `[22, 38, 49]` --, and an AFNI-style file, holding `stimts`, an array of volumes ×
conditions that is 1 at each condition's events and 0 elsewhere. MATLAB mrTools reads all of
these, and the same links.

## If something goes wrong

**"No associated stimfile with scan … in group …"** when the analysis starts: none of the runs of
that scan is linked to a stimfile. Do step 1. If you did it with `mrpytools set-stimfile` while the
window was open, the window does not know: quit it (**File > Quit**) and open the session again.

**"(getStimvol) This scan is a concatenation of … runs"**: the runs of the concatenation do not
each have exactly one stimfile, and the message says which, e.g. "run 2 (MotionComp scan 2, made
from Raw scan 2) has no stimfile" (a run linked to two stimfiles is refused too). Link one
stimfile to each run in group Raw (step 1) and run the analysis again; there is no need to
concatenate again. If a run belongs to another experiment, concatenate only the runs of this one.
A run with no events on purpose can stay: link it to a stimvol file that holds none (`stimvol`
an empty list; the message says how).

**A stimfile counts fewer volumes than its run has frames** (set-stimfile flags it). Either the
stimulus program was stopped before the scanner, and its events are right, or it started late or
missed volumes from the scanner, and then all its later events are early. Find out which before
you analyse: **Edit > Scan > Edit Stimfile** draws the stimfile's volume pulses, numbered, above
its trials. A gap in the pulses is a missed volume; pulses that stop early, with the trials, are a
stopped run. To find which stimfile belongs to which run, compare the start and end times of the
listing with each run's AcquisitionTime, in the `.json` file dcm2niix wrote beside it (tutorial
1); the clocks of the scanner and of the stimulus computer may differ a little, but the order and
the gaps match. A stimfile counting a few volumes *more* than the run: the scanner sent pulses for
volumes that are not in the run's file (some scanners do so for dummy volumes they discard at the
start), which shifts every event late by that many volumes. Edit Stimfile deletes spurious
volumes (after a backup); mgl's `myscreen.ignoreInitialVols` setting avoids them in future
sessions.

**"(getStimvol) Removing … event(s) from concatenated scan … since they happen after the last
volume …"**: a run's stimfile holds events after the end of the run (the scan was stopped before
the stimulus program, or the stimfile belongs to a longer run); the message names the run. The
events within the run are used; check the links if you did not expect this.

**"(getStimvolFromVarname) !!! Removing … trials that occurred before scanning !!!"**: the
stimulus program started trials before the scanner's first volume pulse; mgl numbers them volume
0, and they are left out. It happens when the program does not wait for the scanner: setting
`task{1}.waitForBacktick = 1` in an mgl program makes its first trial wait for the first pulse.

**"No stim volumes found"** after "(getStimvolFromVarname) Could not find variable contrast in task
1 phase 1": the variable is not in the task (or the phase) the analysis looked in. Typically the
stimulus program ran mgl's fixation task as task 1 and the stimulus as task 2 (step 3, taskNum).
Run step 3 again with the right taskNum or phaseNum.

**The conditions in the plot's legend are not the ones you wanted** (orientation=0 and
orientation=90 instead of the contrasts): another variable was analysed. Run step 3 again with the
right varname. With the same saveName a question, "erAnal.mat already exists", asks how to save:
Merge (the new results replace those of the scans you analysed again), Rename or Overwrite.

**"(makescm) Your hdrlen in volumes … is greater than the length of your scan …"**: the scan's
frame period is far too short, e.g. 0.0015 s for a TR of 1.5 s: a header whose time unit says
milliseconds for a value in seconds, kept by answering No to "Abnormal frame periods have been
detected" in tutorial 1 (see there). Typing hdrlen in frames instead of seconds does not cause it:
17 would silently estimate fewer lags (12 frames, 18 s).

**"(getr2) Design covariance matrix … is rank …"**: the model cannot tell some of its unknowns
apart, typically because a condition has no events, because every trial counts in two conditions
(a varname with a comma, step 3), or because the events follow each other at a fixed interval
(deconvolution needs intervals that vary). The estimates are then not unique.

**The responses look shifted in time, or the r2 map has no structure**: check the links (step 1)
and the junk frames. A wrong link, or a stimfile numbering its volumes from another start than the
run's first frame, moves every event.

## What's next

The event-related analysis estimates responses without assuming their shape. The GLM, which
assumes a shape for the response, estimates an amplitude for each condition and tests contrasts
between conditions (**Analysis > GLM analysis (v2)**): [tutorial 5](05_glm.md) continues with this
session. Results can also be shown on the subject's surfaces and flat maps, once they are imported.
