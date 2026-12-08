# Showing your own maps in the mrLoadRet window: `mr_disp_overlay`

`mr_disp_overlay` puts a map you computed in Python -- a temporal SNR, a correlation, a difference
between conditions, anything with one number per voxel -- into the mrLoadRet window as an overlay,
drawn on the anatomy like any analysis' overlay: you move through slices and scans, change its
colours and clipping, and with **Plots > Interrogate Overlay** a click on a voxel shows its time
series. In IPython the prompt stays usable while the window is open, so you can compute the next
map and add it to the same window. It is the Python version of mrTools' `mrDispOverlay`.

Start with "Before you start" and the quick start, then go to the recipe you need: each begins
with a "Needs:" line naming the earlier blocks it uses. The page assumes the words of the
[tutorials](tutorials/README.md) (a *session*, its *groups* and *scans*, the *view*).

> **If you know MATLAB mrTools:** `mr_disp_overlay(map, scan, group)` is
> `mrDispOverlay(map, scanNum, groupNum)` with the same arguments, options and results. One habit
> changes: do not start the mrLoadRet window first. A window opened by `mrpytools gui` is another
> program, which your Python cannot reach (`get_mlr_view()` does not see it); the first
> `mr_disp_overlay` call opens the window in your Python itself. "If you know MATLAB mrTools",
> near the end, lists the other differences that change code.

## The example session

The examples use the made-up session of tutorials [4](tutorials/04_event_related.md) and
[5](tutorials/05_glm.md), `~/data/s012320261211`: four runs in group Raw (128 frames each, the
first 8 of them junk frames, a frame every 1.5 s); in group Concatenation one scan of 4 × 120 =
480 frames, which tutorial 4 made from the motion-compensated runs of group MotionComp; the runs'
stimfiles linked (gratings of 25, 50 or 100 % contrast, the variable `contrast`); tutorial 4's
event-related analysis `erAnal`; the session anatomy `Anatomy/anat_t1.nii`. Two groups of voxels
respond: `visual`, more strongly the higher the contrast, and `late`, equally at every contrast
and 1.5 s later. Use your own session and names. The numbers quoted come from a stand-in of this
session ("Where the numbers come from", at the end).

## Before you start

**Set up.** In a terminal, activate mrPyTools' venv, install IPython into it (a Python prompt
that keeps the window alive while it waits for your next line), let tcsh find the new command,
and start IPython **from a folder outside any session**, such as your home folder:

```sh
source ~/proj/mrPyTools/.venv/bin/activate.csh
pip install ipython
rehash
cd ~
ipython
```

`pip install ipython` and `rehash` are needed once. (In zsh or bash the first line is `source
~/proj/mrPyTools/.venv/bin/activate`; `rehash` is tcsh's.) Why not from a session folder: a call
that finds no session open opens the current folder's session -- writable, unless a session was
open read-only earlier --, as MATLAB's mrGlobals does. The window needs PySide6 and vispy, which
the 'gui' extra installs (README.md, "Install"): `python -c "import PySide6, vispy"` prints
nothing when they are there. Paste each block of this page whole into IPython.

**Explore data read-only**, with `open_session(folder, read_only=True)` (the quick start does):
nothing is written into the session -- no analysis, no scan, not even `mrLastView.mat`, the file
in which the window remembers what it showed. Read-only sticks to the folder for the rest of the
Python process: opened again -- by `open_session(folder)`, or by a call that finds no session open
--, the session is read-only again, with a warning that says so. And once a session has closed
read-only, a call that finds no session open opens the current folder's session read-only too,
whichever it is: **"(mrGlobals) No session was open: opened the current folder's session, …,
read-only -- a session was open read-only earlier in this process"**. Still, open your session
yourself. To write into it, open it with `open_session(folder, read_only=False)` (the "Saving"
recipe).

**Closing the window closes the session** ("Where your map goes"). Before the next block, open it
again and make a new view:

```python
open_session("~/data/s012320261211", read_only=True)
v = new_view()
```

The old `v` belongs to the closed session: blocks that use it fail, with errors such as
`TypeError: unsupported operand type(s) for +: 'NoneType' and 'int'` or `ValueError: (loadScan) No
group Raw`. While a window is open, do not run `open_session`: it closes the session under the
window. Close the window first.

**Maps and groups.** A map is an array of the scan's size: one number per voxel, in the scan's
order -- x, then y, then slices (`view_get(v, "scanDims", 1, "Raw")`); one computed from the time
series has that shape by construction. Groups are given by name ("Raw", "Concatenation") or by
number. Names are safer: the numbers differ between sessions (in the tutorials' session
Concatenation is group 3, after MotionComp).

## Quick start: a temporal-SNR map in IPython

The temporal signal-to-noise ratio (tSNR) of a voxel is the mean of its time series divided by its
standard deviation: a quick check of a run's quality.

```python
import os

import numpy as np

from mrpytools.analysis.dispoverlay import get_mlr_view, mr_disp_overlay
from mrpytools.analysis.eventrelated import load_scan
from mrpytools.core.mlr import mlr, open_session
from mrpytools.core.view import new_view, view_get, view_set

open_session("~/data/s012320261211", read_only=True)    # read-only: nothing is written
v = new_view()                     # a view of the session, to read it with (it has no window)

d = load_scan(v, 1, "Raw")         # scan 1 of group Raw, without its junk frames
mean = d.data.mean(axis=3)         # d.data: x × y × slices × frames; MATLAB's mean(d.data, 4)
tsnr = mean / d.data.std(axis=3)   # the temporal SNR of every voxel
w, analysis = mr_disp_overlay(tsnr, 1, "Raw", overlayName="tSNR")
```

The mrLoadRet window opens on the session, showing group Raw, scan 1, with the overlay tSNR, and
the prompt comes back. The first call says **"(mrDispOverlay) Qt's event loop turned on in
IPython (as %gui qt does): the window stays live while the prompt waits"**: IPython now runs the
window between your lines, as MATLAB runs mrLoadRet beside its prompt. For the example, the map is
about 150 in the region of intensity 120 -- 120 over the noise's 0.8 -- and lower where voxels
respond (their responses add to the standard deviation). Tick **Plots > Interrogate Overlay** and
click a voxel: a graph window shows its time series and its spectrum (timecoursePlot, the
interrogator mrDispOverlay gives an overlay by default).

`w` is the window's view: what the window shows. `get_mlr_view()` gives it too, at any time. To
add a map to this window, pass it as the fourth argument:

```python
mr_disp_overlay(mean, 1, "Raw", get_mlr_view(), overlayName="mean intensity")
```

The overlay popup now lists tSNR and mean_intensity (an overlay name is made a valid MATLAB name:
the space becomes `_`). Change the colours and clipping in the window as for any overlay
(**Edit > Overlay > Edit Overlay**), or give them in the call ("Every option").

> **Python for MATLAB users.** numpy counts from 0: the window's voxel (12,12,5) is
> `tsnr[11, 11, 4]`, and `axis=3` is MATLAB's dimension 4; mrPyTools' functions keep MATLAB's
> numbers (scan 1, group 1, slice 5). A list `[m1, m2]` is MATLAB's cell array `{m1, m2}`, `None`
> is `[]`, `_` takes an output you do not want (MATLAB's `~`). `*` multiplies element by element
> (MATLAB's `.*`), `@` is the matrix product (MATLAB's `*`). `x[..., None]` adds a last dimension
> of size 1, so that a map subtracts from every frame (MATLAB's implicit expansion); `[f(s) for s
> in scans]` is a list of `f`'s results, one per scan. Optional arguments are named:
> `hrf_double_gamma(sample_duration=1.5, default_params=True)`.

## Where your map goes

Overlays belong to an *analysis*, which belongs to a group. The window opens as `mrpytools gui`
does, restoring `mrLastView.mat`: the bases, ROIs and analyses it showed when the session was last
closed. The map goes into the group's current analysis -- the one the window's Analysis popup
shows, say `erAnal` in group Concatenation after tutorial 4, or the GLM analysis after tutorial 5
--, after its own overlays; the analysis' file is not changed, the map lives in the window
(MATLAB's mrDispOverlay does the same). Without one, it goes into a new analysis,
`mrDispOverlayAnal` (the option `analName` names it otherwise).

The window is set to the map's group and (first) scan, and the map is drawn on the base anatomy.
A window that shows only black had no anatomy to restore -- without `mrLastView.mat` only an
`Anatomy/*.img` file is loaded by itself --, and without one the map is not drawn either: **File >
Base anatomy > Load** loads yours.

A call **with** the window's view (`get_mlr_view()`) adds to that window and redraws it. A call
**without** a view opens another window each time, as MATLAB's does; `get_mlr_view()` then gives
the last one opened, saying **"(getView) Multiple figures open, returning last one"**.

**Closing the last window, or File > Quit, ends the session**, as MATLAB's mrQuit: unless the
session is read-only, `mrLastView.mat` is saved with the analyses the window showed -- your maps in
them --, so that they come back the next time the window opens; then the session is closed, with
every view a script made of it. Closing one of several windows closes only that one and saves
nothing.

## Recipes

### Temporal SNR of every run (a map per scan)

**Needs:** [the quick start](#quick-start-a-temporal-snr-map-in-ipython) (its imports and `v`).

The quick start's tSNR counts a slow drift of the signal as noise. This version takes out each
voxel's linear trend first -- a drift along a straight line; slow wiggles of other shapes stay in
-- and computes it for every run of the group, one map per scan:

```python
def tsnr_map(data):
    """Each voxel's mean over the SD of its time series around its linear trend (NaN: constant)."""
    n = data.shape[3]
    t = np.arange(n) - (n - 1) / 2                     # time, centred on 0
    mean = data.mean(axis=3)
    slope = (data * t).sum(axis=3) / (t ** 2).sum()    # each voxel's trend
    rest = data - mean[..., None] - slope[..., None] * t
    sd = np.sqrt((rest ** 2).sum(axis=3) / (n - 2))
    return np.divide(mean, sd, out=np.full(mean.shape, np.nan), where=sd > 0)


scans = list(range(1, view_get(v, "nScans", "Raw") + 1))    # every scan of the group: 1 to 4
maps = [tsnr_map(load_scan(v, s, "Raw").data) for s in scans]
mr_disp_overlay(maps, scans, "Raw", get_mlr_view(), overlayName="tSNR detrended")
```

A list of maps with a list of scans gives **one** overlay, `tSNR_detrended`, with a map for each
scan (one map with several scans installs it for each; several maps with **one** scan give several
overlays: the recipe after next). NaN is not drawn, so voxels without signal stay blank. The
made-up example has no drift: both versions are about 150 in the region of intensity 120. Move the
window's scan slider to see each run's map -- or move it from IPython:

```python
w = get_mlr_view()
view_set(w, "curScan", 2)                     # viewSet(getMLRView, 'curScan', 2): the slider
mlr.refresh_display(view_get(w, "viewNum"))   # refreshMLRDisplay(viewNum): the image follows
```

### Correlation with the stimulus model (a signed map)

**Needs:** [the quick start](#quick-start-a-temporal-snr-map-in-ipython) (its imports and `v`).

Which voxels follow the stimulus? Correlate each voxel's time series with the response the stimuli
predict: their events convolved with a hemodynamic response function (HRF).

```python
from mrpytools.analysis.glm import make_glm
from mrpytools.analysis.glmv2.hrf import hrf_double_gamma
from mrpytools.analysis.stimvol import get_stimvol

d = load_scan(v, 1, "Concatenation")   # the four runs, as concatTSeries processed and joined them
d = get_stimvol(d, "contrast")         # the frames of each condition's events (d.stimvol)
_, hrf = hrf_double_gamma(sample_duration=d.tr, default_params=True)   # one value per frame
d = make_glm(d, hrf / hrf.max())       # d.scm: each condition's predicted response, a column each
model = d.scm.sum(axis=1)              # the response to all the stimuli: sum(d.scm, 2)

y = d.data - d.data.mean(axis=3, keepdims=True)    # each voxel's series minus its mean
r = (y @ model) / np.sqrt((y ** 2).sum(axis=3) * (model @ model))
mr_disp_overlay(r, 1, "Concatenation", get_mlr_view(), overlayName="r",
                colormapType="setRangeToMaxAroundZero", cmap="hotColdCmap", clip=[0.2, -0.2])
```

- `get_stimvol` reads each condition's events from the runs' stimfiles, as the analyses do:
  `d.stimvol` holds, for each condition, the frames of the concatenation in which its events start
  (from 1, junk frames left out), `d.stimNames` their names (`contrast=25`, ...).
- `hrf_double_gamma` is GLM_v2's canonical HRF (hrfDoubleGamma) with its default parameters, one
  value per frame of `d.tr` = 1.5 s, made without its dialog and scaled to a peak of 1 here.
- `make_glm` (MATLAB's makeglm) convolves each condition's events with the HRF run by run, then
  processes the model as concatTSeries processed the data -- each run's linear trend taken out,
  its high-pass filter, its mean removed: the data no longer hold the slow parts an unprocessed
  model has, which would make r lower and the next recipe's estimates biased (tutorial 4, step 3).
  Taking out the trend is mrPyTools' default; `fix_detrend=False` gives MATLAB's makeglm.
- The overlay: `setRangeToMaxAroundZero` spreads the colours symmetrically around zero (from minus
  to plus the largest absolute value shown in the slice), `hotColdCmap` draws positive values from
  dark red through yellow to white and negative ones from dark blue through cyan to white, and the
  clip `[0.2, -0.2]` -- its minimum above its maximum -- hides the values between −0.2 and 0.2.

**The clip is a display setting, not a statistical threshold.** It was chosen by looking at this
map: in the example every voxel without a response stays below it (the largest |r| among them is
0.16) and every responding voxel is above it (the smallest r is 0.22). The r of the 5520 voxels
without a response scatter around 0 with a standard deviation of 0.046, about 1/√480 for its 480
frames, because the example's noise is independent from frame to frame; real fMRI noise is
correlated from one frame to the next, which widens that scatter -- for a correlation of 0.3
between neighbouring frames, by about a fifth in this design --, so judged against the white-noise
spread 1/√480 a voxel's r overstates the evidence. To test which voxels respond, use the GLM
analysis (tutorial 5).

**On a full-size session** one scan of 104 × 104 × 72 voxels and 480 frames is 3 GB in double
precision, and this recipe holds two copies (`d.data`, `y`). Load it in single precision
(`load_scan(v, 1, "Concatenation", precision="single")`: half the memory), delete large arrays you
no longer need (`del y`), or work slice by slice: `load_scan(v, 1, "Concatenation", [5, 5])` reads
slice 5 alone.

### A difference between two conditions (several overlays for one scan)

**Needs:** [the quick start](#quick-start-a-temporal-snr-map-in-ipython) (`mean`), and `d` from
[the correlation recipe](#correlation-with-the-stimulus-model-a-signed-map).

Does the response grow with contrast? Estimate each condition's response in every voxel with the
correlation recipe's model -- one column per condition, fitted by least squares -- and show the
responses to 100 % and to 25 % contrast and their difference as three overlays of one scan:

```python
pct = 100 * (d.data - 1)        # percent signal change: concatTSeries made each run's mean 1
n = pct.shape[3]
betas, *_ = np.linalg.lstsq(d.scm, pct.reshape(-1, n).T, rcond=None)   # MATLAB's d.scm \ data
peak = betas.reshape((-1,) + pct.shape[:3])        # each condition's map: its response's peak
names = [str(s) for s in np.ravel(d.stimNames)]    # contrast=25, contrast=50, contrast=100
c100, c25 = peak[names.index("contrast=100")], peak[names.index("contrast=25")]

inside = mean > 0.5 * np.percentile(mean, 99)      # a rough brain mask, from the quick start
maps = [np.where(inside, m, np.nan) for m in (c100, c25, c100 - c25)]
mr_disp_overlay(maps, 1, "Concatenation", get_mlr_view(),
                overlayNames=["contrast100", "contrast25", "difference"],
                colormapType="setRangeToMaxAroundZero", cmap="hotColdCmap")
```

Several maps with one scan give several overlays, named by `overlayNames` (used as given); an
option with one value applies to all of them, a list gives each its own (`clip=[[0.2, -0.2],
[0.2, -0.2], [0.3, -0.3]]`, say). `pct` is percent signal change because concatTSeries'
percentSignal option, on by default, divided each run by its mean (without it `d.data` keeps the
scanner's units); so `pct` has mean 0 in every run, as make_glm made the model's columns, and the
fit needs no constant column.

Because the HRF was scaled to a peak of 1, each estimate is about the peak of the condition's
response in percent signal change, for a response shaped like the HRF: in the example, 0.96, 1.44
and 1.92 % on average over the voxels of `visual`, whose responses peak at 1, 1.5 and 2 %. Even
without noise these would be 3 to 4 % low (0.96, 1.45 and 1.94): the example's response is not
exactly the canonical HRF. How much such a misfit biases the estimates depends on the processing --
without the high-pass filter (Concatenate's filterType 'Detrend only') the same fit is 2 to 7 %
high. A response of another timing is misjudged more (tutorial 5, "HRF models"): the responses of
`late`, 1.5 % but 1.5 s later than the HRF, come out between 0.79 and 0.87 %, smaller the higher
the contrast although they are equal -- 0.87, 0.84 and 0.80 % even without noise. In this design
most of that shortfall comes with the high-pass filter: with 'Detrend only' they would be 1.23 to
1.27 %, 15 to 18 % low. A wrong HRF can make equal responses look different. The difference is
about 1 % in the voxels of `visual` and about 0 in those of `late` (−0.07 % without noise).

The mask: a voxel outside the brain has a tiny mean, so a little noise is a huge percent signal
change that would dominate the colour scale. `mean` (scan 1's mean image; the concatenation has
the same voxels) keeps the voxels brighter than half the level of the brightest ones (its 99th
percentile), and `np.where` puts NaN, which is not drawn, everywhere else. Look at the mask before
you trust it -- `mr_disp_overlay(inside * 1.0, 1, "Raw", get_mlr_view(), overlayName="mask")`
shows it --: coil sensitivity can make the middle of the brain darker than its edges (at 7 T
especially), and this cut then drops it.

### Into an existing analysis, such as erAnal

**Needs:** [the quick start](#quick-start-a-temporal-snr-map-in-ipython) (its imports and `v`),
and `r` from [the correlation recipe](#correlation-with-the-stimulus-model-a-signed-map).

A map can join an analysis saved in the session: pass the analysis instead of the group. Here the
correlation map joins tutorial 4's event-related analysis, so that a click shows that analysis'
estimated responses for the voxel:

```python
from mrpytools.io.session import load_analysis_file

er = load_analysis_file(os.path.join(view_get(v, "homeDir"), "Concatenation", "erAnal",
                                     "erAnal.mat"))     # the session's folder, then the file
mr_disp_overlay(r, 1, er, get_mlr_view(), overlayName="correlation",
                interrogator="eventRelatedPlot", colormapType="setRangeToMaxAroundZero",
                cmap="hotColdCmap", clip=[0.2, -0.2])
```

The window now has erAnal loaded in group Concatenation, with its overlay r2 and the new overlay
correlation, which is current (an erAnal loaded before, with any maps you had added to it, is
replaced). With **Plots > Interrogate Overlay** on, a click runs eventRelatedPlot: the voxel's
time series with the events marked and its estimated response to each condition, titled with the
voxel and erAnal's r2 there (at the example's voxel (12,12,5) "Voxel (12,12,5): r2=0.394").
Without `interrogator=` a click would run timecoursePlot, as in MATLAB (`fix_interrogator=True`
takes the analysis' own, for an analysis passed this way). Nothing is written into erAnal.mat. Use
an overlay name the analysis does not have: its overlay of the same name (`r2`) would be replaced.

### Saving without showing, and loading it later

**Needs:** [the quick start](#quick-start-a-temporal-snr-map-in-ipython) (its imports), and `r`
from [the correlation recipe](#correlation-with-the-stimulus-model-a-signed-map).

With `saveName`, and no view, the map is saved as an analysis and nothing is shown -- MATLAB's
rule. Saving writes into the session: do it on the example session or a copy of your own, with a
name the session does not have yet. Close the window first (`open_session` below closes the
session the window shows), then:

```python
from mrpytools.core.ui import configure_logging

configure_logging(log_file=None)        # print mrPyTools' messages here (the Saving line)
open_session("~/data/s012320261211", read_only=False)   # writable: the save writes into it
v = new_view()
mr_disp_overlay(r, 1, "Concatenation", None, saveName="rMap", overlayName="r",
                colormapType="setRangeToMaxAroundZero", cmap="hotColdCmap", clip=[0.2, -0.2])
open_session("~/data/s012320261211", read_only=True)    # back to read-only for exploring
v = new_view()
```

It says **"Saving …...done"** with the file's path,
`<session>/<group>/<analysis type>/<saveName>.mat` -- here
`…/Concatenation/mrDispOverlayAnal/rMap.mat`: a new analysis' type is its `analName`. (Without
`configure_logging`, while no window is open, that line goes only to mrPyTools' log.) Into a view
whose group has a current analysis -- the window's restored erAnal through `get_mlr_view()`, say
-- the maps join that analysis, which is then renamed `saveName` and saved whole, with all its
overlays (`Concatenation/erAnal/rMap.mat`). Running the block again merges into the file it
wrote: an existing file is handled as **File > Analysis > Save** handles it -- Merge, Rename or
Overwrite, as the overwritePolicy preference says; without a window the question takes its first
answer, Merge. In a session open read-only the call is refused before anything is written. Load
the analysis later in a script:

```python
from mrpytools.edit.filesave import load_analysis

view_set(v, "curGroup", "Concatenation")
load_analysis(v, "mrDispOverlayAnal/rMap.mat")    # a path in the group's folder
print(view_get(v, "overlayNames"))
```

or in the window: **File > Analysis > Load**, then the file in the group's mrDispOverlayAnal
folder.

### Maps made by other programs: `mrpytools disp-overlay`

**Needs:** [the quick start](#quick-start-a-temporal-snr-map-in-ipython) (its imports and `v`),
`r` from [the correlation recipe](#correlation-with-the-stimulus-model-a-signed-map) and `peak`
from [the difference recipe](#a-difference-between-two-conditions-several-overlays-for-one-scan).

A map made by FSL, AFNI, SPM or your own code and saved as a NIfTI file is shown from a terminal
with `mrpytools disp-overlay`. To try it, write two of the maps above as NIfTI files with the
scan's header (its size, voxel size and position), into a new folder outside the session -- a
session open read-only refuses files inside its own folder:

```python
from mrpytools.io import nifti

folder = os.path.expanduser("~/mr_disp_overlay_maps")   # a new folder
os.makedirs(folder)                # an error if it exists: no file of yours is overwritten
hdr = view_get(v, "niftiHdr", 1, "Concatenation")       # the scan's NIfTI header
nifti.write_nifti(os.path.join(folder, "r.nii"), r.astype(np.float32), hdr, "float32")
frames = np.moveaxis(peak, 0, -1).astype(np.float32)    # x × y × slices × conditions
nifti.write_nifti(os.path.join(folder, "peaks.nii"), frames, hdr, "float32")
```

Then, in a terminal with the venv active:

```sh
mrpytools disp-overlay --read-only ~/data/s012320261211 ~/mr_disp_overlay_maps/r.nii --group Concatenation --cmap hotColdCmap --colormap-type setRangeToMaxAroundZero --clip 0.2 -0.2
```

The window opens with the map as overlay `r` of scan 1 (by default an overlay is named after its
file); the command ends when you close the window. `--read-only` writes nothing into the session,
not even `mrLastView.mat`. Keep it -- or `--save-name NAME` -- right after `disp-overlay`: a
command cut short at a space then cannot open a writable window. Every frame of a 4-D file is a
map, so the three conditions' peaks are three overlays:

```sh
mrpytools disp-overlay --read-only ~/data/s012320261211 ~/mr_disp_overlay_maps/peaks.nii --group Concatenation --overlay-names contrast25 contrast50 contrast100
```

(Without `--overlay-names` they are named `peaks (frame 1)`, `peaks (frame 2)` and `peaks (frame
3)`.) With `--save-name` the maps are saved as an analysis, without the window:

```sh
mrpytools disp-overlay --save-name rFromFile --group Concatenation ~/data/s012320261211 ~/mr_disp_overlay_maps/r.nii
```

It ends with **"(mrDispOverlay) Saved …"**, the file's path, here
`Concatenation/mrDispOverlayAnal/rFromFile.mat` in the session; an existing file is refused unless
you add `--overwrite`. A file is fitted to the scan as **File > Import > Overlay** fits it, whose
reader the command uses:

- A map with the scan's x, y and slices goes in voxel for voxel; the position its header gives is
  not used. A map FSL computed from one of the session's runs on that run's voxels (FEAT's
  `stats/zstat1.nii.gz`, say) is of this kind -- and so is a file reoriented afterwards (FSL's
  `fslreorient2std`) whose size did not change, which lands flipped or turned unless `--use-sform`
  resamples it through its sform.
- A map of other dimensions is resampled into the scan through the two sforms, the file's and the
  scan's in the session, by the interpMethod preference (nearest by default; `--interp-method
  linear` or `spline`). That is right only when both are in the same coordinates: after mrAlign's
  export (tutorial 3) the scans' sforms are in the canonical volume's coordinates, not the
  scanner's that a run's own NIfTI header gives, and a map in a standard space (MNI) is in neither.
- A map of other dimensions whose sform is empty is refused, before anything is shown or saved.
- NIfTI files (`.nii`, `.nii.gz`, `.hdr`/`.img`) and a `.mat` file holding one array are read.
  AFNI's own format (`+orig.BRIK`) is not: convert it first (AFNI's `3dAFNItoNIFTI`).

`mrpytools disp-overlay --help` lists every option -- mrDispOverlay's as flags (`--scan`,
`--name`, `--range`, `--clip`, `--cmap`, `--interrogator`, `--anal-name`, ...) -- with examples.
The exit status is 0 when the window was closed (or the analysis saved), 1 when the command
refused -- before anything was shown or saved -- or failed, 2 for wrong arguments and 130 for
Ctrl-C.

### A picture for a figure

**Needs:** [the quick start](#quick-start-a-temporal-snr-map-in-ipython) (its imports), and `r`
from [the correlation recipe](#correlation-with-the-stimulus-model-a-signed-map).

The image of a slice, with the anatomy and the overlay as mrLoadRet draws them, is an array you
can save. Use a view without a window, load the anatomy into it, and install the map there:

```python
from vispy.io import write_png      # vispy, which the window uses: writes a PNG without Qt

from mrpytools.io.anat import load_anat
from mrpytools.render.display import refresh_display

fig_view = new_view()                       # a view without a window
load_anat(fig_view, "anat_t1.nii")          # the session anatomy, from its Anatomy folder
mr_disp_overlay(r, 1, "Concatenation", fig_view, overlayName="r",
                colormapType="setRangeToMaxAroundZero", cmap="hotColdCmap", clip=[0.2, -0.2])
view_set(fig_view, "sliceOrientation", "axial")
view_set(fig_view, "curSlice", 5)           # the number the window's slice slider shows
img = refresh_display(fig_view).img         # rows × columns × 3 (red, green, blue: 0 to 1)

figures = os.path.expanduser("~/mr_disp_overlay_figures")   # a new folder for the picture
os.makedirs(figures)
write_png(os.path.join(figures, "r_slice5.png"), np.round(255 * img).astype(np.uint8))
```

`refresh_display` is mrLoadRet's drawing of the view (MATLAB's refreshMLRDisplay) without a
window: the slice of the current base -- the anatomy just loaded -- with the current overlay
blended in where it is not clipped. Choose the orientation (`"sagittal"`, `"coronal"` or
`"axial"`) and the slice with `view_set`. The PNG has a pixel per pixel of the slice: scale it up
in the program that makes your figure. (With matplotlib installed -- it is not in the venv --,
`matplotlib.image.imsave(path, img)` saves it too; `matplotlib.image` does not import pyplot,
which in IPython can turn on an event loop of its own: "Troubleshooting".)

## Where you can call it from

| where you call it | what the call does |
|---|---|
| IPython | opens the window and returns at once; the first call turns IPython's Qt event loop on when no event loop runs (what `%gui qt` does), so the window stays live while the prompt waits |
| a Jupyter notebook | the same: the window runs beside the notebook (`%gui qt` in a cell first, or let the first call turn it on) |
| a plain script (`python myscript.py`), and the plain `python` prompt | shows the window and **waits until you close it**, as matplotlib's `show()` does (a script would end, and its window with it); `block=False` returns at once, and `wait_for_windows()` waits at the end |
| code that runs inside the mrLoadRet program (a plugin, an interrogator) | returns at once and never waits |
| a terminal, for maps saved as image files | `mrpytools disp-overlay` (the recipe "Maps made by other programs") |

A plain script shows its maps with one call, which waits until you close the window. Save this as
`tsnr_all_runs.py`:

```python
"""tsnr_all_runs.py: the temporal SNR of every run of group Raw, in the mrLoadRet window."""
from mrpytools.analysis.dispoverlay import mr_disp_overlay
from mrpytools.analysis.eventrelated import load_scan
from mrpytools.core.mlr import open_session
from mrpytools.core.view import new_view, view_get

open_session("~/data/s012320261211", read_only=True)
v = new_view()
scans = list(range(1, view_get(v, "nScans", "Raw") + 1))    # every scan of the group: 1 to 4
maps = []
for scan in scans:
    data = load_scan(v, scan, "Raw").data
    maps.append(data.mean(axis=3) / data.std(axis=3))
mr_disp_overlay(maps, scans, "Raw", overlayName="tSNR")      # waits until the window is closed
print("The window was closed")
```

and run it in the venv, in the folder that holds it:

```sh
python tsnr_all_runs.py
```

Ctrl-C in the terminal closes the window (as File > Quit) and stops the script. A script that
makes several calls gives the first `block=False` (later calls into `get_mlr_view()` do not wait)
and ends with `wait_for_windows()` (from `mrpytools.analysis.dispoverlay`), which waits until the
window is closed. In IPython leave `block` alone: with `block=False` the call does not turn
IPython's event loop on, and the window does not respond until you type `%gui qt`.

## Every option

The options are MATLAB's. Give them as Python keywords -- by their MATLAB names, or by the
snake_case names in the second column -- or as MATLAB's option strings after the view (below), or
both. An option given an empty value (`range=[]`, `saveName=""`) counts as not given.

| option | keyword | default | what it does |
|---|---|---|---|
| overlayName | `overlayName`, `overlay_name` | `'mrDispOverlay'`, or the first of overlayNames | the overlay's name, made a valid MATLAB name (`'my map'` becomes `my_map`); several maps for one scan without overlayNames are `<overlayName>1`, `<overlayName>2`, ... |
| overlayNames | `overlayNames`, `overlay_names` | -- | a name per overlay (several maps for one scan), used as given; missing ones are `<overlayName>n` |
| cmap | `cmap` | the brightest 256 colours of `hot(312)` | the colormap: an n × 3 array of colours, or (mrPyTools only) a colormap's name -- `'hot'`, `'jet'`, `'gray'`, `'cool'`, `'hotColdCmap'`, ... (below). A list gives one per overlay |
| colormapType | `colormapType`, `colormap_type` | `'setRangeToMax'` | how the colours are spread: `'setRangeToMax'` over the values shown in the slice, `'setRangeToMaxAroundZero'` symmetrically around 0, `'normal'` over range, `'setRangeToMaxAcrossSlices'` / `'setRangeToMaxAcrossSlicesAndScans'` over every slice / every scan |
| range | `range` | the smallest and largest value of all the maps (NaN left out) | the colour range of colormapType `'normal'`: `[min, max]`; a list of pairs, one per overlay |
| clip | `clip` | as range | the values shown, the overlay's Min and Max: `[min, max]`; with min above max the values between them are hidden; a list of pairs, one per overlay |
| interrogator | `interrogator` | `'timecoursePlot'` | what a click on the overlay runs when Plots > Interrogate Overlay is on |
| analName | `analName`, `anal_name` | `'mrDispOverlayAnal'` | the name and type of the new analysis (its folder in the group's, when saved); not used when the map joins an existing analysis |
| d | `d` | -- | a value stored as the analysis' `d` for the scan (one scan only), as an analysis keeps its results there |
| params | `params` | -- | a struct or dict whose fields are copied into each overlay's params; `'params.x', 3` sets one field |
| saveName | `saveName`, `save_name` | -- | save the analysis as `<session>/<group>/<analysis type>/<saveName>.mat` (the recipe "Saving"; without a view nothing is shown) |

A colormap's name gives the colormap that name makes with 256 colours, as MATLAB's viewSet
'overlayCmap' evaluates a name (`name(256)`) -- except mrTools' colormaps that begin with grays,
redGreenCmap, coolCmap, hsvDoubleCmap, overlapCmap, cmapExtendedHSV, bicolorCmap and rygbCmap,
which are made with no grays and 256 colours: `name(256)` would put 256 grays before the colours
(most values would be drawn grey), and bicolorCmap(256) and rygbCmap(256) fail in MATLAB.

mrPyTools' own keywords: `show` (None: MATLAB's rule; `False`: never open the window -- MATLAB's
two outputs --; `True`: open it, also with a save name, which then saves first), `block` (None:
decided as in "Where you can call it from"; `True` / `False`: wait / do not wait for the window)
and `fix_interrogator` (`True`: a map joining an analysis passed as the third argument takes the
interrogator of that analysis' overlay of the same name). A keyword that is no option is an error
(TypeError).

MATLAB's option strings work as in MATLAB: `'overlayName=r'`, a name followed by its value
(`'range', [0, 1]`), `'params.x', 3`; the last of repeated options counts, and keywords come
after the strings. They follow the view (None when there is none):

```python
_, a = mr_disp_overlay(tsnr, 1, "Raw", None, "overlayName=tSNR_strings", "clip", [100, 200],
                       show=False)       # (show=False: computed, not shown)
print(a.overlays[0].name, a.overlays[0].clip)
```

One difference: the text after `=` is read, not evaluated. MATLAB evaluates `'clip=0.1 -0.1'` as
0.1 minus 0.1, which is 0; mrPyTools reads the two numbers. Write `'clip=[0.1 -0.1]'` to mean the
same in both. A string naming something that is not an option is ignored with a line saying so.

## What it returns

`mr_disp_overlay` returns two values, `(v, analysis)`:

- `v`: the view the map went into -- the window's while the window is open, or the view you passed
  in; when the window cannot open (no PySide6, no display: "Troubleshooting"), the new view without
  a window that holds the map. None when the call made a view and deleted it again (`saveName`,
  `show=False`), and None when the call waited until the window was closed (a plain script).
- `analysis`: the analysis the map went into, as the view holds it -- not a copy: changing it
  changes the view's analysis (`analysis.copy(deep=True)` gives one of your own). Its overlays are
  `analysis.overlays`, each map in `overlay.data` (one entry per scan of the group). None when
  nothing was installed.

Called with fewer than three arguments, `mr_disp_overlay()` prints its full help (as MATLAB's
`help mrDispOverlay`), the same as `help(mr_disp_overlay)`.

## If you know MATLAB mrTools

| MATLAB | mrPyTools |
|---|---|
| `cd ~/data/s012320261211` | `open_session("~/data/s012320261211", read_only=True)` (`read_only=False` to write) |
| `mrLoadRet` first, then `getMLRView` | nothing first: the first `mr_disp_overlay(...)` opens the window in your Python (a `mrpytools gui` window is another program) |
| `v = newView;` | `v = new_view()` |
| `d = loadScan(v, 1, 1);` | `d = load_scan(v, 1, 1)` (or `load_scan(v, 1, "Raw")`) |
| `map = mean(d.data, 4) ./ std(d.data, 1, 4);` | `m = d.data.mean(axis=3) / d.data.std(axis=3)` |
| `mrDispOverlay(map, 1, 1);` | `mr_disp_overlay(m, 1, 1)` |
| `mrDispOverlay(map, 1, 1, getMLRView, 'overlayName=second');` | `mr_disp_overlay(m, 1, 1, get_mlr_view(), overlayName="second")` |
| `mrDispOverlay({m1, m2}, [1 2], 1);` | `mr_disp_overlay([m1, m2], [1, 2], 1)` |
| `mrDispOverlay({m1, m2}, 1, 1, [], 'overlayNames', {'a', 'b'});` | `mr_disp_overlay([m1, m2], 1, 1, overlayNames=["a", "b"])` |
| `mrDispOverlay(map, 1, erAnal);` | `mr_disp_overlay(m, 1, er)` (`er = load_analysis_file(...)`) |
| `mrDispOverlay(map, 1, 1, [], 'saveName=x');` | `mr_disp_overlay(m, 1, 1, None, saveName="x")` |
| `[v, a] = mrDispOverlay(map, 1, 1);` (two outputs: nothing shown) | `_, a = mr_disp_overlay(m, 1, 1, show=False)` |
| `v = getMLRView;` | `v = get_mlr_view()` |
| `img = refreshMLRDisplay(viewGet(v, 'viewNum'));` | `img = refresh_display(v).img` |

(MATLAB's `std(x, 1, 4)` divides by the number of frames, as numpy's `std` does.) The arguments
keep MATLAB's order and 1-based scan and group numbers; None is MATLAB's `[]`. The differences that
change what you write:

- **Two outputs.** Python cannot tell how many values you take from a call, so MATLAB's
  `[v analysis] = mrDispOverlay(...)`, which shows nothing, is `show=False`; without it the call
  opens the window, also when you assign both values.
- **An empty view opens the window.** MATLAB's help says to pass `[]` as the view "if you don't
  want to display at all", but its code opens mrLoadRet all the same; mrPyTools does what the code
  does. Not displaying is `show=False` (or a save name).
- **No `cd`.** The window opens on the session you opened with `open_session`, wherever the current
  folder is; only when none is open does a call take the current folder's (MATLAB's mrGlobals).
- **A group by name works throughout.** When no window shows the map -- a save name, two outputs, a
  view without a window -- MATLAB's last line takes the name's first letter for the group and
  fails, after saving.
- **A scan out of range is an error**, **"(mrDispOverlay) Scan … out of range"**, before anything
  is installed; MATLAB only warns ('Incorrect number of scans') and installs no overlay.
- **The analysis returned is the view's own**, not a copy: copy it before you change it.
- **Read-only** sessions and **colormap names** for cmap are mrPyTools' own.

[docs/differences.md](differences.md), section "mrDispOverlay in the window (2026-12-07)", lists
every difference -- the order of the refusals, the copies, the printout -- with the reasons.

## Troubleshooting

**`ModuleNotFoundError: No module named 'mrpytools'`** in IPython: this IPython is another one,
such as Anaconda's. Activate the venv and start its IPython through the venv's Python:

```sh
python -m IPython
```

**The prompt does not come back, or the window does not respond.** IPython was running another
toolkit's event loop -- such as matplotlib's macosx backend's (the default on a Mac), which pyplot
turns on (the event loop 'osx') -- and refuses to run Qt's beside it. The call then waits until you
close the window, saying **"(mrDispOverlay) IPython runs another toolkit's event loop (…), not
Qt's, and refuses %gui qt while it runs"**. Close the window to get the prompt back, then type
`%matplotlib qt` before you plot anything (matplotlib then uses Qt too), or turn the other loop off
with `%gui` and type `%gui qt`. A window that does not respond is also what `block=False` gives in
IPython without `%gui qt` (type it), and what Jupyter with ipykernel 7.0.0 or 7.0.1 gives (7.1.0
fixed them). The plain `python` prompt has no event loop: the call waits there, as in a script.

**"The mrLoadRet window cannot open: the GUI cannot be imported"**: PySide6 or vispy is not in the
venv (the 'gui' extra: "Before you start"); on Linux the same warning says when there is no
display. The call puts the map into a new view without a window and returns it: save it
(`saveName`) and look at it where a window can open.

**The window shows only black**, no anatomy and no map: there was no anatomy to restore ("Where
your map goes"). **File > Base anatomy > Load** loads one.

**"(viewSet:newOverlay) Incorrect data array size"**, and no overlay: the map's shape is not the
scan's. Compare `m.shape` with `view_get(v, "scanDims", scan, group)`: the map must be x × y ×
slices in that order, computed from that group's scans -- not transposed, and not made on another
grid, such as the anatomy's.

**The map went into erAnal (or another analysis), not into mrDispOverlayAnal.** The window
restored `mrLastView.mat`, which had that analysis current in the group ("Where your map goes"), as
MATLAB would; the analysis' file is not changed. For an analysis of your maps' own, take the
analyses out of the group first -- choose each in the Analysis popup, then **View > Remove
Analysis** (their files stay) --: the next map into that group makes a new mrDispOverlayAnal.

**"(mrDispOverlay) No session is open, and the current folder (…) holds no mrSession.mat"**, or
**"(mrDispOverlay) The view passed in no longer exists"**, or the `TypeError` and `(loadScan) No
group Raw` of "Before you start": the session was closed -- typically because you closed the
window. Run `open_session(...)` and `v = new_view()` again.

**A script prints none of mrPyTools' messages.** Without a window, the informational lines (such
as "Saving …...done") go only to mrPyTools' log, which shows nothing until it is set up: start the
script with the Saving recipe's first two lines (`configure_logging(log_file=None)`). Warnings are
always printed; while a window is open, its messages appear in the terminal too.

**"(open_session) … was open read-only in this process: opened read-only again"**, or the
"(mrGlobals) No session was open ..." warning of "Before you start": a session was open read-only
earlier in this Python process, so the session opens read-only -- on purpose. To write into it,
open it with `open_session(folder, read_only=False)`.

## Where the numbers come from

The test suite (tests/test_dispoverlay_guide.py) runs the page's blocks unchanged -- each recipe
after the quick start and the blocks its "Needs:" line names -- on the stand-in of the example
session that tutorials 4 and 5 are tested on: 24 × 24 × 10 voxels of 3 mm, a made-up brain
(intensities 100 and 140) in a dark background, noise of standard deviation 0.8 in every frame,
and, in regions of intensity 120, the 144 voxels of `visual` (peaks of 1, 1.5 and 2 % for 25, 50
and 100 % contrast) and the 96 of `late` (1.5 % at every contrast, 1.5 s later). The made-up
subject does not move, so there Concatenation (group 2) joins the runs of Raw directly. Every
number quoted is computed there and checked against what the made-up truth predicts.
