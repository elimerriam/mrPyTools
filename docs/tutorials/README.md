# mrPyTools tutorials

These tutorials show how to analyse fMRI data with mrPyTools, the Python version of
[mrTools](https://github.com/justingardner/mrTools) (mrLoadRet). They are written for people new
to mrTools. If you already use MATLAB mrTools, look for the notes headed **If you know MATLAB
mrTools**: they give the MATLAB command that each step replaces and say where mrPyTools behaves
differently. A session made or changed by mrPyTools stays a normal mrTools session, which MATLAB
mrTools opens as before.

| Tutorial | What you do |
|---|---|
| [1. Start a session from your NIfTI files](01_new_session.md) | lay out a session folder, create its mrSession.mat with `mrpytools init`, check it and open it |
| [2. Correct head motion](02_motion_compensation.md) | run motion compensation (Full Motion Comp), with slice-time correction off unless your slice order is known, and check the estimated motion |
| [3. Align the session to the subject's anatomy](03_alignment.md) | align the session anatomy to the subject's canonical volume with mrAlign, then the runs to the session anatomy, and export the alignment to the session |
| [4. Event-related analysis](04_event_related.md) | link the runs to their mgl stimfiles (or to files of event times), concatenate the runs, estimate the response to each condition by deconvolution, look at the r2 map and at the responses of a voxel and of an ROI, and read them in a script |
| [5. GLM analysis](05_glm.md) | estimate each condition's response with an HRF (GLM analysis (v2)), test contrasts (T-tests) and an F-test, correct for multiple comparisons (FDR, FWE), read the statistic overlays and glmPlot, run and read the analysis in a script; then other HRF models, ROI analyses and tests, and the GLM's other interrogators |
| [6. Retinotopy with corAnal](06_retinotopy.md) | analyse rotating-wedge and expanding-ring runs: measure the shift for the reversed runs, average each pair of runs (one reversed), run the correlation analysis, read its coherence, amplitude and phase maps on slices and with corAnalPlot, and turn phases into polar angle and eccentricity maps |
| [7. Population receptive fields (pRF)](07_prf.md) | link every run to its mgl stimfile, concatenate the runs, draw an ROI, fit a Gaussian pRF to each of its voxels (pRF Analysis (v2)), read the r2, polar angle, eccentricity and size maps and a voxel's fit with pRFPlot, compare them with corAnal's and read the maps in a script; then an ROI from corAnal's coherence and the fit from scripts, the fitted parameters, speed, the other pRF models, the HRF library and continuing an analysis |
| [8. Regions of interest: drawing them, and where their coordinates live](08_rois.md) | draw ROIs with the polygon whose corners can be moved, zoom and pan, freehand, the brush and its eraser, next to other ROIs and on a surface; then what an ROI stores, why every image has its own grid, why an ROI drawn on a flat map is one voxel deep, how it is resampled onto another base with its volume kept, and how its data are read; with a seven-minute silent film of the same (08_rois_video: its words and layout; the footage is made separately) |

To show maps you compute yourself in Python -- a temporal SNR, a correlation with the stimulus,
a difference between conditions -- in the mrLoadRet window, see the user guide
[Showing your own maps in the mrLoadRet window: mr_disp_overlay](../mr_disp_overlay.md), which
continues with the session of tutorials 4 and 5.

## Conventions

Commands to type in a terminal are shown in boxes like this one, one command per line:

```sh
mrpytools --help
```

They work in tcsh, zsh and bash. Python code runs in the mrPyTools environment (the "venv" made
when mrPyTools was installed; see the repository's README.md, "Install"). Before you use
mrPyTools in a new terminal, activate that environment. In tcsh:

```sh
source ~/proj/mrPyTools/.venv/bin/activate.csh
```

In zsh or bash:

```sh
source ~/proj/mrPyTools/.venv/bin/activate
```

(Change `~/proj/mrPyTools` if mrPyTools lives somewhere else on your computer. In tcsh, type
`rehash` once after installing so that the shell finds the new `mrpytools` command.)

Your data are precious, so the tutorials never move, overwrite or delete your original files.
Every copy uses `cp -n` (which refuses to overwrite a file that is already there), with one file
per command and the destination last, so a command that is only partly pasted cannot damage
anything. Please keep it that way in your own notes.

The Python blocks of these tutorials are run by the test suite (tests/test_tutorials.py) on small
stand-in files, so the code shown here works with the version of mrPyTools it ships with. The
numbers the tutorials report from an analysis come from those stand-ins, not from a real session
(tutorials 4 to 7 describe theirs).
