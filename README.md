# mrPyTools

A Python re-implementation of [mrTools](https://github.com/justingardner/mrTools) (mrLoadRet) that
keeps mrTools' structure and reads/writes the same session directories, so MATLAB mrTools keeps
working on sessions touched by Python. See [PLAN.md](PLAN.md) for scope and phases and `notes/`
for the detailed specs extracted from the MATLAB source.

**New to mrPyTools?** Start with the [tutorials](docs/tutorials/README.md). The first one makes a
session from your NIfTI files (`mrpytools init`, MATLAB's mrInit with its dialogs) and opens it.

**Your own maps in the mrLoadRet window** (MATLAB's mrDispOverlay): the user guide
[docs/mr_disp_overlay.md](docs/mr_disp_overlay.md) -- compute a map from a session's time series
in Python (temporal SNR, correlation with the stimulus model, a difference between conditions),
look at it in the window, click to interrogate it; maps made by other programs with `mrpytools
disp-overlay`.

**Status:** see HANDOFF.md (current state, open items, how to run the tests). Validated against MATLAB: file I/O, the view model with all of viewGet/viewSet, mrInit, the reference renderer, corAnal, event-related analysis, the canonical-HRF GLM, motion compensation, the surface, FreeSurfer and flat imports, makeFlat, and (2026-11-27) the Plots menu, spike detection and Display EPI Images, Combine/Transform Overlays, File > Import / Export and the 3D Viewer, (2026-11-28) the mlrAnatomy plugin, and (2026-11-29) GLM_v2's GLM analysis, its dialogs, glmPlot and interrogators. The mrLoadRet window (PySide6 + vispy): `python -m mrpytools.gui <session> --read-only`.

| module | MATLAB counterpart |
|---|---|
| `mrpytools.io.matfile` | `load`/`save` for MAT v5/v7 files, lossless (classes, shapes, empties, struct arrays, cells) |
| `mrpytools.io.nifti` | `cbiReadNiftiHeader`, `cbiReadNifti`, `cbiWriteNifti`, `cbiCreateNiftiHeader`, quaternion functions |
| `mrpytools.io.mlrimage` | `mlrImageHeaderLoad`, `mlrImageLoad`, `mlrImageOrient`, `mlrImageGetNiftiHeader`, `mlrImageReadNiftiHeader`, ... |
| `mrpytools.io.anat` | `loadAnat` |
| `mrpytools.io.session` | `loadSession`/`saveSession`, analysis/ROI/anatomy-sidecar files, `mlrLoadLastView`/`mrSaveView` |
| `mrpytools.core.validate` | `isscan`, `isanalysis`, `isoverlay`, `isroi`, `isbase`, `isview` |
| `mrpytools.core.xforms` | `viewGet` transforms: `scan2mag`, `base2scan`, `base2roi`, `scan2roi`, ... |
| `mrpytools.core.prefs` | `mrGetPref`/`mrSetPref` (reads your `~/.mrDefaults.mat`) |
| `mrpytools.analysis.signalproc`, `mrpytools.io.tseries`, `mrpytools.plot.interrogators` | `percentTSeries`/`computeCoranal`, `loadTSeries`/`loadROITSeries`, `corAnalPlot`/`timecoursePlot` |
| `mrpytools.core.mlrutil` | `fixBadChars`, `color2RGB`, exact `jet`/`hot`/`hsv`/`gray` |

## Install (macOS, tcsh)

```
cd ~/proj/mrPyTools
python3 -m venv .venv
source .venv/bin/activate.csh        # bash/zsh: source .venv/bin/activate
pip install -e '.[test,gui]'
```

## Run the tests

```
python -m pytest -rs        # the synthetic tests, and the tests of the data sets configured (below)
```

Tests marked `session` use the example session; tests comparing against MATLAB need the reference
files `validation/reference_*.mat`, which the check scripts make in MATLAB (below), and skip
while theirs is missing. The end of every run says which comparisons ran ("Validation status").

## Where the tests find the data

The tests that read real data (read only: a run that changes anything in them fails) get each
data set's folder from an environment variable, or from `tests/local_data_paths.json` -- a file
that is not in git (`.gitignore`; the repository is public, so it names no subject, scan date or
data path), written on the computer that holds the data:

```
{"MRPY_TEST_SESSION": "~/path/to/the/example/session",
 "MRPY_TEST_ER_SESSION": "~/path/to/the/7T/event-related/session",
 "MRPY_TEST_PRF_SESSION": "~/path/to/the/7T/retinotopy/session",
 "MRPY_TEST_SURFRELAX": "~/path/to/the/example/subject/surfRelax",
 "MRPY_TEST_FREESURFER": "~/path/to/the/7T/FreeSurfer/subject"}
```

| variable | data set | placeholder below |
|---|---|---|
| `MRPY_TEST_SESSION` | **the example session**: a retinotopy session (groups Raw, MotionComp, Averages, Retinotopy; MATLAB's corAnal, two flat bases made by makeFlat, ROIs) | `<example session>` |
| `MRPY_TEST_ER_SESSION` | **the 7T event-related session** (10 runs concatenated; MATLAB's eventRelated analysis in Concatenation/erAnal) | `<7T event-related session>` |
| `MRPY_TEST_PRF_SESSION` | **the 7T retinotopy session** (Raw scans 1-8 with mglRetinotopy stimfiles, 9-10 an MT localizer; Concatenation scan 1 = Raw 1-8) | `<7T retinotopy session>` |
| `MRPY_TEST_SURFRELAX` | **the example subject**'s surfRelax folder (SurfRelax / FreeSurfer: `*_mprage_pp.img`, the surfaces, the flat patches) | `<example subject's surfRelax>` |
| `MRPY_TEST_FREESURFER` | **the 7T subject**'s FreeSurfer folder (surf/, mri/T1.mgz, surfRelax/) | `<7T subject's FreeSurfer folder>` |

tests/conftest.py puts the file's entries into the environment when pytest starts (a variable
that is set already wins: `setenv MRPY_TEST_SESSION <example session>` for one shell; bash:
`export ...`); `python tools/reference_manifest.py` reads the file too. A data set that is not
configured, or whose folder is not there, skips its tests. Files inside a data set are found by
the part of their name that carries no subject ID or scan date (`*_left_WM_Flat_77_44_114_Rad45.hdr`,
`*_mprage_pp.img`, `*_stim17.mat`, `tseries-<date>-<time>`): tests/_example_data.py. The commands
in this file name the data sets by the placeholders above: put in your folders. The end of every
pytest run and `python tools/reference_manifest.py` print them with this computer's folders
filled in.

## Validation status: which MATLAB comparisons ran

Every comparison with MATLAB belongs to a *suite* that needs one file, `validation/reference_<suite>.mat`
(git-ignored: made by a check script in MATLAB, then copied to the other computers --
validation/reference_manifest.json records which files the validation was proven with). The suites, their check scripts and
the MATLAB commands are listed in `tests/_reference.py`; the procedures are below. One suite,
afniprf6, compares with AFNI instead of MATLAB: a shell script (POSIX sh) makes its file, a NIfTI,
together with a JSON sidecar ("Elliptical pRF: the AFNI reference", below); it is handled like the
others.

The commands name the data sets by placeholder ("Where the tests find the data", above).

| suite | check script | in MATLAB (after `addpath ~/proj/mrPyTools/validation`) | tests |
|---|---|---|---|
| phase0 | phase0_check.m | `phase0_check('<example session>', '/tmp/mrpy_phase0_copy')` (first `mrpytools roundtrip ...`) | test_session_reference.py |
| phase1 | phase1_check.m | `phase1_check('<example session>')` | test_phase1_reference.py |
| phase2 | phase2_check.m | `phase2_check('<example session>')` | test_phase2_reference.py |
| phase4 | phase4_check.m | `phase4_check('<example session>')` (twice, see below) | test_phase4_reference.py |
| phase5 | phase5_check.m | `phase5_check('<example session>')` | test_phase5_reference.py |
| motion | motion_check.m | `motion_check` | test_motion_reference.py |
| glm | glm_check.m | `glm_check('<7T event-related session>')` | test_glm_reference.py |
| plots | plots_check.m | `plots_check('<example session>', '<7T event-related session>', '<example subject's surfRelax>')` | test_plots_reference.py |
| spikes | spikes_check.m | `spikes_check('<7T event-related session>', '<example session>')` | test_spikes_reference.py |
| combine | combine_check.m | `combine_check('<example session>')` | test_combine_reference.py |
| combinebase | combinebase_check.m | `combinebase_check('<example session>')` | test_combine_basespace.py |
| interp | interp_check.m | `interp_check` | test_interp_reference.py |
| export | export_check.m | `export_check('<example session>')` | test_export_reference.py |
| render3d | render3d_check.m | `render3d_check('<example session>')` | test_render3d_reference.py |
| anatomy | anatomy_check.m | `anatomy_check('<example session>', '<example subject's surfRelax>')` | test_anatomy_reference.py, test_multibase_reference.py |
| glmv2 | glmv2_check.m | `glmv2_check('<7T event-related session>')` | test_glmv2_reference.py, test_glmv2_params_reference.py, test_glmv2_analysis_reference.py, test_glmplot_reference.py |
| glmv2plots | glmv2plots_check.m | `glmv2plots_check('<example session>', '<7T event-related session>')` | test_glmv2plots_reference.py |
| glmv2tools | glmv2tools_check.m | `glmv2tools_check('<example session>')` | test_glmv2tools_reference.py |
| roimenu | roimenu_check.m | `roimenu_check('<example session>')` | test_roimenu_reference.py |
| filemenu | filemenu_check.m | `filemenu_check` | test_filemenu_reference.py |
| mrprint | mrprint_check.m | `mrprint_check('<example session>')` | test_mrprint_reference.py |
| editstimfile | editstimfile_check.m | `editstimfile_check('<7T event-related session>')` | test_editstimfile_reference.py |
| mlrvol | mlrvol_check.m | `mlrvol_check('<example session>')` | test_mlrvol_reference.py |
| projection | projection_check.m | `projection_check` | test_projection_reference.py |
| flatviewer | flatviewer_check.m | `flatviewer_check('<example subject's surfRelax>', '<example session>')` | test_flatviewer_reference.py |
| mralign | mralign_check.m | `mralign_check('<example subject's surfRelax>/<subject>_mprage_pp.img', '<example session>/Anatomy/anat01_mr_0050.nii')` | test_align_reference.py |
| mralignfile | mralignfile_check.m | `mralignfile_check` | test_align_file_reference.py |
| mraligndisplay | mraligndisplay_check.m | `mraligndisplay_check` | test_align_display_reference.py |
| prffit | prffit_check.m | `prffit_check('<7T retinotopy session>')` | test_prf_fit_reference.py |
| prf | prf_check.m | `prf_check('<7T retinotopy session>')` | test_prf_reference.py |
| afniprf6 | afni_prf6_check.sh | not MATLAB: with AFNI on the PATH, from the repository's folder (any shell), `sh validation/afni_prf6_check.sh` | test_prf_elliptical_afni.py |
| hrflib | hrflib_check.m | `hrflib_check` (GLMsingle at ~/proj/GLMsingle; elsewhere `hrflib_check('<GLMsingle>/matlab')`) | test_prf_hrflibrary_reference.py |
| setstimfile | setstimfile_check.m | `setstimfile_check` (the lab's gru/mrTools/setStimfile.m on the path, or ~/proj/gru) | test_setstimfile_reference.py |
| loadroitseries | loadroitseries_check.m | `loadroitseries_check` | test_loadroitseries_reference.py |
| stimvol | stimvol_check.m | `stimvol_check` | test_stimvol_reference.py |
| dispoverlay | dispoverlay_check.m | `dispoverlay_check` | test_dispoverlay_reference.py |

**At the end of every pytest run** a section lists each suite: *compared* (its tests ran; with the
file's SHA-256 prefix, the MATLAB version and mrTools commit it was made with when known -- for
afniprf6 the AFNI version and the mrPyTools commit, and the AFNI runs that failed --, and
whether it is the file the manifest records), *MISSING* (how many tests skipped, and the command
that makes the file) or *not run* (none of its tests was in this run). For example:

```
========================= MATLAB and AFNI references ==========================
phase0  MISSING     5 tests skipped: run phase0_check('~/path/to/the/example/session', '/tmp/mrpy_phase0_copy') in MATLAB, after mrpytools roundtrip ~/path/to/the/example/session /tmp/mrpy_phase0_copy in the venv (...)
phase1  compared    2 passed: sha256 d5b077c6e9b9, 77 kB, made 2026-11-20 14:51, MATLAB R2025b Update 7, mrTools commit not recorded; = manifest
...
8 of 12 MATLAB and AFNI reference suites compared, 4 missing (22 tests skipped). Status and manifest: python tools/reference_manifest.py; ...
```

Each skipped test gives the same reason, e.g. `MATLAB reference 'phase4' missing:
validation/reference_phase4.mat -- run phase4_check('~/path/to/the/example/session') in MATLAB`
(`AFNI reference 'afniprf6' missing: validation/reference_afniprf6.nii -- run sh
validation/afni_prf6_check.sh in the repository's folder (AFNI on the PATH)`). The commands hold
this computer's data folders ("Where the tests find the data"), and `<MRPY_TEST_SESSION>` and
the like for a data set not configured here.

**`python -m pytest --require-reference`** (or `setenv MRPY_REQUIRE_REFERENCE 1`) is for runs meant
to prove the validation: a missing reference file fails its tests instead of skipping them, and
the run fails (exit status 1) after the tests if a suite's tests ran against a file that is not
the one the manifest records, or if a selected suite's file is present but none of its tests
compared anything (all skipped for another reason, e.g. a data folder missing), with what to do.
It also lists every skipped test of a selected suite with its reason (a partial skip passes, but
shows). Only the tests a run selects count: with `-k`, `-m` or `--deselect` the other suites are
*not run*.

**The manifest**, `validation/reference_manifest.json` (committed), records the reference files
the validation was last proven against: per file its SHA-256, size, when and on which platform
MATLAB wrote it, the MATLAB version, the mrTools commit (and whether that checkout had local
changes), the mrPyTools commit, the check script and its arguments -- a data folder as
`$MRPY_TEST_SESSION` and the like, a file in it without the subject's ID
(`$MRPY_TEST_SURFRELAX/*_mprage_pp.img`), shown with this computer's folders (`--update` warns
about a path it cannot record so: configure its data set first). The check scripts store these
in the file (`ref.meta`, `validation/referenceMeta.m`); for files made before that, the unknown
fields are null. MATLAB stores the time in every file it saves, so a file made again -- even with
the same MATLAB and mrTools -- has another hash and shows as differing from the manifest until the
manifest is refreshed. An entry whose file is not on this machine is kept. For afniprf6 the entry
takes its provenance from the sidecar (the AFNI version in `afni_version`, the date, platform,
script and mrPyTools commit) and also records the sidecar's SHA-256: either file made again makes
it differ.

**Limit:** the manifest records the `reference_<suite>.mat` files only. Two suites also compare
against other MATLAB-made files, which it does not record (nor does the end-of-run status): phase1
uses the session MATLAB's mrInit made in `validation/out/mrinit/` (`test_mrinit_matches_matlab`)
and phase4 the ROI file MATLAB saved, `validation/out/phase4/rA.mat`
(`test_matlab_saved_roi_loads`). Their check script writes them in the same run as the reference
file, so re-running it refreshes both; a folder edited by hand or left from an interrupted run
would not show. (`validation/out/phase4/py_*.mat` are written by pytest for MATLAB to read; what
MATLAB found in them is in `reference_phase4.mat`.)

```
python tools/reference_manifest.py                  # every suite's file, and the manifest's view of it
python tools/reference_manifest.py --update phase4  # record that file (no name: every file present)
```

After re-running a check script on the Mac (venv active):

1. run the check script in MATLAB (the procedures below);
2. `python tools/reference_manifest.py --update <suite>`;
3. `python -m pytest tests/test_<...>_reference.py --require-reference -rs` -- the run proves the
   comparisons against exactly the recorded files (on the whole suite, `--require-reference`
   fails as long as any suite's file is missing on the machine: that is its purpose);
4. commit `validation/reference_manifest.json` (the `.mat` files stay out of git).

## Phase 0 validation against MATLAB

1. Write a Python copy of every session file:

   ```
   mrpytools roundtrip <example session> /tmp/mrpy_phase0_copy
   ```

2. In MATLAB (with mrTools on the path):

   ```matlab
   addpath ~/proj/mrPyTools/validation
   phase0_check('<example session>', '/tmp/mrpy_phase0_copy')
   ```

   This writes `validation/reference_phase0.mat` (transforms etc. computed by mrTools) and checks
   that MATLAB sees the Python-written files as identical to the originals.

3. Run `pytest` again: the MATLAB comparison tests now run too.

## Phase 1 validation against MATLAB

In MATLAB (mrTools on the path, mrLoadRet not running):

```matlab
addpath ~/proj/mrPyTools/validation
phase1_check('<example session>')
```

It opens the session with mrOpenWindow (restoring mrLastView.mat), runs the steps in
`validation/phase1_steps.txt` and records the viewGet values in `validation/phase1_probes.txt`,
then runs mrInit on a small synthetic session it creates in `validation/out/mrinit`
(mrReadme asks two questions: answer **y** to "Readme.txt already exists. Do you want to
create a new file called Readme.txt?" -- MATLAB's `exist` finds mrTools/readme.txt on the path --
and **n** to "Do you want to append any notes?"). It writes
`validation/reference_phase1.mat`; the session itself is not modified (the window is closed
without mrQuit). Then run `pytest`: `tests/test_phase1_reference.py` replays the same steps in
Python and lists every difference.

## Phase 2 validation against MATLAB (reference renderer)

```matlab
addpath ~/proj/mrPyTools/validation
phase2_check('<example session>')
```

Renders the display states in `validation/phase2_steps.txt` with MATLAB's `refreshMLRDisplay`
(images, overlays, masks, ROI outlines; plus a few interpolation/rotation primitives) into
`validation/reference_phase2.mat`; `pytest tests/test_phase2_reference.py -s` compares them with
`mrpytools.render` and prints a per-render summary. Same safety as phase1_check (window closed
without mrQuit; no dialogs).

## Quick use

```python
import os
from mrpytools.io import session, nifti
from mrpytools.core import xforms
from mrpytools.io.matfile import as_list

home = os.path.expanduser("~/path/to/the/example/session")
s, groups, problems = session.load_session(home)
grp = as_list(groups)[3]                       # 'Retinotopy'
sp = as_list(grp.scanParams)[0]
ts, hdr = nifti.read_nifti(os.path.join(home, grp.name, "TSeries", sp.fileName),
                           subset=[None, None, 27, None])          # one slice, all frames
view, view_settings = session.load_last_view(home)
roi = view.ROIs
M = xforms.base2scan(sp, as_list(view.baseVolumes)[2])   # flat base -> scan voxels (1-based)
```

Values follow MATLAB conventions: arrays keep MATLAB's shape and index order (`a[i-1, j-1]` is
MATLAB's `a(i,j)`), stored coordinates are 1-based, `[]` is `None`. See the docstring of
`mrpytools/io/matfile.py` for the full mapping.

Deliberate differences from MATLAB are listed in [docs/differences.md](docs/differences.md).

## Phase 4 validation against MATLAB (ROIs)

In MATLAB (mrTools on the path, mrLoadRet not running; needs the Image Processing Toolbox):

```matlab
addpath ~/proj/mrPyTools/validation
phase4_check('<example session>')
```

It selects the first volume base, replays ROI creation, rectangle/polygon/line/single-voxel/contiguous
drawing (with recorded mouse input), undo, combineROIs and restrictROI with MATLAB's own functions and
writes `validation/reference_phase4.mat` (the session is not modified). Then `pytest tests/test_phase4_reference.py -s`
replays the same inputs in Python and lists every difference. That test also writes ROI files
`validation/out/phase4/py_*.mat`; run `phase4_check` once more so that MATLAB loads them (isroi + viewSet
newROI), then pytest again: `test_matlab_reads_python_rois` shows whether MATLAB accepts Python-written ROIs.

## Phase 5 validation against MATLAB (flat maps and surfaces)

```matlab
addpath ~/proj/mrPyTools/validation
phase5_check('<example session>')
```

records `edge()` on binary patterns and on the restored flat map's curvature image (the gyrus/sulcus
boundary) and drawSurfaceROI's vertex/coordinate logic for a set of key vertices (shortest paths with
MATLAB's `shortestpath` on mrTools' mesh distance matrix, since `dijkstrap` needs compiling), into `validation/reference_phase5.mat`. Then
`pytest tests/test_phase5_reference.py -s` lists every difference.

## Motion compensation validation against MATLAB

```matlab
addpath(genpath('~/proj/mrTools')); addpath ~/proj/mrPyTools/validation
motion_check
```

runs mrTools' warpAffine3, computeDerivatives3, estMotion3/estMotionIter3/estMotionInterp3,
warpAffineInterp3, motionCompPreprocessing and robustMest on closed-form synthetic volumes and
writes `validation/reference_motion.mat`; `pytest tests/test_motion_reference.py -s` rebuilds the
same volumes and prints each difference.

## GLM validation against MATLAB

```matlab
addpath(genpath('~/proj/mrTools')); addpath(genpath('~/proj/mgl')); addpath ~/proj/mrPyTools/validation
glm_check('<7T event-related session>')
```

runs loadScan, getStimvol, hrfDiffGamma, makeglm, getr2 and getGlmContrast on three slices of the
7T event-related session (not eventRelatedGlm itself, which would save into the session) and
writes `validation/reference_glm.mat` for `pytest tests/test_glm_reference.py`.

## Plots menu validation against MATLAB

With mrLoadRet not running:

```matlab
addpath(genpath('~/proj/mrTools')); addpath ~/proj/mrPyTools/validation
plots_check('<example session>', '<7T event-related session>', '<example subject's surfRelax>')
```

calls mrTools' meanTSeries, tseriesROI, plotMeanTSeries, plotMeanFourierAmp, dispmotioncorrect
(viewGet 'transforms' of the 7T session's MotionComp group) and calcDist (three fixed points on
the left flat base) read-only -- nothing is saved, the graph figures are closed again -- and
writes `validation/reference_plots.mat` for `pytest tests/test_plots_reference.py`. Without the
second argument the motion part is left out; without the third, calcDist reads the surfaces from
the path stored in the flat base.

## Spike detection and Display EPI Images validation against MATLAB

With mrLoadRet not running:

```matlab
addpath(genpath('~/proj/mrTools')); addpath ~/proj/mrPyTools/validation
spikes_check('<7T event-related session>', '<example session>')
```

runs mrTools' calcSpikeInfo -- copied at run time out of the mlrSpikeDetector.m on the path into a
temporary folder, because mlrSpikeDetector itself saves the session -- on the 7T session's Raw
scan 1 (criterion 4; also with useMedian when the Statistics Toolbox has iqr) and Raw scan 2 with
6 junk frames set in memory (criterion 5), then lets mlrSpikeDetector draw its figure for two of
those spikeInfo (stored with viewSet in memory, so no dialog appears) and records the figure's
images, boxes, titles and cursor, and draws mlrDisplayEPI's composed images for a volume the
script makes and for Raw scans of the 7T session by calling the dialog's own callback. Nothing is
saved and every figure the script opened is deleted. The second argument adds Averages scan 1 of
the retinotopy session (criterion 6; MATLAB holds that scan as 2.4 GB of doubles), and can be
left out. Then `pytest tests/test_spikes_reference.py -s`, which prints, per scan, the spikes
found and the largest z-value difference.

## Combine/Transform Overlays validation against MATLAB

With mrLoadRet not running (Statistics Toolbox; clusterComMax also needs the Image Processing
Toolbox):

```matlab
addpath(genpath('~/proj/mrTools')); addpath ~/proj/mrPyTools/validation
combine_check('<example session>')
```

calls the 14 functions of GLM_v2's combineTransformOverlayFunctions on synthetic overlays it makes
(and stores), evaluates 107 MATLAB expressions on the same arrays and the distributions (norminv,
tcdf, fcdf, chi2cdf, normcdf, betainc, gammainc) on grids, and -- with the session argument --
runs combineTransformOverlays itself in 18 settings on the Averages group's corAnal, loaded
read-only and installed in memory (nothing is saved). It writes `validation/reference_combine.mat`
for `pytest tests/test_combine_reference.py`. Without the argument the session part is left out.

## File > Import / Export validation against MATLAB

With mrLoadRet not running (Statistics Toolbox for nanmean; Image Processing Toolbox for montage):

```matlab
addpath(genpath('~/proj/mrTools')); addpath ~/proj/mrPyTools/validation
export_check('<example session>')
```

records what imwrite writes for an RGB image (the TIFF's bytes and tags) and, on a view of the
Averages group's scan 1 with its corAnal installed in memory, the ROI lV1 of mrLastView.mat and the
bases anat01_mr_0050 and the left flat: mrExport2SR of co into both bases, mlrExportROI with both
bases, mrSliceExport (Export Images) of two slices, mlrExportForAnalysis (its two dialogs answered
by stand-ins put on the path for the call only) and importOverlay of an image in the scan's space
and of one on an oblique grid (installed in memory). Every file goes to a temporary folder that is
deleted at the end; nothing is saved into the session. mrSliceExport needs a window: the script
opens a mrLoadRet window with no base for that part and deletes it again without mrQuit (which
would close every view and save ~/.mrDefaults.mat); importOverlay runs with a do-nothing
refreshMLRDisplay stand-in on the path; the ROIs folder loadROITSeries makes (viewGet 'roidir')
is removed again if the script created it, and ~/.mrDefaults.mat, which mrOpenWindow rewrites, is
restored byte for byte. It writes `validation/reference_export.mat`
for `pytest tests/test_export_reference.py -s` (which prints how many voxels and pixels differ).
The comparisons need the same `Averages/corAnal/corAnal.mat` (its size is recorded; the tests skip
if it changed).

## Plots > 3D Viewer (renderIn3D) validation against MATLAB

With mrLoadRet not running:

```matlab
addpath(genpath('~/proj/mrTools')); addpath ~/proj/mrPyTools/validation
render3d_check('<example session>')
```

runs GLM_v2's renderIn3D itself, as its menu item does, on a view of the Averages group's scan 1
with its corAnal installed in memory, the ROI lV1 of mrLastView.mat and three ROIs it makes in scan
voxels (a single voxel, an L of four, a ball), for three bases: anat01_mr_0050, the left flat
(rotated by 30 degrees) and the left surface of mrLastView.mat. It uses the figure's controls
(Perimeter / Grid / Opaque, the overlay's ROI modes and the ROI list, the alpha and clip boxes, two
overlays blended, an alpha overlay, Reverse X Axis, Show Base, a surface's depth and alpha, the
view turned as rotate3d turns it) and records what the figure then holds -- the ROI patches, the
overlay patch's vertices, colours and alphas, the base slices or surfaces, the lights, the axes and
the arrays renderIn3D keeps -- into `validation/reference_render3d.mat` for
`pytest tests/test_render3d_reference.py -s`. renderIn3D draws voxel cubes and edges (no
isosurface), so the geometry is compared face for face and edge for edge in MATLAB's order, and the
faces' enclosed volume and area. Errors inside renderIn3D (some of its paths fail in recent MATLAB:
the azimuth box; setBaseVisibility on a flat base) are recorded and the run goes on; the tests of a
part that failed in MATLAB skip with its message. The script first probes `lighting phong` (MathWorks
no longer recommends it -- R2025b still accepts it; renderIn3D calls it before its lights and
controls): if it fails, a
temporary lighting.m mapping phong to gouraud is put on the path for the run, and recorded; it also
probes how an edit box stores a numeric String (renderIn3D's alpha box) and converts it if needed.
Part D makes amp a setRangeToMax alpha overlay of co (in memory) on the anatomy and on the flat. Nothing is saved into the session; the figures
are deleted at the end.

## mlrAnatomy plugin validation against MATLAB

With mrLoadRet not running:

```matlab
addpath(genpath('~/proj/mrTools')); addpath ~/proj/mrPyTools/validation
anatomy_check('<example session>', '<example subject's surfRelax>')
```

builds a view of the example session without a window (anat01_mr_0050, then the left and right
surfaces and the tseries base of mrLastView.mat) and writes `validation/reference_anatomy.mat` for
`pytest tests/test_anatomy_reference.py tests/test_multibase_reference.py -s`: (A) mlrAnatomy's
Make plane -- the plane base made from anat01_mr_0050 at four placements and from the non-square
tseries base at two (coordinates, triangles, the data resliced by interp3, and what viewSet newBase
installs); (B) the surfaces' contours on volume slices that refreshMLRDisplay draws for a surface
whose Contours box is ticked (three slices in each orientation, and rotations of 90, 180 and 270
degrees); (C) a surface drawn on another base (multiDisplay: its vertices in the other base's
frame); (D) mrUtilities' mlrImportFreesurferLabel of two label files the script writes into a
temporary folder; (E) what MATLAB's uicontrols do where mrPyTools' panel model (core/panels.py)
assumed it -- in an invisible figure, controls made as mlrAdjustGUI makes them: the String an edit
box returns after `set(h,'String',x)` for eight numbers ('%g' in R2025b, which the model now
stores; it had assumed num2str's text), num2str itself (at most 16 significant digits), and the Value, Min, Max, SliderStep and String of a control just made and of mlrAnatomy's
popups (the Overlay popup is made without a Value: the model starts it on its first item), radio
button, checkbox, sliders, edit box and text. calcPlaneCoords, getBaseSurface and
computeIntersection are subfunctions MATLAB cannot call from outside their files: the script
holds verbatim copies (from mrTools commit 987169c094). Label region B is centred where the
surface's second coordinate is largest; an error there was suspected from
mlrMakeROIFromSurfaceVertices' dims = coordMap.dims([2 1 3]), but importSurfaceOFF stores
coordMap.dims = hdr.dim([3 2 4]), so the swap gives the anatomy's own 176 x 256 x 256 and no error
is expected (one would be recorded, not fatal; so is an error of a section E case, and section E
as a whole when MATLAB cannot make a figure). A reference file made before section E existed
still compares sections A-D; the section E tests skip until anatomy_check is run again. Nothing is
saved into the session or the surfRelax folder; section E's figure is deleted at the end (also
when an error stops the script).

## GLM_v2 analysis validation against MATLAB

With mrLoadRet not running:

```matlab
addpath(genpath('~/proj/mrTools')); addpath(genpath('~/proj/mgl')); addpath ~/proj/mrPyTools/validation
glmv2_check('<7T event-related session>')
```

builds the parameters of GLM_v2's Analysis > GLM analysis (v2) without its dialogs (glmAnalysisGUI
with defaultParams on a view without a window, the settings a user would choose preset) and runs
glmAnalysis itself, end to end, on the 7T session's Concatenation scan (location_x_orientation, 4
conditions): 12 configurations on a box of 30 x 40 x 3 voxels around the stored erAnal's best voxel
([61 90; 1 40; 22 24]; its y = 1 column is NaN in the data) -- hrfDoubleGamma with T- and F-tests and
the default FDR/FWE adjustments; with its derivative ('Or'; 'Add' with weights and 'Right'; one
component and 'Left'); hrfBoxcar; hrfDeconvolution; the Z and -log10(P) outputs and other
adjustment methods; 'Block' and 'Set value' durations, another acquisition delay, no design
high-pass, EVs combining conditions -- and two on ROIs made in memory ('Loaded ROI(s)', 'Visible
ROI(s)'). It records each installed analysis (d and every overlay, cropped to the voxels analysed)
and getEstimates on a few voxels, the HRF models alone, dialog-only cases in which glmAnalysisGUI's
checks change settings, getGlmTestParamsGUI alone for two settings it refuses (glmAnalysisGUI with
defaultParams would ask again for ever), and transformStatistic / estimateNumberTrueH0 for every FDR and
FWE method on one run's raw p-values, into `validation/reference_glmv2.mat` for
`pytest tests/test_glmv2_reference.py tests/test_glmv2_params_reference.py
tests/test_glmv2_analysis_reference.py tests/test_glmplot_reference.py -s`
(test_glmv2_analysis_reference.py runs mrPyTools' own glm_analysis, save=False, with each run's
params on the same voxels and compares the installed analysis with MATLAB's; section F calls
glmPlot on three of the runs, made again -- a voxel, two ROIs, its controls -- into ref.glmPlot for
tests/test_glmplot_reference.py: 1-2 minutes more). glmAnalysis saves
unconditionally: for the run a saveAnalysis that only records the call (and an mrErrorDlg that
raises instead of stopping in the debugger, and mrTools' mrParamsDefault copied behind a counter
that ends a dialog loop with an error after 60 calls) is put first on the path from a folder of tempname and
removed at the end, also after an error; no run is made unless MATLAB finds that stand-in. Nothing
is written into the session (its listing is compared before and after: ref.sessionChanges).
Errors are recorded per configuration and the script goes on. Each run reads the whole 5 GB time
series once: about 3-5 minutes in all; the file is about 10-20 MB. A maxBlocksize preference below
250e6 is raised in memory for the run (not saved).

## GLM_v2 interrogators validation against MATLAB

With mrLoadRet not running:

```matlab
addpath(genpath('~/proj/mrTools')); addpath ~/proj/mrPyTools/validation
glmv2plots_check('<example session>', '<7T event-related session>')
```

calls GLM_v2's interrogators (Plugin/GLM_v2/interrogatorFunctions) as mrInterrogator does, on views
without a window: on the example session (Averages scan 1 with its corAnal in memory, lV1, the
tseries base) roiHistogram inside and outside lV1, findMaxRoi, computeTemporalSNR and
roiBaseOverlayPlot -- also its box plots, which fail in MATLAB (meanAndRange does not exist: the error
is recorded) -- and dummy; on the 0.7 mm anatomy anat01_mr_0050 as the base (vol2mag eye(4), a
vol2tal set) findMaxRoi with Talairach coordinates and roiBaseOverlayPlot with the overlays
interpolated into the base; getOverlayFromGlmAnalysis (average, max, dotProduct, er2beta) and
getMaxRoiHrf on two synthetic analyses the script builds and saves into the reference (an erAnal and
an hrfDoubleGamma GLM); plotConfidenceIntervals on synthetic arrays; roisConfidenceInterval's
Deconvolution path ('Single-trial Estimates') on Averages scan 1 and lV1, with an erAnal-like
analysis whose preprocess 'tr=2' lets MATLAB's figure labels work (getStimvol and
plotConfidenceIntervals are replaced by stand-ins for that run: fixed events, the arrays kept); on
the 7T session both SNR interrogators for Raw scans 1-2 with its lMT and rMT_oriActivation ROIs. It
records what each prints and what its figures hold (or MATLAB's error) into
`validation/reference_glmv2plots.mat` for `pytest tests/test_glmv2plots_reference.py -s`. The
interrogators' dialogs are answered by stand-ins written to a temporary folder and removed
afterwards; nothing is saved into either session; the figures are deleted. er2beta reads every
slice of the Averages scan: allow a few minutes. roisConfidenceInterval's GLM paths error in MATLAB
(this version was written for an older GLM_v2): their statistics are tested against independent
computations. Section E uses combnk and bootstrp (Statistics Toolbox): without it, E records the
error and its tests skip.

## ROI > Transform and Apply MotionComp Transforms validation against MATLAB

With mrLoadRet not running:

```matlab
addpath(genpath('~/proj/mrTools')); addpath ~/proj/mrPyTools/validation
glmv2tools_check('<example session>')
```

writes `validation/reference_glmv2tools.mat` for `pytest tests/test_glmv2tools_reference.py -s`:
(A) expandROI and divideROI on a synthetic ROI (margins of 0 and with a 0 element, and an ROI
without voxels, among them); (B) on the example session (read only: Averages scan
1, lV1 of mrLastView.mat, anat01_mr_0050) getROICoordinates as transformROIs calls it and
transformROIs in eight cases, its dialogs answered by stand-ins; (C) applyMotionCompTransform on a
session the script makes in a temporary folder (motionComp on two scans, four settings, then onto the
other two) and interpn's 'nearest' at ties. Nothing is saved into the example session; ~/.mrDefaults.mat (motionComp saves
motionCompDefaultParams) is put back as it was, and MATLAB's preferences in memory (the global
mrDEFAULTS) are cleared so that they are read from it again.

## ROI > Convert and Show > Set Group validation against MATLAB

With mrLoadRet not running:

```matlab
addpath(genpath('~/proj/mrTools')); addpath ~/proj/mrPyTools/validation
roimenu_check('<example session>')
```

writes `validation/reference_roimenu.mat` for `pytest tests/test_roimenu_reference.py -s`:
on the example session (read only: Averages scan 1, the five bases of mrLastView.mat, lV1)
(A) convertROICorticalDepth with params in 26 cases, (B) its two dialogs, (C) convertROI with
its dialog answered by a stand-in, (D) Set Group: setROIGroupMenuItem_Callback and its
callbacks copied verbatim from mrLoadRetGUI.m into a temporary folder, driven by a stand-in
dialog. Nothing is saved into the session; the stand-ins are on the path for this script only.

## File and Edit menu items validation against MATLAB

With mrLoadRet not running:

```matlab
addpath(genpath('~/proj/mrTools')); addpath ~/proj/mrPyTools/validation
filemenu_check
```

writes `validation/reference_filemenu.mat` for `pytest tests/test_filemenu_reference.py -s`:
(A) readdicomheader on header dumps the script writes, the main dump also line by line (a
reference made before 2026-11-30 skips part A: MATLAB failed on the dump's CRLF line, a crash
case now); (B) on a session it makes in a temporary
folder (two scans, mrInit): Use current scan's loadAnat (frames 0 and 3), dicomInfo's rows in seven
cases (recorded by a stand-in mrParamsDialog) with viewGet dicom, dicomName, tr and 3d, importROI
of old mrLoadRet ROI files it writes, Copy / Paste sform (the lines of GLM_v2Plugin.m's
callbacks) on four bases, and (B5) the viewSets of the four editable Transforms dialogs (scan sform,
scan2base, base sform with its code, base2scan); (C) every mlrExportOFF .obj / .stl file of a small
surface, and viewGet baseSurface of a surface base. No session is needed and nothing is written
outside the temporary folder; ~/.mrDefaults.mat (importROI saves importROIPath) is put back as it
was -- deleted if the check made it -- and MATLAB's preferences in memory (the global mrDEFAULTS)
are cleared.

## File > Print... validation against MATLAB

With mrLoadRet not running:

```matlab
addpath(genpath('~/proj/mrTools')); addpath ~/proj/mrPyTools/validation
mrprint_check('<example session>')
```

writes `validation/reference_mrprint.mat` for `pytest tests/test_mrprint_reference.py -s`:
(A) strel('disk',R) / strel('square',W) (neighbourhoods and decompositions), imdilate, imerode,
imfill 'holes' and bwperim on fixed images, upSample / upBlur / blur, and which blur and upConv
MATLAB runs (on Apple Silicon the M-files: upConv.m reflects at the edges); (B) mrPrint's
subfunction getROIPerimeterRGB, copied into a temporary function file, on synthetic ROIs over the
left flat base (14 cases: upsampling, line widths 0 and 1.25 among them, filledPerimeter, an ROI
as mask, non-square images); (C) mrPrint itself in mrLoadRet's window (opened by mrOpenWindow
from a temporary folder, deleted without mrQuit; its showROIs and labelROIs recorded) on the
example session (Averages scan 1, the corAnal in memory, overlay ph, lV1 and its half) -- 15
cases on the left flat base, anat01_mr_0050 and a non-square flat, upsampled images that are not
NaN and whichROIisMask's error cases among them, the defaults and options through a stand-in
mrParamsDialog -- each 'Print figure' harvested (image, lines, labels, title, colour bar). Needs
the Image Processing Toolbox. mrErrorDlg raises its error during the run (a stand-in). Nothing is
saved into the session; ~/.mrDefaults.mat (mrOpenWindow saves it) is put back as it was --
deleted if the check made it -- and the global mrDEFAULTS cleared; the figures are closed.

## Edit > Scan > Edit Stimfile validation against MATLAB

With mrLoadRet not running:

```matlab
addpath(genpath('~/proj/mrTools')); addpath(genpath('~/proj/mgl')); addpath ~/proj/mrPyTools/validation
editstimfile_check('<7T event-related session>')
```

writes `validation/reference_editstimfile.mat` for `pytest tests/test_editstimfile_reference.py -s`:
(A) makeTraces and getedges on a copy of the 7T session's stimfile *_stim17.mat; (B) mgl's editStimfile
on that copy (its position set to 560 x 420 and figures undocked for the run; R2025b draws the
figure at a size of its own -- 559 x 481 on 2026-11-30 --, which the reference records; sections B
and C must agree), its figure, dialog and global harvested by
a timer that polls until the dialog is up, then volnum 5, Delete volume, Export and Save through the
dialog's own callbacks (askuser answered Yes by a stand-in), the saved file and its backup; (C) the
same with a synthetic RIKEN .car file, a procpar that fits its 19 pulses (one slice, epi64alt1k)
and peak files (needs gru/riken's readcar; it and jgMatlab are added from ~/proj when found); (D)
getSmoothColor and datenum (of the stimfile's end time). Only a temporary folder is written; the session is read; a base-
workspace variable `stimfile` is put back; ~/.mrDefaults.mat (figure positions) is put back as it
was.

## Edit > Scan > View in mlrVol validation against MATLAB

With mrLoadRet not running:

```matlab
addpath(genpath('~/proj/mrTools')); addpath ~/proj/mrPyTools/validation
mlrvol_check('<example session>')
```

writes `validation/reference_mlrvol.mat` for `pytest tests/test_mlrvol_reference.py -s`:
(A) mlrVol on volumes the script makes with eight kinds of header -- its state, images, axis
labels and coordinate fields; (B) mlrImageXform, and which of its calls error in MATLAB; (C)
mlrImageOrient; (D) mlrnum2str and the header text; (E) View in mlrVol on Averages scan 1 (mlrVol
loads the whole series: 2.4 GB in MATLAB's memory); (F, G) the Controls and the alignment
controls, driven by a timer while MATLAB's modal Controls dialog waits. Displays are closed
without mlrVol's own close handler and ~/.mrDefaults.mat is put back as it was: nothing is written
into the session.

## setStimfile (Edit > Scan > Set Stimfiles..., `mrpytools set-stimfile`) validation against MATLAB

The lab's `setStimfile` (gru/mrTools/setStimfile.m, not part of mrTools) links the mgl stimfiles
of Etc to the scans of group 1; the port is src/mrpytools/edit/setstimfile.py, with groupInfo's
printout (edit/info.py `group_info_lines`) and scanInfo's dialog rows (edit/info.py
`scan_info_fields`, Edit > Scan > Info). `validation/setstimfile_check.m` needs no data: it
makes a session of four tiny runs with mrInit in `validation/out/setstimfile/session/` (that folder
is made new at each run; the stimfiles the cases use go into `validation/out/setstimfile/stimfiles/`)
and records (A) groupInfo's printouts, (B) setStimfile in 22 cases -- each from the session as
mrInit made it, with the case's stimfiles in Etc and its links set first --, its question answered
by a stand-in `input.m` that the script writes for each case into the folder setStimfile runs in
(and deletes after it): the printout, the error, the links saved in mrSession.mat, and (C)
scanInfo's rows (`retval = scanInfo(scanNum, groupNum)`) for every scan of a copy of the session in
`validation/out/setstimfile/scaninfo/` with stimfiles linked and a group MotionComp it adds
(saveNewTSeries). It adds ~/proj/gru/mrTools to the path for the run when setStimfile is not on
it, puts the path and ~/.mrDefaults.mat back (and clears the preferences in memory), and writes
nothing but that folder, the reference and a temporary folder of its own (MATLAB's tempname: the
stand-ins for input and mrErrorDlg), which it deletes at the end. With mrLoadRet not running, in
MATLAB, one command at a time:

```matlab
addpath(genpath('~/proj/mrTools')); addpath ~/proj/mrPyTools/validation
```

```matlab
setstimfile_check
```

writes `validation/reference_setstimfile.mat` for `pytest tests/test_setstimfile_reference.py`,
which runs each case again on a copy of `validation/out/setstimfile/session/` in its temporary
folder: where the port behaves as MATLAB, the printout and the links saved are compared with
MATLAB's line by line (the port's own volume-count lines -- 'Scan 3 has 128 volumes, junk frames
included, but ... counted 9 ...', which MATLAB does not print -- left out by their exact form and
checked on their own); where it fixes one of MATLAB's traps (docs/differences.md, "setStimfile:
linking stimfiles to scans" -- Enter saving, a typo or a 'Y' unlinking every scan, unknown numbers
and short arrays unlinking scans, links that are no listed stimfile replaced or removed, names
with a prefix, a stimfile without myscreen, two stimfiles with one number), the test checks what
MATLAB did -- as the code reading predicts it -- beside what the port does; and Edit > Scan >
Info's rows are compared with scanInfo's (names, values, options, help texts). The test also needs
`validation/out/setstimfile/` (copy it with the reference to another computer; the manifest does
not record it). Several cases end with an error on purpose (MATLAB's traps): the script's last
line says how many.

## loadROITSeries (scripting API) validation against MATLAB

loadROITSeries (mrLoadRet/File/loadROITSeries.m) is ported with all its options as
`mrpytools.io.roitseries.load_roi_tseries` (also `loadROITSeries`; its docstring is the help:
`help(load_roi_tseries)`, or call it with no arguments), with getROICoordinates' struct form,
getROICoordinatesMatching (core/roi_coords.py) and getArgs (core/getargs.py); API only (mrLoadRet
has no menu item for it). `validation/loadroitseries_check.m` needs no data: it makes a session
of three tiny runs of different geometry with mrInit in `validation/out/loadroitseries/session/`
(made new at each run: NaN voxels in two runs, a second group MotionComp made with saveNewTSeries,
ROI files in its ROIs folder and one in the session folder) and records loadROITSeries in 87
cases -- each from a new view holding the same five ROIs -- : the printout, what it returned
(every field), the error, and the view as MLR holds it afterwards (getROICoordinates' side effect
on the view's ROIs). The ROI dialog is answered by a stand-in for mlrGetPathStrDialog, mrErrorDlg
by one that raises -- put back on top of the path after each case's newView, whose mlrPath can put
mrTools above them, and recorded per case --; verbose ('No') and defaultPrecision ('double') are
set for the run and ~/.mrDefaults.mat is put back afterwards, the path too; nothing is written but
that folder, the reference and a temporary folder of its own, which it deletes. With mrLoadRet not
running, in MATLAB, one command at a time:

```matlab
addpath(genpath('~/proj/mrTools')); addpath ~/proj/mrPyTools/validation
```

```matlab
loadroitseries_check
```

writes `validation/reference_loadroitseries.mat` for `pytest tests/test_loadroitseries_reference.py`,
which runs each case again on a copy of `validation/out/loadroitseries/session/`: where the port
behaves as MATLAB, the printout (disppercent's progress reduced to its 'took' line, the times
replaced) and every struct are compared with MATLAB's; where it fixes one of MATLAB's data errors
(several struct entries returning the ROIs before them again, a previous result passed back in,
an ROI named with one character, a name with another extension, text values such as
'keepNAN','false'), the same with `matlab=True`, and what the default gives instead; where MATLAB
fails (docs/differences.md, "loadROITSeries" -- a path naming a loaded ROI, a numeric vector,
matched voxels outside the target scan, scans and groups that do not exist, an unknown
matchGroupNum name, 'loadType=Block', Cancel in the dialog, ...), MATLAB's error and what it
printed before, beside what the port does. The test also needs `validation/out/loadroitseries/`
(copy it with the reference to another computer; the manifest does not record it). Several cases
end with an error on purpose (MATLAB's crashes): the script's last line says how many.

## getStimvol: event-time, AFNI and stimvol stimfiles validation against MATLAB

getStimvol (mrLoadRet/Analysis/EventRelated/getStimvol.m), which every event-related analysis
(Event Related Analysis, GLM Analysis, GLM analysis (v2)) uses to place a scan's events, reads
four kinds of stimfile (viewGet's viewGetLoadStimFile tells them apart): mgl stimfiles, event
times (`mylog.stimtimes_s`, onset times in seconds per condition, optionally
`mylog.stimdurations_s` and `stimNames`), AFNI-style time series (`stimts`, volumes x conditions)
and stimvol files (`stimvol`, `stimNames`); the port is src/mrpytools/analysis/stimvol.py, with
the refusal of a concatenation whose runs do not each have one stimfile and a warning for an
average whose stimfiles differ (docs/differences.md, "Fixed on purpose" and "Stimfiles of every kind";
`get_stimvol(..., matlab=True)` gives MATLAB's result wherever MATLAB gives one).
`validation/stimvol_check.m` needs no data: it makes a session of six tiny runs with mrInit in
`validation/out/stimvol/session/` (made new at each run; 2 junk frames in runs 1-4), a
Concatenation of runs 1-4 (concatTSeries), three Averages (averageTSeries: runs 5-6, runs 1-2, run
3 alone) and a second Concatenation, of the first two Averages, writes the stimfiles into its Etc,
and records getStimvol in 52 cases -- each from a new view with the case's stimfiles linked to Raw
scans (and to scans of other groups themselves), the case's volTrigRatio set in memory --: loadScan
and getStimvol's printouts, the stimvols, names, durations and supersampling factors returned, the
error, the last warning, and viewGet's stimfile list with removeEmpties 0 (the runs' positions).
The cases: event times with every duration and supersampling option ('Set value' without
designSupersampling, a designSupersampling 'Automatic' changes, 'Block' with a negative time and
with events out of order, fewer and more durations than times), AFNI and stimvol files, on a
single scan and on the concatenation, volTrigRatio (an AFNI file scaled, an event-times file not,
its 'missing entry' and 'not a scalar' messages); a concatenation with a run that has no stimfile
(MATLAB's misplaced events recorded), with a run linked to two stimfiles (MATLAB's error), with a
run linked to a stimvol file holding no events, linked itself to one stimfile; averages with
identical and with different stimfiles, with junk frames, with a scan linked to two, with a
stimfile of their own; the concatenation of two averages; the average of one scan whose Raw scan
is linked to two. mrErrorDlg is answered by a stand-in that raises -- put back on top of the path
after each case's newView, whose mlrPath can put mrTools above it, and recorded per case --;
verbose ('No') is set for the run and the warning backtrace turned off, ~/.mrDefaults.mat, the
backtrace setting and the path put back afterwards; nothing is written but that folder, the
reference and a temporary folder of its own, which it deletes. With mrLoadRet not running, in
MATLAB, one command at a time:

```matlab
addpath(genpath('~/proj/mrTools')); addpath ~/proj/mrPyTools/validation
```

```matlab
stimvol_check
```

writes `validation/reference_stimvol.mat` for `pytest tests/test_stimvol_reference.py`, which runs
each case again on a copy of `validation/out/stimvol/session/`: where the port behaves as MATLAB,
the printout (MATLAB's 'Warning: ...' lines beside the port's warnings; of loadScan's printout the
'Setting total junk frames' line, the one the port prints too), the stimvols, names, durations and
supersampling factors, and viewGet's stimfile positions are compared with MATLAB's; where it fixes
one of MATLAB's data errors (a run without a stimfile, a concatenation linked itself: the
stimfiles taken in order; an average's different stimfiles: the first one's; more durations than
times; 'Block' durations of events out of order), the same with `matlab=True`, and what the default
gives instead; MATLAB's own errors (mrErrorDlg's texts), the same text; where MATLAB fails
(stimtimes_s not a cell, a run or an averaged scan linked to two stimfiles, an average with junk
frames, the view form on an average, 'Block' with a negative time, fewer durations than times, the
concatenation of two averages, the average of one scan whose Raw scan is linked to two), MATLAB's
error beside what the port does. The test also needs `validation/out/stimvol/` (copy it with the
reference to another computer; the manifest does not record it). Several cases end with an error
on purpose (MATLAB's crashes): the script's last line says how many.

Existing sessions: `mrpytools check-session <session>` reports the stimfile links MATLAB's analyses
read wrongly -- a concatenation whose runs and stimfiles do not pair, a scan made from one linked to
several -- read only, with what MATLAB did with them and how to link them (cli.py
`check_stimfiles`; exit status 1 when it finds one); a scan whose several stimfiles (an average's)
differ is noted without counting (an average may serve another purpose: an analysis of it takes the
first stimfile's events, MATLAB's and the port's, the port with a warning).

## mrDispOverlay (a map from a script in the window, `mrpytools disp-overlay`) validation against MATLAB

mrDispOverlay (mrLoadRet/Analysis/QuickAnalysis/mrDispOverlay.m) shows a map computed in a script
as an overlay in the mrLoadRet window; the port is src/mrpytools/analysis/dispoverlay.py
(`mr_disp_overlay`, also as `mrDispOverlay`; its docstring is the full help) with
src/mrpytools/gui/show.py for the window, `get_mlr_view` (getMLRView) for the open window's view
and `wait_for_windows` for the end of a script. **How to use it** -- by task, with maps computed
from a session's time series and the terminal command -- is the user guide
[docs/mr_disp_overlay.md](docs/mr_disp_overlay.md). In IPython or Jupyter the window stays live and
the prompt comes back (the first call turns IPython's Qt event loop on -- `%gui qt` -- when no
event loop runs). IPython is not in the venv by default: `pip install ipython` there once, then
`ipython`. In IPython, on the example data read-only -- nothing is written, not even
mrLastView.mat when the window is closed, and the session stays read-only for the rest of the
process, also when a later call opens it again:

```python
import numpy as np
from mrpytools.core.mlr import open_session
from mrpytools.core.view import new_view, view_get
from mrpytools.analysis.dispoverlay import mr_disp_overlay, get_mlr_view

open_session("<example session>", read_only=True)
v = new_view()
dims = [int(d) for d in np.ravel(view_get(v, "scanDims", 1, 3))]   # Averages, scan 1
m = np.random.rand(*dims)
mr_disp_overlay(m, 1, 3)                                         # mrDispOverlay(map,1,3)
mr_disp_overlay(-m, 1, 3, get_mlr_view(), overlayName="minus")   # into the same window
_, analysis = mr_disp_overlay(m, 1, 3, show=False)               # MATLAB's two outputs
```

In a plain script (`python myscript.py`) a call that opens the window waits until the window is
closed, as matplotlib's show() does (the script would end, and its window with it): show the maps
in one call --

```python
mr_disp_overlay([m, -m], 1, 3, overlayNames=["plus", "minus"])   # waits until it is closed
```

-- or make the calls with `block=False` and wait at the end:

```python
from mrpytools.analysis.dispoverlay import wait_for_windows
mr_disp_overlay(m, 1, 3, block=False)
mr_disp_overlay(-m, 1, 3, get_mlr_view(), overlayName="minus")
wait_for_windows()                                               # until the window is closed
```

With matplotlib's default macosx backend, pyplot turns IPython's 'osx' event loop on when it is
first used, and IPython refuses `%gui qt` while that loop runs: the call then waits as in a script
(a line says so) -- `%matplotlib qt` before plotting, or `%gui` then `%gui qt`, gives a live window
and prompt. In a session of your own (not read-only), `mr_disp_overlay(m, 1, 3, None,
"overlayName=rand", "saveName=randAnalysis")` saves the analysis without showing it ('Saving
<file>...done'). Closing the window is mrQuit: mrLastView.mat is saved unless the session is
read-only.

Maps made by other programs, from the terminal (`mrpytools disp-overlay --help`): NIfTI files read
and checked against the scan as File > Import > Overlay reads them; the window opens and the
command ends when it is closed (`--read-only`: nothing written, not even mrLastView.mat), or with
`--save-name` the analysis is saved without it:

```
mrpytools disp-overlay <session> zstat1.nii.gz --scan 1 --group MotionComp --range -5 5
```

```
mrpytools disp-overlay <session> map.nii --scan 1 --group Raw --name myMap
```

`validation/dispoverlay_check.m` needs no data and opens no window: it makes a session of three
tiny runs (scans 1-2 of 4x3x2 voxels, scan 3 of 3x3x2) with mrInit in
`validation/out/dispoverlay/session/` (made new at each run) and a group Second holding a copy of
scan 1, makes two analyses with mrDispOverlay itself (erAnal -- maps for scans 1 and 2, overlay r2
with interrogator eventRelatedPlot -- and existing), and records mrDispOverlay in 66 cases where
it starts no mrLoadRet -- with two outputs and no view (a view made and deleted), with saveName, or
with a view from newView --: the printout, the error, whether the returned view is empty, the
returned analysis whole (every overlay field, the data per scan, params with scanNum and
tseriesFile, range, clip, colormap, alpha, colormapType, interrogator), the saved file (found under
the session, loaded -- with its variable's name --, deleted), whether MLR was cleared and the case's view afterwards (current
group, scan, analyses, overlays). The cases: one map; several maps for one scan with and without
overlayNames (fewer names than maps, names with a space, overlayName and overlayNames both,
overlayNames as one text); several scans with a map each and one map for all; too few maps; cmap,
colormapType, range and clip as values, cells and strings, a range that does not hold the clip;
empty option values; interrogator in both forms; analName; params as a struct, as 'params.x' pairs
and both; d (one scan, two scans, no maps with and without overlayNames); saveName (no view, a
view, group 2, a name with a space, into the current analysis, into an analysis passed in, a group
given by name); repeated, unknown and quoted options, an argument that is no text; a map of the
wrong size; a scan and a group out of range; the view's current analysis (an overlay added, one of
the same name, d without maps with and without overlayNames, a save, another group); an analysis
passed in (an overlay added, one of the same name with and without an interrogator, without its
overlays field, a save); and probes: no arguments (the help), two, getMLRView without a window,
disppercent's printout (also with a line printed while its line is open). mrErrorDlg is answered
by a stand-in that raises -- put back on top of the path in every case --; verbose ('No'),
defaultPrecision ('double') and overwritePolicy ('Overwrite') are set for the run, your values
recorded first, overlayRangeBehaviour recorded (the test runs the port with it),
~/.mrDefaults.mat and the path put back afterwards; nothing is written but that folder, the
reference and a temporary folder of its own, which it deletes. With mrLoadRet not running, in
MATLAB, one command at a time:

```matlab
addpath(genpath('~/proj/mrTools')); addpath ~/proj/mrPyTools/validation
```

```matlab
dispoverlay_check
```

writes `validation/reference_dispoverlay.mat` for `pytest tests/test_dispoverlay_reference.py`,
which runs each case again on a copy of `validation/out/dispoverlay/session/` -- MATLAB's option
lists passed to the port as they are (it parses them as evalargs does), `show=False` where MATLAB
had two outputs and no view --: where the port behaves as MATLAB, the analysis (the dates
excepted), the saved file and its place, the returned view, the view afterwards and the messages
(read as a terminal shows mgl's disppercent; viewSet newOverlay's timing left out; saveAnalysis'
'Saving <file>...done' on both sides); MLR cleared or not -- the port keeps the session open
where MATLAB's deleteView of the last view clears MLR (docs/differences.md, "mrDispOverlay in the
window") --; MATLAB's own error (a group out of range), the same text; where MATLAB fails (a group
given by name -- after it saved: its file compared with the port's --, an analName with a space,
overlayNames as one text, no maps without overlayNames -- `length(overlayNames)` of a variable
never set, mrDispOverlay.m:197, into a new analysis or the view's current one --, no maps with
overlayNames into a new analysis -- dateString, :294 --, an analysis without an overlays field,
too few maps with two outputs), MATLAB's error beside what the port does; d with two scans, where
both refuse, MATLAB's failure beside the port's ValueError; a scan out of range, where MATLAB does
not fail -- viewSet newOverlay warns 'Incorrect number of scans' and installs no overlay, viewSet
curScan prints 'Scan 5 out of range' -- and the port refuses (ValueError), both side by side. The
test also needs `validation/out/dispoverlay/` (copy it with the reference to another computer; the
manifest does not record it). Several cases end with an error on purpose (MATLAB's crashes): the
script's last line says how many. The window itself is the GUI tests' (`python -m pytest -m gui
tests/test_gui.py -k disp_overlay -rs`).

## Concatenate: projectOutMeanVector validation against MATLAB

With mrLoadRet not running:

```matlab
addpath(genpath('~/proj/mrTools')); addpath ~/proj/mrPyTools/validation
projection_check
```

writes `validation/reference_projection.mat` for `pytest tests/test_projection_reference.py -s`:
(A) eventRelatedDetrend and projectOutMeanVector's matrix mode on fixed inputs; (B) on a session
it makes in a temporary folder (4 scans of 6 x 5 x 4 voxels with a global component, runs of
20/24/20/20 frames after 2 junk frames, scan 4 shifted one voxel; ROIs src, tgt and extra): 11
concatTSeries cases with projectOutMeanVector -- a warped concatenation, a Merge with the
projectionAnal reload, and three concatenations of concatenations that fail in MATLAB (one with an
ROI target, which records MATLAB's write-back of the first run's frames into the second) among
them --, the dialogs through stand-ins (mrParamsDialog, selectInList, buttondlg; Cancel and nothing
ticked), and projectOutMeanVector on its own, with and without removeJunk; (C)
projectOutMeanVectorPlot's figures harvested in 18 cases. Nothing is written outside the temporary
folder; ~/.mrDefaults.mat is put back as it was (deleted if the check made it), the global
mrDEFAULTS cleared, the figures closed.

## makeFlat's 3-D viewer (mrFlatViewer for a start point and radius) validation against MATLAB

With mrLoadRet not running:

```matlab
addpath(genpath('~/proj/mrTools')); addpath ~/proj/mrPyTools/validation
flatviewer_check('<example subject's surfRelax>', '<example session>')
```

writes `validation/reference_flatviewer.mat` for `pytest tests/test_flatviewer_reference.py -rs`:
(A) makeFlatFromRadius, copied into a temporary function file, on the example subject's surfaces -- start
vertices, patches, triangles, distances; (B) mrFlatViewer as makeFlat calls it, on a view of the
example session in memory (its flat and a surface base), driven through its dialog's own callbacks
by a timer -- radius, x / y, whichSurface, patchColoring, displayROIs, the slider and its text box
--, harvested after each step; (C) mrFlatViewer of the real flat *_left_WM_Flat_77_44_114_Rad45
(the patch alone): whichSurface Patch, 3D Anatomy, Inner, Patch and a colouring, recording the
axes' View, YDir and CameraUpVector after each (the view-state model: MATLAB's picture at every step, his run of 2026-11-30). Each dialog
closes by itself with Cancel (a second timer cancels any dialog still open, at the latest after 10
minutes): do not press its buttons; it takes a minute or two. Nothing is written, and
~/.mrDefaults.mat is put back. Without the second argument parts A and C run.

## Cubic / spline interpolation and Combine/Transform's baseSpace validation against MATLAB

With mrLoadRet not running:

```matlab
addpath(genpath('~/proj/mrTools')); addpath ~/proj/mrPyTools/validation
interp_check
combinebase_check('<example session>')
```

`interp_check` writes `validation/reference_interp.mat` for `pytest tests/test_interp_reference.py
-rs`: interp3 / interpn / interp2 and 4-D interpn with 'cubic' and 'spline' on random volumes it
makes (interior, edge and outside points, NaN in the data, NaN / Inf queries, grids of 1-3
samples), warpAffine3 and warpAffineInterp3 with every method, and (part F, added after the
user's first run of 2026-12-01) probes of what that run left inferred: a NaN coordinate with
another one outside, interp2's spline with NaN rows, several NaN slices, Inf in the data, the
cubic NaN halo, the Horner order at infinite coordinates, 'nearest' a few ulps from .5 with a
border; part F2f (added 2026-12-02, `ref.scriptVersion` 3) probes what part F's one +Inf left
inferred: a -Inf, an extrap with points outside, interpn, interp2 and 4-D interpn with an Inf,
+Inf and -Inf in one cell, a NaN in the first or last slice with an Inf in a kept one, a NaN and
an Inf in one slice -- each spline probe with a 'linear' twin. Errors are recorded, not raised
(part F: with the first frames of their stack); nothing is saved but the reference.

`combinebase_check` writes `validation/reference_combinebase.mat` for `pytest
tests/test_combine_basespace.py -rs`: on the example session's left flat, read only, the forward
resampling into the flat's base space (A; A2: nearest, cubic and spline on their own, and an empty
scan), the ten baseSpace runs (B -- every one fails in R2025b at combineTransformOverlays.m:443,
sub2ind's "Out of range subscript." for NaN subscripts; B2 repeats them with a stand-in sub2ind that
lets NaN through, so that MATLAB's put-back numbers are recorded), and exportToNewGroup on a copy of
the session it makes in a temporary folder (C). The real session is checked unchanged afterwards.
The tests that need parts A2 / B2 / F skip until the scripts have been run again after
2026-12-01, those of interp_check's part F2f until it has been run again after 2026-12-02
(`ref.scriptVersion`; the user's runs of 2026-12-01 21:06-21:12 and 2026-12-02 12:49 made them).

## mrAlign validation against MATLAB (three scripts)

mrAlign is a program of its own (`python -m mrpytools.align`, or `mrpytools align`), as in
MATLAB. Its three check scripts run with mrLoadRet and mrAlign not running, after

```matlab
addpath(genpath('~/proj/mrTools')); addpath ~/proj/mrPyTools/validation
```

**The computations**:
`mralign_check('<example subject's surfRelax>/<subject>_mprage_pp.img', '<example session>/Anatomy/anat01_mr_0050.nii')`
writes `validation/reference_mralign.mat` for `pytest tests/test_align_reference.py -rs`:
(A) synthetic data it makes and keeps: fminsearch cases and its iterative display, errGaussRob,
intensityContrastCorrection with every step recomputed by a literal copy, mrReduceVolume /
convXYZsep, interpVolume, estMotion3 with and without its mask (robust, affine, crop, phase),
imageMosaic, hist2, mutualInformation, clipRange, getGuiXform; (B) the real pair, read only:
mrAlignGUI opened invisibly, the volumes loaded through its own callbacks, the alignment from the
qforms, then computeAlignment coarse, fine (NIter 20) and checkAlignment(1), with estMotion3 and
intensityContrastCorrection shadowed by recorders. Dialogs are stand-ins that note what they were
asked (questdlg answers its default). Nothing is saved but the reference; the path,
~/.mrDefaults.mat and the figures are restored. Part B takes about 10-20 minutes. The whole fine
run in Python: `MRPY_SLOW_TESTS=1 python -m pytest tests/test_align_reference.py -k fine_run -s`.

**The File, Manual Alignment and Compute Alignment menus, Export to mrLoadRet-4.5 and Export
Talairach**: `mralignfile_check` writes `validation/reference_mralignfile.mat` for
`pytest tests/test_align_file_reference.py -rs`: (A) getGuiXform in five states, num2str /
str2double texts and the arrows; (B) about 75 cases of mrAlign's callbacks, called through
`mrAlignGUI('<callback>', hObject, [], handles)` in a freshly opened window, on 32 files it writes
into a temporary folder (their bytes are kept, so the Python test reads the same files): loads,
saves (the bytes written), imports, exports, the manual items, Set Base Coordinate Frame, Write
Tif, undo, stop, the orientation buttons, crop, the Advanced menu; (C) Export to mrLoadRet-4.5
and Export Talairach on a session it makes. Stand-in dialogs record every question. Nothing is
written outside the temporary folder; ~/.mrDefaults.mat is put back.

**The image, the Talairach tool and Check Alignment**: `mraligndisplay_check` writes
`validation/reference_mraligndisplay.mat` for `pytest tests/test_align_display_reference.py -rs`:
(A) refreshAlignDisplay on mrAlign's own window for 17 states (orientations, alpha, Overlay,
Transpose, Flip, rotated / scaled xforms, NaN, a constant clip, single precision, edges); (B)
talairach on a volume it writes into a temporary folder, driven by a timer through its dialog's
callbacks and its mouse handler, harvested after every step in seven runs (OK, Cancel, a view
closed, the dialog's close button then Cancel, a talinfo with a turned vol2view, a click outside
then an edit, a 4-D volume); (C) Set
Talairach Tranform from scratch, from a talInfo, from a vol2tal and on a path with a blank (the
last two fail in MATLAB), and Cancel, with the base .mat saved into the temporary folder; (D)
checkAlignmentGUI's figure for the three corrections on 5 slices, on 12 slices and with a constant
first slice; (E) setTalXform_Callback's arithmetic; (F)
MATLAB's default ticks. Its windows open and close by themselves in about a minute: don't touch
them. Nothing is written outside the temporary folder; ~/.mrDefaults.mat is put back.

After `mralignfile_check` has run, check once in MATLAB that a mrLastView.mat from which the port
removed bases (Export to mrLoadRet-4.5's "Choose bases to remove") still loads: on a COPY of a
session, run the export in mrPyTools' mrAlign choosing a base to remove, then in MATLAB
`load('mrLastView.mat')` in that copy (the removed bases' graphics handles stay unreferenced in
the file's subsystem data, as in every mrLastView.mat MATLAB itself reads with
`load(...,'viewSettings')`).

The window's position is saved into ~/.mrDefaults.mat (figloc.mrAlignGUI) in MATLAB's characters,
converted with MATLAB's character size on the user's Mac, 7.04 x 15.04 pixels (`MATLAB_CHAR_SIZE`
in src/mrpytools/align/runner.py), measured from `mraligndisplay_check`'s record of
checkAlignmentGUI's figure in pixels and characters (2026-12-01;
tests/test_align_display_reference.py checks it). On another Mac, or after a change of MATLAB's
default font, the same record gives the new numbers.

## pRF (v2) validation against MATLAB (two scripts)

Analysis > pRF Analysis (v2), the port of the gru plugin pRFv2, is validated on the user's 7T
retinotopy session, **read only** (neither script writes into it: no pRF.m without a stand-in for
saveAnalysis, never saveStimImage). With mrLoadRet not running:

```matlab
addpath(genpath('~/proj/mrTools')); addpath(genpath('~/proj/mgl')); addpath ~/proj/mrPyTools/validation
prffit_check('<7T retinotopy session>')
prf_check('<7T retinotopy session>')
```

`prffit_check` writes `validation/reference_prffit.mat` for `pytest tests/test_prf_fit_reference.py
-rs` (about 10 minutes on the work Mac, 2026-12-02; the Statistics Toolbox for corr, the Optimization Toolbox for the
lsqnonlin parts, which skip without it): (A) synthetic inputs it makes and keeps -- the HRFs, each
model file's commands, scaleAndOffset, applyConcatFiltering, getModelResidual, fminsearchbnd,
lsqnonlin (which algorithm it runs, also in pRFFit's seven-argument form), resample, corr, median;
(B) the session: voxels chosen with the pRFNext r2 overlay, Raw scan 1 and Concatenation scan 1
fitted as pRF.m calls pRFFit (through a temporary copy of pRFFit.m with recorder lines, checked
against the original on one voxel) -- the prefit, gaussian with all three algorithms, the seven
rfTypes on Raw scan 1, models/pRF_DoG_CSS.m called directly on Raw scan 1's stimulus (MATLAB's
pRFFit never runs that file: its 'gaussian-DoG-CSS' fits divNorm, where the port's default fits
pRF_DoG_CSS.m -- docs/differences.md), gaussian-hdr on the concatenation (where MATLAB is
expected to stop).
`MRPY_SLOW_TESTS=1` redoes every voxel's fits in Python.

`prf_check` writes `validation/reference_prf.mat` for `pytest tests/test_prf_reference.py -rs`
(about 5 minutes on the work Mac; it opens an mgl window nine times -- part A's redraws, the first a warm-up
whose image is thrown away (the first mgl window of a MATLAB session grabbed frames of another
size on 2026-12-02): leave it alone): (A) the
eight Raw runs' saved pRFStimImage and the images mgl redraws now, and the stim cell of Raw scan 1
and Concatenation scan 1 as pRFFit returns it; (B) pRFGUI's rows through a recording dialog
stand-in; (C) pRF.m on a 6-voxel ROI made in memory, with saveAnalysis shadowed by a recorder (the
installed analysis recorded); (D) pRFPlot's figure for one voxel; (E) a literal transcription of
getVoxelRestriction on the session's surface base (loaded read only) and a flat made from it. The
Parallel Computing Toolbox's Pool.AutoCreate is switched off for the run and restored;
~/.mrDefaults.mat is put back. Both scripts start one disppercent before they call pRFFit, as
mrLoadRet's own calls would have: pRFFit.m's prefit loop calls disppercent(i/n) without starting
one, which stops in a fresh MATLAB session ('Unrecognized field name "verbose"', the first runs of
2026-12-02). Then `python tools/reference_manifest.py --update prffit prf`.

### pRF (v2) speed on this computer

`python tools/prf_bench.py` (in the venv, from the repository's folder; synthetic data only,
nothing read from or written to a session; one to three minutes) fits the same synthetic voxels
through the driver's worker pool in a fresh process per configuration -- by default 1 worker and
every core, the lean objective (the default since 2026-12-03) against the existing one, a
full-field stimulus and one with a disc aperture -- and prints the time per voxel and how far
the configurations' fitted parameters differ; `--blas both` adds the BLAS libraries' own thread
count against one thread per process, `--workers 1,4,8,16`, `--rftype`, `--algorithm`,
`--aperture`, `--objective` choose others. The results go to `validation/out/prf_bench_*.json`
(git-ignored), for the next working session to read.

## Elliptical pRF: the AFNI reference

The port's own rfType 'gaussian-elliptical' (`models.elliptical_rf`) has no MATLAB counterpart.
Its formula and orientation convention are checked against AFNI (first run on the work Mac on
2026-12-04: the v1.2 model agrees; the pre-2018 one awaits version 4 of the script, below), whose
model Silson, Reynolds, Kravitz & Baker used (2018, J Neurosci 38:2294;
correction 38:9303): `validation/afni_prf6_check.sh` runs AFNI's `get_afni_model_PRF_6`
(Conv_PRF_6, version 1.2 of 20 Jun 2018: the corrected ellipse) and, if AFNI has it,
`get_afni_model_PRF_6_BAD` (the pre-2018 model; a cmake build of AFNI may not make it -- then its
runs are left out, the sidecar says so and its two tests skip) on a 101 x 101 stimulus it makes
with 3dcalc, for the 14 designed parameter sets of `validation/afni_prf6_cases.txt`, and writes
AFNI's own 2-D Gaussian images and model time courses into `validation/reference_afniprf6.nii` and
its sidecar `validation/reference_afniprf6.json` (made by `validation/afni_prf6_sidecar.awk`;
git-ignored, about 6 MB). It needs no data and no MATLAB, reads and writes nothing else (it works
in a temporary folder it removes, also when interrupted, and switches off AFNI's command log
`~/.afni.log`) and should take about a minute (not timed yet). It is a POSIX sh script, run with
`sh` from any login shell (its first version, a tcsh script, stopped at its first here-document
on the work Mac). One command at a time, in tcsh, in the repository's folder:

```
cd ~/proj/mrPyTools
```

First, in the venv, the script's self-tests (seconds; no AFNI needed: they run the script itself
with stand-in AFNI programs, below, and write nothing into validation/):

```
python -m pytest tests/test_prf_elliptical_afni.py -rs
```

Then, with AFNI on the PATH, the real run (its log, in the git-ignored validation/out/, is for
the next working session):

```
sh validation/afni_prf6_check.sh >& validation/out/afni_prf6_check.log
```

The screen stays empty until it ends (cut before `>&`, the command prints there instead; cut
after `sh`, an empty sh prompt waits: type `exit`). It logs each run, `ok` or `FAILED` with AFNI's
error output (which also goes into the sidecar; the exit status is then 2), and exits 1 having
written nothing if a stimulus or the final 3dTcat fails. Then, in the venv
(`--update=afniprf6`, with the `=`, so that the suite's name cannot be cut off the command:
`--update` alone records every reference file present):

```
python tools/reference_manifest.py --update=afniprf6
```

```
python -m pytest tests/test_prf_elliptical_afni.py --require-reference -rs
```

The tests infer AFNI's pixel -> (x, y) mapping from the circular cases alone (exactly one of 16
candidate axis permutations, flips and pixel conventions must fit) and assert that it is the one
expected from AFNI's source (x from the first pixel index, y from the second, -1 at the centre of
the first pixel and +1 at the last's), compare every Gaussian image with `models.elliptical_rf` on
that grid to AFNI's float32 rounding, every time course with the port's stimulus product (one
scale and AFNI's demeaning; the scale must be A over the RF's sum), and identify the pre-2018
model's convention among eight candidates -- what the original 2018 analyses computed -- and
assert that it is the one expected from the v1.2 help (the major axis along y at theta 0,
clockwise, half the cross term). `get_afni_model_PRF_6_BAD` takes no NT (AFNI added it to
`get_afni_model_PRF_6` alone, in 2020): its time series is 144 frames long, and on the 83-frame
stimulus it crashed (AFNI 26.3.14, 2026-12-04: exit status 139 after `** PRF: dset nt = 83,
tslen = 144`), so since version 4 the script gives it alone the 83 frames followed by 61 blank
ones (the sidecar's `stimulus_bad`; `get_afni_model_PRF_6` keeps the 83 frames and NT = 83), and
of the values it prints, counted in the sidecar (`n_values`), the first 83 are compared (or all,
if fewer -- at least 13). A failure names the case and what AFNI's image holds. Beyond AFNI's own
output, these tests are proven by the file's self-tests, which need no AFNI: on fake references in
the script's format (with `get_afni_model_PRF_6_BAD` printing 144, 83 or 50 values, or absent;
broken ones fail), and on the script itself, run with the system's `/bin/sh` and tools (on a Mac
those of the real run) and stand-in AFNI programs that draw the documented v1.2 ellipse and print
as AFNI 26 does -- the reference it writes passes every test of the suite; a failing run is
recorded and the rest goes on; a failing stimulus or 3dTcat, Ctrl-C, or no AFNI leaves nothing
behind; version 3's stimulus for `get_afni_model_PRF_6_BAD` fails as it did with AFNI. Those runs
write into a test folder named by `MRPY_AFNI_PRF6_TEST_OUTDIR`, which is for the tests only (never
set it for the real run).

## Elliptical pRF: what it can recover (simulation)

`tools/prf_elliptical_recovery.py` runs, for the port's 'gaussian-elliptical', the validation
Lerma-Usabiaga, Winawer & Wandell (2021, J Neurosci 41:2420) ran on the AFNI model of Silson et
al. (2018): synthetic voxels with known pRFs -- equal-area size, aspect ratio (sigmaRatio),
orientation, centre, noise (white or AR(1), given as noise SD over signal SD) -- fitted exactly as
pRF Analysis (v2) fits a voxel (pRFFit through the driver's worker pool, pRFGUI's defaults, the
prefit and the shape grid). It answers: do circular pRFs come back circular, are elliptical ones
recovered, and how far does noise inflate sigmaRatio -- by pRF size, noise level and optimizer --
on synthetic bars in 8 directions like his (`--stimulus bars8`, the default), on cardinal bars
only (`bars4`: each sweep sees only the RF's marginal along x or along y, so only those two SDs
are identified -- neither sigmaRatio nor theta: an ellipse at 45 degrees looks like a circle), or
on the stimulus of a scan of a real session (`--session`, opened **read only**: nothing is written
into it and no voxel data are read). It prints per condition sigmaRatio's median (95 % CI) and
IQR, the fractions above 1.25, 1.5 and 2 for circular truth, the bias and the orientation error
for elliptical truth, size and centre errors, r2 and the "needles" (a fitted minor SD below one
pixel); then the detectability: per size and noise level, how often an elliptical truth's fitted
sigmaRatio exceeds a cut that a circle's fit of the same condition exceeds with probability at
most 5 % -- an order statistic of the run's own circles (their largest for 20 to 39 voxels per
condition), a bound that holds whatever sigmaRatio's distribution --, with the cut's own
false-positive rate's 95 % upper bound and 95 % intervals (it needs circles and at least 20
voxels per condition). It keeps every voxel in
`validation/out/prf_elliptical_recovery_<host>_<time>.json` (git-ignored). The module docstring
says exactly what is simulated. In the venv, from the repository's folder, one command at a time:

```
cd ~/proj/mrPyTools
```

```
source .venv/bin/activate.csh
```

The default design (sizes 0.5-4 deg, sigmaRatio 1-3, noise 0-2, the three algorithms, 50 voxels
each: 9600 fits; a few minutes on 20 cores):

```
python tools/prf_elliptical_recovery.py
```

Cardinal bars only, for sigmaRatio 2 (the same voxels as the default run's 8-direction ones,
whose table it is compared with):

```
python tools/prf_elliptical_recovery.py --stimulus bars4 --ratios 2 --noise 0,0.5,1
```

His concatenation's stimulus (8 runs: wedges, rings, bars), read only:

```
python tools/prf_elliptical_recovery.py --session <7T retinotopy session> --group Concatenation --scan 1 --ratios 1,2 --noise 0,0.5,1,2 --n 20
```

A design can be run in pieces (`--start 50 --n 50` fits voxels 50-99 of the same design: with a
first run's voxels 0-49, the voxels one run with `--n 100` would fit) and the pieces joined into
one table and JSON, naming their files:

```
python tools/prf_elliptical_recovery.py --merge validation/out/FIRST.json validation/out/SECOND.json
```

`--sizes`, `--ratios`, `--theta`, `--ecc`, `--noise`, `--ar`, `--algorithms`, `--n`, `--seed`,
`--quick-prefit`, `--workers` and `--out` change the rest (`--help`).

## GLMsingle's HRF library (pRF): validation against MATLAB

pRF (v2)'s HRF option 'GLMsingle library' uses the port's transcription of GLMsingle's
`getcanonicalhrflibrary.m` (`src/mrpytools/analysis/prf/hrflibrary.py`: the 20 HRFs of its
bundled `getcanonicalhrflibrary.tsv`, each convolved with the stimulus' boxcar and resampled by
MATLAB's `interp1(..., 'pchip')`). `validation/hrflib_check.m` records what MATLAB itself
computes: GLMsingle's own `getcanonicalhrflibrary(duration, tr)` for 13 durations x 9 TRs and two
more pairs (with the intermediate values of three), `interp1(x, y, xq, 'pchip')` and `pchip.m`
on 27 designed cases that take every branch of pchip's slopes, and which `.m` and `.tsv` ran (the
`.tsv`'s SHA-256 and the library as `load` parses it). It needs GLMsingle's MATLAB code -- at
`~/proj/GLMsingle` by default; elsewhere give its folder, `hrflib_check('<GLMsingle>/matlab')` --,
puts its `utilities` folder first on the path for the run and restores the path; it needs no
session, no mrTools and no toolbox, writes nothing but `validation/reference_hrflib.mat` and
takes a few seconds. In MATLAB, one command at a time:

```matlab
addpath ~/proj/mrPyTools/validation
```

```matlab
hrflib_check
```

Then, in the venv, from the repository's folder (`--update=hrflib`, with the `=`, so that the
suite's name cannot be cut off the command):

```
python tools/reference_manifest.py --update=hrflib
```

```
python -m pytest tests/test_prf_hrflibrary_reference.py --require-reference -rs
```

The tests compare the parsed library and the query times (MATLAB's colon) exactly, every
library case to 2 (k + 3) eps (k: the boxcar's samples) and every pchip value to 8 eps of its
series' scale -- tolerances derived in the test module's docstring from the order of the
floating-point operations, which MATLAB's builtins do not publish. Until the script has run they
are proven only on synthetic references in its format (the file's self-tests).

## GLMsingle's HRF library against gaussian-hdr and the canonical HRF (simulation)

`tools/prf_hrf_recovery.py` tests the hypothesis behind pRF (v2)'s HRF option 'GLMsingle
library' -- that choosing each voxel's HRF from GLMsingle's 20 is more efficient and stable than
fitting the HRF's timelag and tau (rfType 'gaussian-hdr') -- on synthetic voxels whose pRF (a
Gaussian) and HRF are known, fitted exactly as pRF Analysis (v2) fits a voxel with the canonical
HRF, with the library and with gaussian-hdr, the same voxels for each. The true HRFs are random
library HRFs, pRFv2 gammas (gaussian-hdr's own family), SPM double gammas perturbed around the
library's parameters (in neither family) and pRFv2's default gamma, so that no method wins only
because the truth came from its own family. It prints per condition the centre's and size's
errors, r2, the failures (no fit, a centre off the stimulus, gaussian-hdr's HRF at a bound or
implausible), the HRF's recovery (the library's index; for every method the time to peak, the
kernel's correlation with the truth and the best its family could reach), the same pooled over
the sizes, the paired comparisons of the methods on the same voxels (sign tests) and the time per
voxel; it keeps every voxel in `validation/out/prf_hrf_recovery_<host>_<time>.json`
(git-ignored). Nothing is written into a session. The module docstring says exactly what is
simulated. In the venv, from the repository's folder, one command at a time:

```
cd ~/proj/mrPyTools
```

```
source .venv/bin/activate.csh
```

The default design (the four truths, sizes 0.5-4 deg, noise 0-1, levenberg-marquardt and
nelder-mead, 50 voxels each: 14,400 fits; a minute or two on 20 cores), on synthetic bars in 8
directions like his:

```
python tools/prf_hrf_recovery.py
```

His concatenation's stimulus (8 runs, 1,244 frames), read only -- several times slower per
voxel, and the library's joint prefit needs ~0.8 GB of memory and as much space in the temporary
folder:

```
python tools/prf_hrf_recovery.py --session <7T retinotopy session> --group Concatenation --scan 1 --sizes 1,2 --noise 0.5,1 --n 30
```

A design can be run in pieces (`--start 50 --n 50` fits voxels 50-99 of the same design) and the
pieces joined into one table and JSON, naming their files:

```
python tools/prf_hrf_recovery.py --merge validation/out/FIRST.json validation/out/SECOND.json
```

`--truths`, `--methods`, `--algorithms`, `--sizes`, `--noise`, `--ar`, `--ecc`,
`--gamma-timelag`, `--gamma-tau`, `--spm-jitter`, `--n`, `--seed`, `--quick-prefit`, `--workers`
and `--out` change the rest (`--help`).

## pRF model comparison: model recovery (simulation)

`tools/prf_model_comparison_sim.py` is the model-recovery simulation of notes/08 (section 5):
can his stimulus tell 'gaussian-css' from 'divNorm-neural' (both with the GLMsingle HRF library)
by 4-fold cross-validation across runs (src/mrpytools/analysis/prf/crossval.py), and how often
does cross-validation pick the wrong model, per voxel and per ROI? Synthetic voxels follow the
Gaussian, CSS or divNorm-neural fits of his own V1 voxels (tools/prf_v1_truths.py's JSON): each
voxel's true signal is that fit's scaled model time course on his concatenation (his amplitude,
his HRF from the library), its noise AR(1) with the fit's residual SD and autocorrelation,
filtered per run as concatTSeries filtered his data. Each synthetic voxel is cross-validated with
'gaussian-css', 'divNorm-neural' and the Gaussian exactly as crossval.py's folds fit a voxel
(the training prefit, the driver's worker pool, levenberg-marquardt -- which keeps divNorm's gains
and constants >= 0 --, the held-out runs predicted with the training amplitude). It prints per
truth model the cvR2 of each model, the distribution of dcvR2 = cvR2(divNorm-neural) -
cvR2(CSS), the voxel-wise calls beyond the spread of dcvR2 under the Gaussian truth (which both
models nest), the same by noise, pRF size, eccentricity, CSS exponent and divNorm-neural's
normalisation strength, the in-sample (training) difference, how often a fold's fit ended below
the nested Gaussian (local optima), the error rates of crossval.py's within-subject tests on
resampled ROIs of 50 and 100 voxels (per-run and per-fold sign flips, the corrected t test), the
same with each fold that ended below the Gaussian replaced by the Gaussian's fold fit (a two-start
fit, the optimizer assumed to stay at the Gaussian's start), the
parameter recovery (divNorm-neural's centre and surround widths, gs/dc, ac/gc, normalisation
strength; CSS's exponent and size) and the flagged held-out predictions. It keeps every
synthetic voxel in `validation/out/prf_model_comparison_sim_<host>_<time>.json` (git-ignored).
The session is read only (its file list, sizes and modification times are checked before and
after); nothing is written into it. The module docstring says exactly what is simulated.

**The nested start** (`--nested-start`, default `on` -- his setting for the comparison): every
fold's fit of CSS and of divNorm-neural also starts from the Gaussian's fit of that fold (CSS at
exponent 1, divNorm-neural at surround gain 0) and the better end is kept (pRFGUI's nestedStart,
docs/differences.md). The Gaussian is the tool's reference fit, fitted once per fold and given to
both models. The report then also says how often the nested start's end was kept, per model and
truth, and how often the kept fit is the Gaussian itself. `--nested-start off` fits every model
from its usual start only (the first run of 2026-12-04, bit for bit); `auto` does what the driver
does (on for divNorm-neural only). `--compare-with OTHER.json` (with a run or with `--merge`) puts
another run's JSON next to this one, on the synthetic voxels both hold: cvR2, dcvR2 and the calls
per truth, how each voxel's call changed, the local optima, the folds whose fit changed, the
ROI-level rates (next to the other run's nested fallback), the parameter recovery and the time
per voxel.

In the venv, from the repository's folder, one command at a time:

```
cd ~/proj/mrPyTools
```

```
source .venv/bin/activate.csh
```

First the truths: his V1 voxels fitted with the three models, the full prefit and every core (the
library's full joint prefit takes ~0.8 GB of memory and as much space in the temporary folder,
per model):

```
python tools/prf_v1_truths.py --models gaussian,gaussian-css,divNorm-neural --out validation/out/v1_truths_full.json
```

Then the simulation with those truths, the full prefit, the nested start (the default) and every
core (100 synthetic voxels per truth model; each fold's full prefit is ~0.6 GB, also written to the
temporary folder for the workers -- with the nested start the Gaussian's and both models' prefits
of a fold are held at once, ~1.7 GB; an estimate from the sandbox's per-fit times: 15-25 minutes
on 20 cores, about a third longer than without the nested start):

```
python tools/prf_model_comparison_sim.py --truths validation/out/v1_truths_full.json --full-prefit --out validation/out/prf_model_comparison_sim_full.json
```

To see what the nested start changes with the full prefit, the same without it (optional; the
first command's result is the one the comparison uses):

```
python tools/prf_model_comparison_sim.py --truths validation/out/v1_truths_full.json --full-prefit --nested-start off --out validation/out/prf_model_comparison_sim_full_off.json
```

and the two side by side (no fits; about a minute):

```
python tools/prf_model_comparison_sim.py --merge validation/out/prf_model_comparison_sim_full.json --compare-with validation/out/prf_model_comparison_sim_full_off.json --out validation/out/prf_model_comparison_sim_full_compared.json
```

A design can be run in pieces (`--start 0 --count 30` makes synthetic voxels 0-29 of the same
design; `--only-truths` restricts a piece to some truth models) and the pieces joined into one
report and JSON, naming their files (`--merge` of a merged file alone prints its report again):

```
python tools/prf_model_comparison_sim.py --merge validation/out/FIRST.json validation/out/SECOND.json
```

`--truth-models`, `--fit-models`, `--compare`, `--n`, `--seed`, `--noise-scale` (the noise SD
times this: 0.5 doubles the SNR), `--folds`, `--algorithm`, `--nested-start`, `--compare-with`,
`--workers`, `--roi-sizes`, `--roi-resamples`, `--no-roi`, `--session`, `--group` and `--scan`
change the rest (`--help`). In the Claude sandbox (4 CPUs, 3 workers, quick prefit, 2026-12-04)
the 300 synthetic voxels took 35 minutes in 18 pieces without the nested start -- per voxel, fold
and worker 4.1 s for divNorm-neural, 0.46 s for CSS, 0.24 s for the Gaussian -- and 45 minutes
in 24 pieces with it (5.3 s, 0.64 s and 0.28 s; 9.1 against 7.1 s per voxel in all); the merge
with 1000 ROIs per truth and size 40 s, with `--compare-with` 75 s.

## pRF model comparison: comparing two cross-validated analyses

`tools/prf_compare_cv.py` compares two cross-validated pRF analyses of one scan -- made with
pRFGUI's crossval box, e.g. 'gaussian-css' (saved as pRF_css) against 'divNorm-neural' (pRF_dnn),
both with hrfType 'GLMsingle library' and the same folds -- by how well each predicts the runs its
folds held out (notes/08). It opens the session read-only and writes nothing into it (`--json`
and `--map` are refused inside a session's folder). In the venv, from the repository's folder,
one command per line (SESSION stands for the session's folder):

```
python tools/prf_compare_cv.py SESSION --a pRF_css --b pRF_dnn --roi lV1 --roi rV1 --select-by pRF_gauss --threshold 0.1 --json validation/out/compare_cv.json --map validation/out/dcvR2.nii
```

```
mrpytools disp-overlay --read-only SESSION validation/out/dcvR2.nii --group Concatenation --scan 1
```

The analyses are named as File > Analysis > Load finds them in the group's folder (or in
`<group>/pRFAnal`, where pRF saves them); `--group` (default Concatenation) and `--scan` (default
1) choose the scan; `--roi` names ROIs of the session's ROIs folder (lV1 and rV1: File > ROI >
Import Freesurfer Label, then saved), their voxels taken as pRF's 'ROI:' restriction takes them;
`--select-by` a third cross-validated analysis -- e.g. the Gaussian, which both models nest --
whose cvR2 >= `--threshold` chooses the voxels, independently of the two models compared (without
it every voxel both fitted is used, with a warning). Several subjects: `--session` once per
subject (or `--sessions` with a JSON list of {"session", "group", "scan", "a", "b", "selectBy",
"label"}); `--map` then names a folder, one map per subject. The tool refuses analyses that are
not cross-validated or that differ in anything but the model (hrfType, stimulus grid, nested
start, fold plan: analysis/prf/signature.py), and leaves out voxels with a failed fold or a
flagged held-out prediction in either, counted per model.

The report gives per subject and ROI the voxels kept, the mean cvR2 and cvr of each model, the
mean and median of dcvR2 = cvR2(A) - cvR2(B) and the share of voxels with dcvR2 > 0, per held-out
run the ROI's mean dR2w (their mean is the mean dcvR2), per stimulus type the difference, the
sign-flip tests over runs and over folds and the corrected resampled t over the folds; with
several subjects, per ROI the one-sample t test and the exact Wilcoxon signed-rank test of the
subjects' mean dcvR2. `--json` holds every number, per voxel too; `--map` is the dcvR2 of every
voxel both analyses fitted, a NIfTI file in the scan's space. Caveats (the report says each
once): the within-subject tests are not calibrated -- a fold's held-out runs share its fit and
the training sets overlap, so the per-run sign flips are anti-conservative and their nominal p is
not a p value to report, the per-fold flips cannot go below 2/2^k (0.125 with 4 folds), the
corrected t is a heuristic --, and the across-subject tests are the primary inference. A positive
dcvR2 is no voxel-wise call beyond the null spread (that needs the simulation's null), and one of
two models that both nest the Gaussian predicting better is no evidence for its nonlinearity:
compare each with the Gaussian too.

## pRF model comparison: three cross-validated analyses in one run

`tools/prf_cv_trio.py` makes the three analyses that comparison needs and runs it, unattended: on
the voxels of an ROI whose value in an earlier analysis' overlay is at least a threshold (e.g. r2
>= 0.1 in an ordinary Gaussian fit) it fits, one after the other, cross-validated analyses with
'gaussian', 'gaussian-css' and 'divNorm-neural' -- by default levenberg-marquardt, hrfType
'GLMsingle library', the full prefit, 4 folds plus the fit of all runs, nestedStart 'on' for CSS
and divNorm-neural --, saves them as `pRFcv_gauss`, `pRFcv_css` and `pRFcv_dnn`, then runs
`tools/prf_compare_cv.py` on CSS against divNorm-neural, the voxels selected by the Gaussian's
cvR2. In the venv, from the repository's folder, one command per line (SESSION stands for the
session's folder, ROI for an ROI of it, ANALYSIS for the analysis whose overlay selects the
voxels). First the dry run, which opens the session read-only, fits nothing and checks
everything -- the voxels, that pRF's restriction to the new ROI gives exactly them, each
analysis' settings, folds and memory:

```
python tools/prf_cv_trio.py SESSION --roi ROI --select-by ANALYSIS --dry-run
```

then the run itself:

```
python tools/prf_cv_trio.py SESSION --roi ROI --select-by ANALYSIS
```

Into the session it writes only the new ROI (`ROIs/<ROI>_r2ge0p1.mat` by default, the selected
voxels in the scan's grid) and the three analyses; the window may stay open (File > ROI > Load and
File > Analysis > Load show them). Everything it says goes to the terminal and, with timestamps,
to `prf_cv_trio.log` in its output folder (default `validation/out/prf_cv_trio_<date>_<time>/`,
never inside the session), with the comparison's report, JSON and dcvR2 map and a `summary.json`.
Every few minutes (`--progress-every`) the log says how far the running fit is and about how long
it has left; macOS is kept awake while it runs (`caffeinate`); nothing waits for an answer (a
question the code would ask is answered with its default, and the log says so). Run again, it
skips the analyses already saved with these settings and reuses the ROI; any other file of those
names stops it before anything is written (`--prefix`, `--roi-name`). Ctrl-C stops it: the fit
running then is not saved, those saved before stay. `--help` lists the options (`--threshold`,
`--overlay`, `--folds`, `--no-full-fit`, `--algorithm`, `--hrf-type`, `--quick-prefit`,
`--workers`, `--no-compare`, ...). Tested by tests/test_prf_cv_trio_tool.py.
