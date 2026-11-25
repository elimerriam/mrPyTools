# HANDOFF — status for the next working session

Read this first when resuming (on any machine, in a new Claude session). Then, as needed:
PLAN.md (scope and phases), notes/06_gui_plan.md (GUI decisions and Phase 3 milestones),
notes/05_phase1_design.md (conventions for view_get/view_set code), docs/differences.md
(deliberate deviations from MATLAB), notes/01–04 (specs extracted from the MATLAB source),
docs/gui_mockup.html (interactive replica of the MATLAB window).

Last updated: 2026-11-24, end of the seventh working session, which ran overnight while the user
slept: restructuring steps 1 (mlab) and 5 (caches) done; MATLAB rounding where the port used
Python's; the .off surface import run and committed; a direct FreeSurfer import written. All of it
was implemented by Fable sub-agents and reviewed, tested and committed by the main (Opus) session.
Earlier that session (2026-11-23): glmContrastPlot ROI standard error fixed; independent design
reviews by Fable and Opus -> notes/07_design_review.md; statistics audit of mrTools with five
MATLAB data errors and one port bug fixed. The sixth session (2026-11-22) did the event-related
analysis, eventRelatedPlot, the canonical-HRF GLM, glmContrastPlot and the .off import draft.

## Where things stand

| phase | status |
|---|---|
| 0 — MAT/NIfTI I/O, session files, transforms | **done**, validated against MATLAB (phase0_check) |
| 1 — view model, all of viewGet/viewSet, loadAnat, mrLastView restore/save, mrInit | **done**, validated against MATLAB (phase1_check: every probe matches) |
| 2 — numpy reference renderer (refreshMLRDisplay without graphics) | **done**, validated against MATLAB (phase2_check: 14 renders, 0 pixels beyond tolerance) — **re-run 2026-11-22 after the display caching: still 0 pixels** |
| 3 — PySide6 + vispy GUI | **in progress**: 3.1 (window shell) done and checked on the Mac; 3.2: interrogators done and checked on the Mac; multi/3D layout written, not yet run |
| 4 — ROIs (create/draw/edit/combine/restrict/undo/save/load) | **written**, Qt-free parts tested; GUI + MATLAB comparison (phase4_check) still to run |
| 5 — flats/surfaces | display, interaction (flat contiguous ROIs, gyrus/sulcus boundary, surface picking/readout/interrogators, surface polygon ROIs) done and validated; viewer windows not started |
| 3.4 dialogs and menus | done and validated (Edit/File/View menus, Preferences, Info, ParamsDialog) |
| 6 — corAnal compute | **written** (driver, dialog, menus); acceptance test vs the stored corAnal.mat still to run |
| 6b — event related (deconvolution) | **done and validated against MATLAB** (2026-11-22, see below) |
| 6c — eventRelatedPlot interrogator, canonical-HRF GLM (eventRelatedGlm) | **done and validated against MATLAB** (2026-11-22, glm_check run on R2025b) |
| 6d — glmContrastPlot interrogator | **done and tested**; ROI standard error fixed 2026-11-23 |
| audit — statistics across mrTools (2026-11-23) | **done**: fixes in docs/differences.md "Fixed on purpose"; unported findings in its last section |
| design review (2026-11-23) | **done**: notes/07_design_review.md |
| restructuring (notes/07, end) | steps 1 (mlab, b04babf), 5 (caches, 3e3c074), 2 (UI interface, logging, tracebacks, fc095a2; GUI-tested and pushed) 3 (analysis registry, 7bf60e1) and 4 (background compute with Cancel, d9467a1) done and GUI-tested: **the restructuring is complete** |
| 8 — surface import (.off, then FreeSurfer direct) | **done and validated on real data** (f342677): the .off import reproduces s0017b's stored MATLAB base; the direct FreeSurfer import (with mri_convert in Python) reproduces CBPatient4_7T's MATLAB-written .off, curvature and volume. MATLAB's FreeSurfer surface offset ((1/d − 1) voxels; 0.3 mm per axis at 0.7 mm) is **corrected by default** at import, with a MATLAB switch and a fix-surface-offset tool (b3f30b3). In the GUI since ee0cb38: File > Base anatomy > Import surface (mrSurfViewer's choices, no 3-D preview) and Import FreeSurfer subject... (GUI-tested by the user: surfRelax import works). Flats since d011ff1: File > Base anatomy > Import flat (importFlatOFF) and the makeFlat interrogator (mrFlatMesh), reproducing all 20 MATLAB-made patches -- **GUI run pending** |
| 7 polish | not started (PLAN.md §4) |

Test suite: 839 tests (`python -m pytest`): 812 pass and 27 skip in the sandbox as of commit
953166b with both example sessions, the phase1/phase2/GLM reference files and the local FreeSurfer
copies connected (the skips are the phase0/4/5/motion references and Qt). On the Mac also
`pytest -m gui tests/test_gui.py` -- **not run since 81e589f**, which touched gui/imageview.py,
and steps 1/5 changed core code the GUI uses. Tests run with MATLAB's default preferences (autouse
fixture, not your ~/.mrDefaults.mat) and in strict mode (MRPY_STRICT_ARRAYS=1, set by
tests/conftest.py: arrays stored in the view are read-only, so in-place edits raise; off in the
app). The full suite takes ~190 s and every shell command (sub-agents' and the main session's) is
cut off at ~180 s, so run it in parts, one command each: tests/test_[a-f]*.py, test_[g-m]*.py,
test_[n-z]*.py.

## Next steps, in order

### Working tree state at the end of the 2026-11-24 session

Clean: everything is committed and tested (last commit 953166b, or the HANDOFF commit after it).
The user pushes from the Mac (`git push`). Local FreeSurfer copies are in ~/dataLocal/freesurfer
(s0017b, CBPatient4_7T; s0108cm/surfRelax is a symlink into Box -- leave it alone); connect that
folder for the real-data tests, with MRPY_TEST_SURFRELAX=<mnt>/freesurfer/s0017b/surfRelax and
MRPY_TEST_FREESURFER=<mnt>/freesurfer/CBPatient4_7T (on the Mac the defaults find them).

### Done: MATLAB's FreeSurfer surface offset (confirmed and fixed 2026-11-24, b3f30b3)

MATLAB's chain (mlrImportFreeSurfer's freeSurfer2off, then importSurfaceOFF's world2array) puts
FreeSurfer surfaces (1/d − 1) voxels off the anatomy along +x, +y, +z: 0.43 voxel = 0.3 mm per
axis (0.52 mm in all) for the 0.7 mm CBPatient4_7T, nothing at 1 mm. Confirmed by the arithmetic
in the MATLAB source, by MATLAB's own files, and in the image (validation/surface_offset_check.py).
The user chose: correct by default, keep a switch, provide a tool. So import_surface_off corrects
surfaces found in a FreeSurfer subject's surfRelax (`fix_freesurfer_offset=False` reproduces
MATLAB), and `mrpytools fix-surface-offset Anatomy/<name>.mat` writes a corrected copy of a
MATLAB-made base. Not yet checked on a real sub-millimetre *flat* base. Every MATLAB-made surface
base of a sub-millimetre FreeSurfer subject (and analyses that sampled depths through it) still
carries the offset; worth telling the mrTools maintainers.

### First: the GUI check of makeFlat's new flattening methods (953166b)

makeFlat's second dialog now has a flattenMethod popup -- mrFlatMesh (default, MATLAB's), conformal
(least-squares conformal map: angles kept), distance-preserving (geodesic neighbour distances kept,
mris_flatten's objective, native; no fold-overs) -- and a baseValues popup with area and angle
distortion maps besides curvature/thickness (also in Import flat). New methods write
<name>_conformal.off / _distance.off beside MATLAB's; the status bar and the log show a one-line
distortion summary for every flat; flats are oriented like mrFlatMesh's. On the Mac, in the venv:
`python -m pytest -m gui tests/test_gui.py -rs`, then make the same patch with each method and
compare (distortion maps as the base image). Distance-preserving takes ~5 s for a 45 mm patch of
s0017b, ~50 s for a 75 mm patch of the 0.7 mm CBPatient4_7T; the readout adds 1-11 s to plain
mrFlatMesh flats. Measured distortion (median |areal|, angular, metric) on s0017b L 77_44_114 R45:
mrFlatMesh .54 / .50 / 22%, conformal .80 / .07 / 26%, distance-preserving .11 / .30 / 7.2%
(the full table is in docs/differences.md). Not done: FreeSurfer's mris_flatten as a fourth method
(FreeSurfer is installed on the owner's Mac; one registration in flatmesh/methods.py: write the
patch as a FreeSurfer .patch.3d, run `mris_flatten -distances 7 12` in the compute stage, killed on
Cancel, read the flat back).

The flat maps themselves (d011ff1, blur default 1514ed8) were GUI-tested: "works great".

### Earlier on 2026-11-24: the GUI tests had been skipped

The first run that day printed "1 skipped, 20 warnings": the module skipped (no PySide6/vispy/
pytest-qt in that Python -- the venv was not active). Run them as `source .venv/bin/activate.csh;
rehash; python -m pytest -m gui tests/test_gui.py -rs`. Re-run inside the venv, they passed (the
user's report, before step 2). The GUI tests run in strict mode, so a "read-only" error points at
GUI code that modifies a stored array in place.

### Then: restructuring steps 2-4 (notes/07)

UI-services interface + logging/tracebacks, then the AnalysisType registry, then background compute
with Cancel. All touch gui/, which cannot run in the sandbox: do them one at a time (or on a branch)
with `pytest -m gui tests/test_gui.py` and a manual GUI check on the Mac after each.

### Done on 2026-11-23 (was "first job" and "second job")

- glmContrastPlot's ROI error bars now divide by sqrt(roin), not sqrt(every ROI voxel); "Fixed on
  purpose" in docs/differences.md, which also notes that 0967456's message was wrong.
- The audit (a Fable sub-agent, every finding checked against the source): corAnalPlot's ROI
  error bars were ~4x too large on real data (raw-intensity spread); averageTSeries counted NaN
  scans in n; timeSeriesStatsPlot's ROI stats included junk frames; getGlmContrast's dof ignored the
  null-space columns; setRangeToMaxAroundZero used overlay 1's values; and the mrInit microsecond
  divisor (10e6). All fixed on purpose. Port bug found on the way: gethdr ignored d.hrf, so GLM
  "Scaled HRF" and ROI panels showed raw betas -- fixed. Unported findings (GLM_v2 glmPlot,
  coherenceToP, ...) are listed at the end of docs/differences.md for whoever ports them.
- From the design reviews: Merge refuses an unported merge function (it silently dropped scans);
  the GUI's surface-geometry key holds its arrays (stale-mesh risk); tests isolated from
  ~/.mrDefaults.mat.
- Correction to the 2026-11-20 notes below: corAnalPlot's MATLAB error bars are *not* "the
  across-voxel std of the percent series" -- they are the std of the raw intensities over the
  ROI's grand mean, which is why they were wrong.

### The surface import itself

`src/mrpytools/io/surface.py` (importSurfaceOFF, loadSurfOFF, loadVFF; the 2026-11-22 draft) was
run for the first time on 2026-11-24 and its synthetic tests pass (the only failure was the test's
own VFF writer). `src/mrpytools/io/freesurfer.py` (mlrImportFreeSurfer with mri_convert replaced
by Python) is new and also tested only synthetically. Neither has met real data yet.

Why the real data have to be local copies: the FreeSurfer surfaces live on an NFS mount
(`/System/Volumes/Data/misc/data58/merriamep/data/freesurfer/...`). Connecting that directory
to the sandbox and then listing it hung the virtiofs share permanently — every later shell
command failed with "the VM's host file share is not responding", and only a session/VM restart
clears it. **Copy the surfRelax directory to local disk first** (the user was doing this when the
session ended) and connect *that*, rather than mounting the NFS path. `~/dataLocal` is already a
local copy of the session data for the same reason. On the Mac (tcsh), copying only what the
tests and the direct import need:

```
mkdir -p ~/dataLocal/freesurfer/s0017b ~/dataLocal/freesurfer/CBPatient4_7T/mri
set FS = /System/Volumes/Data/misc/data58/merriamep/data/freesurfer
rsync -a $FS/s0017b/surfRelax ~/dataLocal/freesurfer/s0017b/
rsync -a $FS/CBPatient4_7T/surf $FS/CBPatient4_7T/surfRelax ~/dataLocal/freesurfer/CBPatient4_7T/
rsync -a $FS/CBPatient4_7T/mri/T1.mgz ~/dataLocal/freesurfer/CBPatient4_7T/mri/
```

tests/test_surface_import.py now looks in `~/dataLocal/freesurfer/s0017b/surfRelax` by default
(the NFS candidate was removed so a test run never touches the mount).

1. `pytest tests/test_surface_import.py` with `MRPY_TEST_SURFRELAX` pointing at a **local** copy
   of s0017b/surfRelax. The test that matters is `test_import_matches_the_stored_base`: the
   session's `Anatomy/0017b_left_WM.mat` was written by MATLAB's importSurfaceOFF from exactly
   those .off files (it even records the non-default choice of the inflated surface as
   outerSurface and the pial as outerCoords), so re-importing must reproduce its coordMap. That
   is the same trick that validated the event-related port against a stored erAnal.
2. Then the direct FreeSurfer import (task not started): read `surf/lh.{smoothwm,pial,inflated}`
   and `surf/lh.curv` with freesurfer_read_surf / freesurfer_read_curv / freesurfer_fread3, apply
   freeSurfer2off's shift (`vtcs - 1 + pixelSize.*volumeSize/2`, volumeSize default
   [176 256 256]), and read `mri/T1.mgz` (gzipped MGH) reproducing mri_convert's
   `--out_orientation RAS --cropsize 176 256 256`. The user asked for the mgz conversion to be
   done in Python so no FreeSurfer binaries are needed. A complete subject with *both* the
   FreeSurfer originals and the .off files mlrImportFreeSurfer produced from them is at
   `.../freesurfer/CBPatient4_7T` (surf/, mri/, surfRelax/) — so the direct reader can be checked
   against the .off files MATLAB actually wrote, vertex for vertex.

## Previously the next step: try both analyses in the GUI

The GLM is validated — `validation/reference_glm.mat` was produced on R2025b (2026-11-22) and
`pytest tests/test_glm_reference.py` passes (5 tests). Measured agreement with MATLAB, in
double precision throughout: hrf 4.7e-16, hrf with derivative 2.4e-13, design matrix 9.4e-16,
ehdr 2.8e-14, ehdrste 5.8e-15, r2 1.7e-14, and the same for the contrast quantities — all
absolute, i.e. accumulation order and nothing else. stimvol and the condition names are
identical. (The deconvolution comparison is bit-identical rather than merely this close only
because MATLAB stores *its* result as single precision, which hides the last bits.)

1. **GUI**, on a **copy** of the 7T session (both analyses write into it):
   Analysis > Event Related Analysis, then Analysis > GLM Analysis. For the event-related one
   type `location_x_orientation` as the variable; for the GLM the same, and note its scan dialog
   asks for a segment *range* (segmentBegin/segmentEnd, defaulting to 1 and 13 for this task) —
   set segmentEnd to 1 for an impulse design.
   With an event-related analysis loaded, turn on Plots > Interrogate Overlay and click a voxel:
   the eventRelatedPlot window should show the time series with the stimulus times, the estimated
   responses with error bars, and the ROI mean if you click inside an ROI.
2. Still not ported: `glmContrastPlot` (the GLM's interrogator — the r2 overlay names it, so
   interrogating a GLM analysis will fail until it exists), GLM_v2's `newGlmAnalysis` with its
   resampling/FWE/TFCE machinery, and `getr2timecourse` (the "Compute error bars" button).
3. MATLAB check still worth doing: load a **Python-written** erAnal.mat or glmAnal.mat in
   mrLoadRet (File > Analysis > Load) and confirm it displays.

## What was done: eventRelatedPlot and the GLM (sixth session, later)

- `plot/interrogators.py`: `event_related_plot` (eventRelatedPlot.m) returning a FigureSpec with
  MATLAB's three subplots — the voxel time series with a coloured line per stimulus onset, the
  estimated responses with standard errors, and the ROI mean over voxels passing the r2 cutoff.
  `Trace` gained `symbol` and `label`, `Panel` gained `legend`, and `gui/graphwindow.py` draws
  both (MATLAB marker characters map to pyqtgraph symbols). `getcolor`/`getsymbol` ported from
  jgMatlab so condition 1 is black with a circle, as in MATLAB.
- `analysis/glm.py`: `gampdf` (so no scipy is needed), `hrf_diff_gamma`, `make_glm`,
  `get_glm_contrast`, `null_space`, the `event_related_glm` driver and `event_related_glm_gui`.
  Contrasts produce a `glmcAnal` with one beta-weight overlay each; `'All'` gives the identity,
  a useful self-check since it makes getGlmContrast reduce to getr2 exactly.
- Checked on the 7T session: 56 s for the whole volume, sensible r2 (max 0.36 against the
  deconvolution's 0.45 — expected with 4 parameters instead of 68), and the segment-range design
  path exercised on real data.
- Reviewed against the MATLAB source by an independent sub-agent; the real findings are fixed
  (the beta overlays were inheriting r2's `colormapType`; the GLM's scan dialog asked for
  `segmentNum` where MATLAB asks for `segmentBegin`/`segmentEnd`, which changes the design matrix;
  the returned `d` was mutating the already-saved analysis; `downsample(s,1)` shortcut MATLAB's
  cumsum/diff round trip, which costs bit-exactness; `num2str` of a contrast row needs MATLAB's
  fixed-width padding because the result becomes an overlay name). The divergences kept on
  purpose are in the last table of docs/differences.md.

## What was done: event related analysis (sixth session)

Validated end to end against a **second example session** — a 7T orientation experiment,
10 runs of 168 frames concatenated to 1680 (120x120x52, TR 1.5), living at
`~/dataLocal/CB_data/CBPatient4_7T_20240228_scan3/CBPatient4_20240228_scan3`. It already carries
a MATLAB `eventRelated` analysis in `Concatenation/erAnal/erAnal.mat`, which makes it a complete
reference (stimvols, design matrix *and* per-voxel estimates), so no new MATLAB script was needed.

- `analysis/eventrelated.py`: `stimconv`, `make_scm`, `get_r2`, `load_scan`,
  `get_num_slices_at_a_time`, `gethdr`, the `event_related` driver (slice-blocked, installs the
  analysis + the r2 overlay and saves `<group>/erAnal/<name>.mat`), and the parameter dialogs
  `event_related_gui` / `event_related_scan_params` (eventRelatedGUI + getEventRelatedVarname).
- `analysis/stimvol.py`: `get_stimvol` plus the mgl functions it needs —
  `get_task_parameters`, `get_stimvol_from_varname`, `get_var_from_parameters`,
  `get_task_varnames`. Handles `_x_` crosses, comma lists, `_all_`, `var=[...]` conditions,
  junk frames and run offsets.
- viewGet `stimfile` / `stimfilename` implemented (they were "not ported" stubs).
- `mlr.eventrelated_dialog` hook; Analysis > Event Related Analysis wired in `gui/mainwindow.py`,
  and View/Modify Params & Recompute now accepts erAnal as well as corAnal.
- **Agreement with MATLAB** (tests/test_eventrelated.py, and a full end-to-end run of the driver):
  stim volumes and condition names identical; design matrix (with the concatenation hipass
  filter applied) to 7e-16; **r2 bit-identical over all 686,974 non-NaN voxels**; ehdr/ehdrste
  within one ulp of float32 (3e-8). 80 s and 2 GB for the whole 52-slice volume.

### Next steps for the event-related work

1. On the Mac: open that session and run Analysis > Event Related Analysis on a **copy**
   (it writes `Concatenation/erAnal/erAnal.mat`). Variable to type in the per-scan dialog:
   `location_x_orientation`, hdrlen 25, applyFiltering on — that reproduces the stored analysis.
2. Not ported yet: `eventRelatedGlm` contrasts beyond what analysis/glm.py covers,
   GLM_v2's `newGlmAnalysis`, and `glmContrastPlot`.
3. MATLAB check still worth doing: load a **Python-written** erAnal.mat in mrLoadRet
   (File > Analysis > Load) and confirm it displays and interrogates.
4. The port was reviewed module-by-module against the MATLAB source by an independent sub-agent
   (2026-11-22). Real bugs it found are fixed (checkEventRelatedParams was missing, so recomputing
   from a saved analysis' params would have crashed; num2str precision for non-integers >= 100,
   which matters because conditions are matched across runs by name; several IndexErrors where
   MATLAB limps on). The divergences deliberately kept are in the last table of docs/differences.md.

## Next step: try corAnal (Phase 6) on the Mac and run the acceptance test

The dialogs and menus (3.4) and their GUI tests were validated by the user. Phase 6 was written next: `analysis/coranal.py`
(`cor_anal`: dialog -> reconcile -> compute slice by slice -> merge with the old analysis -> install analysis + co/amp/ph overlays ->
save `<group>/corAnal/corAnal.mat`), `gui/coranaldialog.py` (per-scan table), Analysis > Correlation Analysis and
Analysis > View/Modify Params & Recompute (corAnal only). Qt-free parts tested on synthetic data (360 tests).
On the Mac:

1. **Acceptance test:** `pytest tests/test_coranal.py -s` -- `test_recompute_reproduces_the_stored_coranal` recomputes each
   Retinotopy scan with the stored parameters and compares with the stored co/amp/ph (tolerances 1e-6 / 1e-9; prints the max
   differences). It needs `Retinotopy/TSeries` in your session copy (skips otherwise) and takes a while.
2. `pytest -m gui tests/test_gui.py` (new `test_correlation_analysis_menu_and_dialog`).
3. GUI: Analysis > Correlation Analysis on a COPY of the session (it saves corAnal.mat; set the overwrite preference or answer the
   Merge/Rename/Overwrite question). Check the maps against the MATLAB ones (File > Analysis > Load the stored corAnal first).
4. MATLAB: load a Python-written `corAnal.mat` in mrLoadRet (File > Analysis > Load) -- not tested yet.

Not done: Plots > Mean Time Series / Mean Fourier Amp (ROI means), File > Import/Export, Edit > Scan items,
Select Plugins, Combine/Transform Overlays, Flat/Surface/3D viewer windows, the `eventRelatedPlot`
interrogator, GLM (eventRelatedGlm / GLM_v2's newGlmAnalysis) and contrasts.
3.3 (GPU renderer) only if browsing feels slow; Phase 7 polish.

## What was done: display performance (fifth session)
The display felt laggy for surface rotate/tilt and clip dragging. `validation/perf_check.py <session> --gui`
times refreshMLRDisplay per stage (run it before and after any change here). Measuring first was essential --
the first two things I assumed were slow (overlay resampling, GPU upload) were 2% and ~0% of the time.
Fixed, all by removing repeated work, with the render pipeline left bit-exact (see the table at the end of
docs/differences.md): vectorised `_ismember_loc`; memoised cortical-depth coords, surface vertices,
corAnalInterp's amp*exp(i*phase) field, mrImRotate's sample grid, `get_roi_base_coords` and `compute_base`;
surface rotate/tilt are camera-only; surface repaints no longer re-upload the mesh.
refreshMLRDisplay (warm caches, i.e. the repeated-redraw case): flat 845->94 ms, surface 542->96 ms,
volume 361->15 ms; win.refresh() of a surface ~656->168 ms; rotate 37 ms. A first draw still pays full price.
**VERIFIED 2026-11-22**: `tests/test_phase2_reference.py::test_renders_match_matlab` was run on the work Mac
(where validation/reference_phase2.mat exists) and passes — the caching is pixel-for-pixel identical to MATLAB.
Still to run on the Mac: `pytest -m gui tests/test_gui.py` (analysis menu, camera-only rotate, surface repaint
without re-upload).

## What was done: Average / Concatenate / Time Series Statistics / Motion Compensation (fourth session)
Qt-free cores with tests (synthetic multi-scan sessions via tests/_session_factory.py): `analysis/average.py`,
`concat.py`, `tsstats.py` (+ interrogator `timeSeriesStatsPlot`), `analysis/registration.py` (warpAffine3,
estMotion3/Iter3/Interp3, warpAffineInterp3, estFilIntGrad, robustMest, sqrtm), `analysis/motioncomp.py`
(motionComp, within scan, between scans, sliceTimeCorrect, params + dialog), `io/tseries.py`
(`save_new_tseries`, `append_tseries`). Analysis menu wired (`MainWindow._analysis_command`; motion compensation is
a submenu). Differences are listed at the end of docs/differences.md.
Validated 2026-11-21 (estimators + preprocessing match MATLAB to ~1e-13). To re-validate: run `motion_check` in MATLAB (validation/motion_check.m; mrTools on the path), then
`pytest tests/test_motion_reference.py -s`; GUI: `pytest -m gui tests/test_gui.py -k analysis_menu`; try the
analyses on ~/data/s001720171026 (needs the other tSeries files copied off Box). Not ported: cubic/spline warps,
projectOutMeanVector, crop-region picking with the mouse.

## What was done: corAnal (Phase 6, third session)

- `analysis/coranal.py` as above; `core/mlr.py` hooks `mlr.coranal_dialog` and `mlr.progress` (Qt versions in `gui/dialogs.py`).
- The voxel maths (`compute_coranal`, `percent_tseries`, `remove_baseline`) and reconcile/merge (with the trigonometricFunction merge fix) were
  already in place from Phases 0-4; `io/tseries.load_tseries` reads one slice at a time.

## What was done: dialogs and menus (3.4, third session)

- `core/paramsinfo.py` (parser for mrTools paramsInfo lists) + `gui/paramsdialog.py` (Qt) + `mlr.params_dialog` hook
  (modal -> values; with callbacks -> modeless live dialog). `mlr.ask` parameter dialogs use the same class.
- `edit/`: `overlay.py` (Edit Overlay), `objects.py` (Edit Base/Analysis/Group/Session, New Analysis/Group, copy/paste, remove many/all),
  `info.py` (Info dialogs, transforms), `prefs.py` (mrEditPrefs), `filesave.py` (save analysis incl. Merge/Rename/Overwrite,
  overlay, base; load overlays). `core/colormaps.py`: MATLAB + mrTools colormaps.
- Menu wiring in `gui/mainwindow.py`; View > Arrow Keys (opt-in). Deviations in docs/differences.md.

## What was done: multi-axis display (third session, after the interrogators)

- `gui/multiaxis.py` (Qt-free, 12 tests in tests/test_multiaxis.py): 2-D panels are `rot90(img, 1)`
  (screen right = image row, up = column; same as single axis at rotate 90) with aspect from the in-plane voxel
  sizes; ROI segments mapped to the rotated pixel frame; mouse -> base voxel exactly as mlrGetMouseCoords
  (axis 1: y=row, z=col; axis 2: x=row, z=col; axis 3: x=row, y=col; third coordinate = curCoords);
  3-D planes as 4x4 matrices into the world frame X=-vox2*dim2 (XDir reverse), Y=vox1*dim1, Z=vox3*dim3;
  `view_angles` = setMLRViewAngle.
- `gui/logic.py`: `multi_axis_mode`, `multi_mouse_coords`, `on_multi_click` (sets curCoords + curSlice, only in
  mode 1 as MATLAB), `coords_from_base` (shared with the single-axis readout), `interrogate_coords`.
- `gui/multiview.py` (vispy 2x2 grid / 3-D only) embedded in `ImageView` through a stacked layout;
  `mainwindow._draw_multi`, hover readout and click handling for the panels (the interrogator also fires).
- Not done: surfaces with multiDisplay drawn into the 3-D panel (Phase 5), surface/slice contours,
  colorbar is the axial part's (as MATLAB).

## What was done in the 2026-11-20 evening session (interrogators)

- Qt-free core (all tested in tests/test_interrogators.py, synthetic session; independent review
  against the MATLAB source found only an x-tick endpoint issue, fixed):
  `analysis/signalproc.py` (removeBaseline, percentTSeries, computeCoranal), `io/tseries.py`
  (loadTSeries, loadROITSeries for one ROI + scan), `core/roi_coords.py` (getROICoordinates),
  viewGet `concatInfo` (was a "not ported" stub), `plot/interrogators.py`: `cor_anal_plot` and
  `time_course_plot` return a `FigureSpec` (panels, traces, titles, ticks) instead of drawing;
  `run_interrogator` = mrInterrogator mouseDownHandler (finds the visible ROIs under the click).
- GUI: `gui/graphwindow.py` draws a FigureSpec with pyqtgraph; `gui/mainwindow.py`: click ->
  `logic.interrogate_click` -> graph window (Shift = ignore ROIs); interrogator popup/field wired as
  in mrInterrogator (unknown names revert; `view_set 'interrogator'`; follows overlay changes through
  `mlr.update_interrogator`); Window > New Graph Window; 'graphWindow' preference Replace/Make new.
- MATLAB behaviours kept: ROI plot's error bars are the across-voxel std of the percent series;
  nFrames not divisible by ncycles -> no plot; ncycles 0 -> warning only. Deliberate differences:
  corAnalPlot with 1 cycle gives zero single-cycle error bars (MATLAB's errorbar would fail);
  ROI is found by its number in the view, not re-added to a copy of the view.
- Sandbox test recipe (no scipy/pytest there): copy `_pytest pytest pluggy iniconfig packaging pygments py.py`
  from the Mac venv's site-packages into /tmp/pp, add tiny `tomli.py` / `exceptiongroup.py` shims
  (Python 3.10), write /tmp/pytest.ini with the two markers, then
  `PYTHONPATH=/tmp/pp:src python3 -m pytest -c /tmp/pytest.ini --rootdir=. -q -p no:cacheprovider tests`.

## What was done in the 2026-11-20 session

- Phase 1 finished: `io/mlrimage.py` + `io/anat.py` (loadAnat; the 4-D mean is computed slice by
  slice to bound memory), `core/lastview.py` (mrOpenWindow restore, mlrLoadLastView, mrSaveView;
  `mr_open_window(figure=...)`), `core/mrinit.py` (mrInit function form, makeEmptyMLRDir,
  mrReadme, fixFramePeriods), `validation/phase1_check.m` + shared step/probe files.
- Phase 2: `src/mrpytools/render/` (imgproc, base, overlay, display, rois) and
  `validation/phase2_check.m`. MATLAB behaviours measured with the script's "primitives": nearest
  ties round up; linear interpolation ignores zero-weight corners.
- Phase 3 planned with the user (notes/06, docs/gui_mockup.html) and milestone 3.1 built:
  `src/mrpytools/gui/` — logic.py (no Qt: widget state = mlrGuiSet, on_* = mrLoadRetGUI/GLM_v2
  callbacks, mouse coordinates; tested in tests/test_gui_logic.py), widgets.py, imageview.py
  (vispy), colorbar.py, dialogs.py (mlr.ask/warn → Qt), mainwindow.py, app.py.
- Every new module was reviewed by an independent sub-agent against the MATLAB source (or, for
  Qt, against the user's installed PySide6/vispy sources); findings fixed or documented.

## Decisions agreed with the user (don't re-ask)

- Python + PySide6 desktop app; vispy for 2-D slices and surfaces (no PyVista).
- Read **and write** mrTools session directories so MATLAB keeps working on them.
- v1 scope: session model + mrInit, volume viewer, flats (display only) and surfaces, ROIs,
  **corAnal only** (no GLM / eventRelated / pRF / motionComp / mrAlign).
- GUI = mrLoadRet **as modified by GLM_v2**: same controls and rows, laid out with Qt layouts (not
  MATLAB's normalized positions); native macOS look; **coordinate readout always visible**
  (clicks run the interrogator only when Interrogate Overlay is on); menus P0+P1 first, plus
  Flat/Surface/3D viewers moved up to Phase 5.
- Shortcuts: mrLoadRet's Ctrl+key as Cmd+key, except Cmd-Q = Quit (Contiguous Voxels =
  Cmd-Option-Q; Cmd-Shift-Q is macOS Log Out) and Cmd-W = Close Window (Subtract Polygon =
  Cmd-Shift-W); configurable later in Preferences.
- Scripting API: `view_get(v,'curScan')` with MATLAB names and 1-based numbers, snake_case aliases.
- MATLAB bug policy: fix crashes/data errors (alpha-overlay setRangeToMax, setRangeToMaxAcross-
  Slices indexing, corAnal merge dropping trigonometricFunction, viewGet mkdir side effects,
  mrReadme's exist() on the path, ...); keep visible quirks (first overlay's alpha for all, no ROI
  highlight with several ROIs selected, current-qform transform quirk, ...). All in
  docs/differences.md.
- Import name `mrpytools`; repo github.com/elimerriam/mrPyTools (`~/proj/mrPyTools`).

## Facts about the user's setup worth knowing

- MATLAB **R2025b**; tcsh; NIH vision lab. Prefers concise answers with exact commands to run.
- `~/.mrDefaults.mat` on the work Mac sets e.g. magnet 'GE Discovery MR750', coil 'Nova Medical
  32-channel', pulseSequence 'epi', **selectedROIColor 'black'** (so the selected ROI is drawn
  black — correct). MATLAB's selectedPlugins = Default, GLM_v2, mlrAnatomy, pRF, pRFNext, gru,
  pRFv2 (mlrAnatomy adds a docked panel; consider later).
- GUI code cannot run in the Claude sandbox; the user runs it and sends screenshots. On the Mac
  the vispy canvas did not deliver hover moves — the readout uses Qt hover events (imageview.py).

## Setting up another machine (e.g. home)

1. Code: `git clone https://github.com/elimerriam/mrPyTools.git ~/proj/mrPyTools` (or `git pull`).
2. Python env (tcsh):
   ```
   cd ~/proj/mrPyTools
   python3 -m venv .venv
   source .venv/bin/activate.csh
   pip install -e '.[test,gui]'
   rehash
   python -m pytest              # session/MATLAB tests skip until step 3/4
   ```
3. Example session (3.7 GB, not in git): master copy in Box at
   `~/Library/CloudStorage/Box-Box/data/otopy/s001720171026`. Make a local copy where the tests
   look by default (or set `MRPY_TEST_SESSION`):
   ```
   mkdir -p ~/data
   rsync -a --exclude MotionComp ~/Library/CloudStorage/Box-Box/data/otopy/s001720171026/ ~/data/s001720171026/
   ```
   Open the GUI with `python -m mrpytools.gui ~/data/s001720171026 --read-only` (without
   --read-only, quitting saves mrLastView.mat, and the tests rely on the original file).
3b. Second example session (event-related, used by tests/test_eventrelated.py): the 7T
   orientation experiment at
   `~/dataLocal/CB_data/CBPatient4_7T_20240228_scan3/CBPatient4_20240228_scan3`
   (also looked for under `~/data/...`; set `MRPY_TEST_ER_SESSION` to point elsewhere).
   Its `Concatenation/erAnal/erAnal.mat` is the MATLAB reference for the event-related port;
   those tests skip when the session is absent. `MRPY_TEST_ER_FULL=1` compares every slice
   instead of three.
4. MATLAB reference files (git-ignored: `validation/reference_phase0/1/2.mat`,
   `validation/out/`): copy them from the work Mac's `~/proj/mrPyTools/validation/` (≈25 MB),
   or re-run `phase0_check`, `phase1_check`, `phase2_check` in MATLAB (see README.md). Without
   them only those comparison tests skip.
5. mrTools source (for porting): `~/proj/mrTools` (github.com/justingardner/mrTools); the work
   Mac's clone is at 987169c0.

## Claude sandbox notes (for the assistant)

- Only the selected folder is mounted; request `~/proj` (mrTools source) and the session copy
  (`~/data/s001720171026` resolves to `~/dataLocal/...` on the work Mac). Box folders cannot be
  mounted in the shell — use a local copy.
- No PyPI/GitHub from the sandbox (pushes are done by the user). pytest: copy the pure-Python
  packages from the user's `.venv/lib/python3.13/site-packages` (_pytest, pytest, py.py, pluggy,
  iniconfig, packaging, pygments) plus exceptiongroup and tomli (e.g. from
  `~/proj/mrtools-python/venv/lib/python3.9/site-packages`) into /tmp/pp, then
  `MRPY_TEST_SESSION=<session> PYTHONPATH=/tmp/pp python3 -m pytest -q -p no:cacheprovider`.
- Git commits from the sandbox: ask for file-delete permission on the repo folder first (else
  `.git/index.lock` sticks); commit as `merriamep <merriamep@nih.gov>`.
- A full test run leaves ~1.5 GB of `tmp_path` directories (test_session_copy_scan_and_group_ops
  copies a 1.2 GB time series, test_example_restore_then_save a 209 MB mrLastView) and pytest
  keeps the last three runs, so the sandbox disk fills after a handful of runs and the suite
  then fails with OSErrors that look like code bugs. `rm -rf /tmp/pytest-of-* <sandbox
  tmp>/pytest-of-*` between runs.
- ~3.9 GB RAM: never load a whole 4-D tseries as double. Bash timeout max 600 s.
- pytest's short summary shows only the first line of an assertion message; when the user pastes
  a failure, run the test in the sandbox if the reference files are in the repo folder.
