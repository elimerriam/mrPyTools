# HANDOFF — status for the next working session

Read this first when resuming (on any machine, in a new Claude session). The rest of the project
documentation: README.md (install, and the exact MATLAB commands of every validation script),
PLAN.md (the original plan and phases; scope and architecture have moved on, see below),
notes/07_design_review.md (the architecture review and why), notes/05_phase1_design.md (code
conventions: how an analysis, interrogator, menu command, plot or 3-D view is written and
registered), notes/06_gui_plan.md (GUI decisions), docs/differences.md (every deliberate deviation
from MATLAB, and the statistics audit), notes/01–04 (specs extracted from the MATLAB source),
docs/gui_mockup.html (interactive replica of the MATLAB window).

Last updated: 2026-11-29, after the user's Mac run of the GLM_v2 port (GUI tests, whole suite,
glmv2_check and glmv2plots_check) and the fixes it called for.

## Start here (a fresh session)

1. Read this section, "Where things stand", "Open items", "How we work", "Decisions agreed with
   the user" and "Facts about the user's setup". The rest is reference. This file is the whole
   state: Claude's memory notes stay on the computer where they were written, so a session on
   another computer starts from here alone. ~/proj/CLAUDE.md, which the app may load when ~/proj
   is connected, describes a different project (mrtools-python): its conventions (scipy, nibabel,
   black/ruff, tests/unit, ...) do NOT apply here; this repository's CLAUDE.md says so too.
2. Ask the user what to work on and suggest from "Open items" (his pending checks are items 1-4
   there -- the GLM_v2 GUI check and its questions first --, and the three GLM_v2 scripts under
   "MATLAB-side validation"). On a computer other than the work Mac also ask: has he pulled the
   latest commit (the newest should be "GLM_v2 against MATLAB (his run of 2026-11-29) ...", or a later one that updated this file); is the venv
   current (after a pull that changed pyproject.toml: `pip install -e '.[test,gui]'`); where are
   the example data and the MATLAB reference files ("Setting up another machine"); is MATLAB
   R2025b with mrTools there.
3. Connect the folders you need (request_cowork_directory; only ~/proj/mrPyTools is mounted at
   the start): `~/proj` (the MATLAB sources: mrTools, mgl, matlabPyrTools, jgMatlab), the example
   session, the 7T session and the FreeSurfer subjects. On the work Mac these are
   `~/dataLocal/s001720171026` (`~/data/s001720171026` is a symlink to it),
   `~/dataLocal/CB_data/CBPatient4_7T_20240228_scan3/CBPatient4_20240228_scan3` and
   `~/dataLocal/freesurfer`; on another computer ask where they are -- tests that need missing
   data skip. **Never** connect the NFS path `/System/Volumes/Data/misc/...` (listing it hung the
   sandbox's file share for good), and never `/home/...`: the user's home is `/Users/merriamep`,
   and /home can be a network automount.
4. Run the tests in the sandbox: `bash <mnt>/mrPyTools/tools/sandbox_tests.sh setup` once, then
   `... a-d`, `... e-f`, `... g1`, `... g2`, `... g3`, `... g4`, `... h-m`, `... n-p`, `... q-r`,
   `... s-s`, `... t-z` as eleven separate shell commands (`<mnt>` is the sandbox's mount point,
   /sessions/<id>/mnt, where the connected folders appear under their own names; each part takes
   20-110 s; g1-g4 split test_g*, which with the GLM_v2 MATLAB references runs past the limit).
   On 2026-11-29: 2234 passed, 38 skipped, with the three data folders and ~/proj connected and
   the eleven MATLAB reference files of the work Mac. A part cut off by the ~180 s limit (exit
   status 124, no summary line) has to be split into smaller letter ranges or file lists. A
   run fails if a test changed a file in the example data (tests/conftest.py). `setup` copies
   pytest from the repository's `.venv` (the Mac's venv: the sandbox has no pytest) and, for the
   sandbox's Python 3.10, tomli and exceptiongroup from the same `.venv` or from
   ~/proj/mrtools-python's venv; if it says they are missing, ask the user to run
   `pip install -e '.[test,gui]'` in the venv.
5. Git: the sandbox cannot push (no GitHub access); the user pushes from the computer he works on
   and pulls on the next one. Before any git command, ask for delete permission on the repository
   (allow_cowork_file_delete with the sandbox path `<mnt>/mrPyTools/.git/index.lock`); use `git
   --no-optional-locks` for read-only commands and `rm -f .git/index.lock` before each commit;
   commit as `-c user.name=merriamep -c user.email=merriamep@nih.gov`. `git rev-list --count
   origin/main..HEAD` = the commits not yet pushed (as of the last pull; 0 = pushed).
6. Safety rules for the main session too (sub-agents get them in their briefs): never save into
   the example data -- no analysis driver, save_analysis or makeFlat on the real sessions, also
   not from a quick script (they save by default); the GUI on a real session only with
   `--read-only`, and even then an analysis run saves its file; ask before deleting anything in
   his data folders; leave ~/dataLocal/freesurfer/s0108cm (a Box link) alone; no git in
   sub-agents.

## What session 10 did (2026-11-28): the GLM_v2 port

The user asked to port GLM_v2 next (mrTools/mrLoadRet/Plugin/GLM_v2: newGlmAnalysis and the rest
of the plugin) and decided its scope and four statistics questions ("Decisions agreed with the
user"). Commits bc0b384, 1621b46, 4a08f1e, 5920fe1 and this HANDOFF (0dc9d22, before them, fixed
session 9's section-E test); 14 Fable implementation and fix agents in two waves, 7 independent
Fable reviews (every one found real problems). Nothing of it has run on the Mac yet: the GUI tests,
the click-through and the three MATLAB check scripts are Open items 1 and "MATLAB-side validation".

- **The GLM core** (analysis/glmv2/, Qt-free): hrf.py (hrfDoubleGamma, hrfBoxcar,
  hrfDeconvolution; hrfFslFlobs refuses), design.py (makeDesignMatrix, stimCell2Mat, contrast
  names, convertOldGlmParams), statistics.py (getGlmStatistics: OLS, T and F tests, the 'Or'
  T-equivalent), adjust.py (transformStatistic, FDR and FWE adjustments), estimates.py
  (getEstimates), rois.py (ROI boxes read a slice block at a time); analysis/stimvol.py takes
  GLM_v2's timing fields (supersampling, stimulus durations).
- **The dialogs** (dialogs.py, plotstims.py): glmAnalysisGUI and its dialogs -- analysis, scans,
  EVs with Show Design (the experimental design with plotStims' filled boxes, the design matrix),
  statistics (contrasts, F-test restrictions), advanced as far as the core goes; options of the
  later steps warn "not ported yet" and come back reset.
- **The driver**: Analysis > GLM analysis (v2) runs glmAnalysis as prepare/compute/install in the
  background with Cancel (analysis.py; the whole 7T volume 111 s, 824 MB peak), next to mrLoadRet's
  GLM Analysis (both kept: his decision). View/Modify Params & Recompute recomputes a GLM_v2
  analysis -- and, as GLM_v2 does, an erAnal or eventRelatedGlm analysis, which it turns into a
  GLM_v2 one (plugins/registry.py AnalysisType.recomputes).
- **glmPlot** (plot/glmplot.py): the interrogator's figure (beta and contrast bars, HDR lines with
  error bars, legends, a column per ROI clicked in), its controls as a modeless dialog, the
  time-series figure with its EV checkboxes.
- **The rest of GLM_v2**: eight interrogators and dummy (plot/glmv2_interrogators.py,
  hdrsinglevalue.py, roibaseoverlay.py, roiconfidence.py); ROI > Transform (expandROI, divideROI:
  roi/transform.py); Analysis > Motion Compensation > Apply MotionComp Transforms
  (analysis/applymotioncomp.py: written in compute into a temporary file, moved in install); Edit >
  Overlay > Copy overlay(s)... / Paste Overlay as GLM_v2's copyOverlay.m / pasteOverlay.m (chosen
  scans, resampled into another group's scan space). selectInList lives in one place
  (core/selectinlist.py) for every list MATLAB asks with it -- the 'All' entry, the current item
  ticked, Cancel and the close button told apart. Figures gained filled patches, rotated text and
  marker face colours (plot/figure.py, gui/graphwindow.py).
- **MATLAB errors fixed on purpose** (his decisions; one `matlab=True` per driver, plot or tool
  reproduces MATLAB; docs/differences.md "GLM_v2 analysis: design, HRFs and statistics", the GLM_v2
  sections after it and the statistics audit): the T and F tests of a concatenation use effective
  degrees of freedom from the per-run preprocessing (Satterthwaite; null simulation,
  tools/glmv2_null_simulation.py: 4.9-5.1% at p < .05 where MATLAB's n-p-1 gives 5.2-8.8%); the
  'Multiple-stage Step-up' overlay gives adjusted p; the 'Or' T-equivalent and its standard
  errors; events no longer spill into the next run; roiBaseOverlayPlot's p from a modified t-test
  (tools/roibaseoverlay_null_simulation.py: 3.0-5.2% false positives where MATLAB's gives 52-89%
  for spatially smooth images); getMaxRoiHrf's amplitudes in glmPlot's units; glmPlot's ROI
  standard error (option 3 lacked a 1/n), bootstrap bars, time-series percent conversion, FFT
  frequencies, error-bar positions and five crashes. An analysis records which statistics made it
  (params.mrpytoolsStatistics), Recompute keeps them, glmPlot follows them.
- **Data safety**: saveAnalysis' Merge no longer merges into a file holding another function's
  analysis (GLM_v2 recomputing an eventRelatedGlm glmAnal without tests kept its name and type, and
  MATLAB mixed the two models in one file): MATLAB's "Merge failed" path; `fix_function_mismatch=
  False` merges as MATLAB.
- **Older bugs found on the way**: View > Remove Many / Remove All Base Anatomies crashed and
  removed nothing (viewSet deleteBase takes one number); Remove All Analyses kept the other groups'
  analyses (MATLAB clears them).
- **Validation**: three MATLAB check scripts, not run yet (README.md has the commands; suites
  glmv2, glmv2plots, glmv2tools in tests/_reference.py: their 113 tests skip until the files
  exist): validation/glmv2_check.m runs glmAnalysis end to end on the 7T session's Concatenation
  (12 configurations on a 30 x 40 x 3 box, ROI runs, the dialogs' params; section F: glmPlot's
  figures and controls), never writing into the session (saveAnalysis is stubbed); glmv2plots_check.m
  the interrogators; glmv2tools_check.m ROI > Transform and Apply MotionComp Transforms on data in
  memory or a temporary folder. Until they run, the ports are checked against literal
  transcriptions of the MATLAB code inside the tests and against the 7T session's stored erAnal.
- **Infrastructure**: tools/sandbox_tests.sh runs in eleven parts (g1-g4 since 2026-11-29); notes/05 documents
  AnalysisType.recomputes, the /ROI registry section, paramsinfo's mr_params_* and the new Trace /
  Text fields.

## Where things stand

| area | status |
|---|---|
| 0 — MAT/NIfTI I/O, session files, transforms | done, validated against MATLAB (phase0_check, in an earlier session); its reference file is not on the work Mac any more, see Open items |
| 1 — view model, all of viewGet/viewSet, loadAnat, mrLastView, mrInit | done, validated (phase1_check: every probe matches) |
| 2 — numpy reference renderer (refreshMLRDisplay without graphics) | done, validated (phase2_check: 14 renders, 0 pixels beyond tolerance) |
| 3 — PySide6 + vispy GUI | main window, interrogators, dialogs and menus, multi-axis 2x2 and 3-D, error dialogs with tracebacks and a log file: GUI-tested up to session 7. With session 8's menus, plot windows and 3-D windows, the 72 tests of tests/test_gui.py pass on the work Mac (2026-11-27). Session 9: the main window's 3-D views on the scene renderer (gui/sceneview.py, also under the viewers and the 3D Viewer) and the plugin panel; tests/test_gui.py had 97 tests, all passing on the work Mac (2026-11-28). Session 10 (GLM_v2): 114 tests, the 17 new ones not yet run; **the check by hand of sessions 8 to 10 is pending** (Open items 1 and 3) |
| 4 — ROIs | written and in daily GUI use; Qt-free parts tested; phase4_check **never run** |
| 5 — flats and surfaces | display, imports, makeFlat with three flattening methods; Flat / Surface Viewer and the import dialogs' 3-D previews (session 8: GUI tests pass, check by hand pending); several surfaces drawn together, with transparency, and surface contours on volume slices (session 9); phase5_check **never run** |
| 6 — analyses | corAnal (validated against the stored Retinotopy corAnal), event-related (r2 bit-identical), canonical-HRF GLM (<= 3e-14), timeSeriesStats, averageTSeries, concatTSeries, motion compensation (~1e-13); GLM_v2's glmAnalysis (session 10: Analysis > GLM analysis (v2) -- double-gamma, boxcar and deconvolution HRFs, OLS, T and F tests, FDR/FWE; Recompute; validated end to end against MATLAB, glmv2_check 2026-11-29); Apply MotionComp Transforms (session 10); background with Cancel for corAnal, event-related, GLM, GLM_v2, timeSeriesStats, spike detection, Apply MotionComp Transforms |
| interrogators | timecoursePlot, makeFlat, searchForVoxel, corAnalPlot, timeSeriesStatsPlot, eventRelatedPlot, glmContrastPlot; GLM_v2's glmPlot, roisConfidenceInterval, roiBaseOverlayPlot, findMaxRoi, getMaxRoiHrf, roiHistogram, computeTemporalSNR, computeImageSNR, getOverlayFromGlmAnalysis, dummy (session 10; validated against MATLAB 2026-11-29: glmv2_check section F, glmv2plots_check) |
| Plots menu | complete (session 8) |
| File / Edit / Overlays / ROI menus | Import / Export, Edit > Scan, Select Plugins, Combine/Transform Overlays (session 8); File > Base anatomy and File > ROI built from the registry (session 9); ROI > Transform, Edit > Overlay > Copy overlay(s)... / Paste Overlay as GLM_v2's, selectInList's lists for View > Remove Many, ROI > Remove > Many, File > ROI > Save Many, Set many overlays (session 10) |
| plugins | mlrAnatomy (session 9): the Multiple base display panel (MultiDisplay, Contours, Alpha, Overlay, Overlay Alpha, the plane's rotation and centre), Make plane, File > ROI > Import Freesurfer Label; validated against MATLAB (anatomy_check, 2026-11-28: 11 tests), literal transcriptions of the MATLAB code and the real surfRelax files. Loaded at start from the selectedPlugins preference (his lists it). GLM_v2 (session 10): built in (his MATLAB selects it), the parts in the rows above |
| validation infrastructure | reference status at the end of every run, `--require-reference`, manifest, ref.meta; the data guard; tools/sandbox_gl (vispy rendering in the sandbox, session 9) |
| 7 — polish | not started (PLAN.md §4) |
| not ported | pRF, mrAlign; GLM_v2's later steps (decided: "core first"; their dialog options warn "not ported yet"): correlated-noise correction (covCorrection, GLS), spatial smoothing, saturation (nonLinearity) correction, bootstrap and permutation tests (MATLAB's permutation tests error: computeRandP undefined), TFCE, hrfFslFlobs; Edit > Scan > Dicom Info / View in mlrVol / Edit Stimfile; File > Base anatomy > Use current scan / Export surface; File > ROI > Load from volume directory / Import; File > Print; Window > New Window; ROI > Convert; ROI > Show > Set Group; GLM_v2's Copy / Paste sform; Combine's baseSpace / exportToNewGroup; mrFlatViewer's start-point mode (makeFlat's 3-D preview); motion compensation's cubic/spline warps, projectOutMeanVector, crop-region picking; mlrAnatomy's fascicle controls (decided: only PluginAlt/mlrLife makes fascicle bases) |

## Open items

### Awaiting the user

1. **GLM_v2 on the Mac (session 10).** His runs of 2026-11-29 (his pytest cache): first the GUI
   tests, the suite, glmv2_check and glmv2plots_check -- every reference failure fixed then
   ("MATLAB-side validation"); the scroll GUI test was the test's (its 150-row matrix is past the
   maxArrayHeightForParamsDialog preference: MATLAB's 'Array too large to display'). Second run
   (glmv2plots_check again, its tests, the GUI tests): num2str differed from MATLAB on 3 of the
   33 probes (fixed: NaN/Inf count as 314 in the '%g' branch too; scalars take that branch, so
   num2str(1e20) is '1e+20'); test_graph_window_draws_glm_plot_markers_and_legends failed again:
   QtUI without a main window (the tests' bare_ui) crashed in gui_set when the test's session
   changed the view -- guarded since (gui/dialogs.py); glmv2tools_check made no file again --
   **paste what MATLAB printed** (the cache's entries for test_glmv2_params_reference and
   test_glmplot_reference are the first run's: those files were not run again, and they pass in
   the sandbox with his reference file -- run them once to clear them). Then `python -m pytest
   -m gui tests/test_gui.py -rs` and the whole suite (expected: about 2353 passed -- the
   sandbox's 2234, its 5 scipy cross-checks, the 114 GUI tests -- and 32 skipped: the four
   missing suites' 22, glmv2tools' 7, the 3 roisConfidenceInterval comparisons MATLAB itself fails: its figures and its deconvolution path).
   Then the click-through:
   Viewing only, `python -m mrpytools.gui ~/data/s001720171026 --read-only`:
   1. ROI menu: Create, Add, Subtract, Combine, Transform, Restrict, ... Transform → expandROI,
      additionalArgs `2,cube` → the ROI list ('All' last, lV1 ticked) → a name (lV1_big): a larger
      ROI; divideROI `2,2,1`, roiSpace Current scan: lV1_001 to lV1_004; `1,disc` grows lV1 in the
      slice plane (MATLAB refuses: documented). The help button shows the function's help.
   2. Plots > Interrogate Overlay, overlay co, then each GLM_v2 interrogator in the popup:
      roiHistogram (click in lV1: "lV1 (602/1572 voxels)"; with ph the x axis runs 0-2π),
      findMaxRoi (a text window), computeTemporalSNR (lV1: "Scan 1: 857 (+/- 10) 92.9 (+/- 30.0)"),
      computeImageSNR (lV1 twice; closing the grey-matter list's window stops it, its Cancel goes
      back to the white-matter list), dummy, roiBaseOverlayPlot (Base tseries-180216-092303 first:
      "ROI anatomy: lV1"; co and ph together: a 2x2 grid whose titles end "[n=...]"; on the flat
      base an error dialog), getMaxRoiHrf ("Wrong type of analysis" with the corAnal).
   3. View > Remove Many Overlays (and Analyses, Base Anatomies): "Select overlays to remove",
      'All' last, the current one ticked; Cancel. Edit > Overlay > Edit Overlay, its 'Set many
      overlays': "Select overlays to modify", the same kind of list.
   In a copy of the 7T session (these save): `cp -Rc
   ~/dataLocal/CB_data/CBPatient4_7T_20240228_scan3/CBPatient4_20240228_scan3
   ~/dataLocal/CB7T_copy`, then `python -m mrpytools.gui ~/dataLocal/CB7T_copy`:
   4. Analysis menu: "GLM analysis (v2)" right after "GLM Analysis". Choose it, group
      Concatenation, design variable location_x_orientation: the dialogs in MATLAB's order (GLM
      parameters, scans, design, statistics; tick "show advanced" for the advanced one, TFCE greyed
      out); in the design dialog the EV names are text fields with +/- rows, and Show Design opens
      two figures -- the experimental design (filled boxes, the legend in its own column right of
      the axes, no light seams between abutting boxes) and the design matrix (column labels turned
      45 degrees below it, no tick numbers, 'Run transitions' dashed). Choosing hrfFslFlobs or
      covCorrection warns "not ported yet" and comes back reset; Cancel goes back one dialog, the
      window's close button ends. OK through: a progress bar with Cancel, then r2, the estimates
      and the P / FDR-adjusted P overlays (saved in the copy's Concatenation folder). Run it again
      and press Cancel during the progress bar: nothing is installed.
   5. glmPlot: Interrogate Overlay, interrogator glmPlot, click a voxel: a 'glmPlot: GLM' window
      (beta and contrast bars, HDR lines with markers and error bars, legends on the right whose
      entries show each line's colour and its markers' colour as drawn) and a '(controls)' dialog.
      'Error bars (voxel)' → 'No error bars' and back; type 2.5 into 'HDR max (voxel)'; click
      inside a shown ROI: a second column; its three error-bar choices; 'Plot the time series...':
      a new window (an ROI's title says how many voxels it averages); untick an EV: the red model
      loses it and its model is subtracted from the black series; close the figure: its dialog
      closes too.
   6. View/Modify Params & Recompute on the GLM analysis: the same dialogs, preset. On the stored
      erAnal: the GLM_v2 dialogs with a deconvolution model; the result replaces the erAnal in the
      view, same name, type deconvAnal (GLM_v2's behaviour).
   7. Analysis > Motion Compensation > Apply MotionComp Transforms: groups MotionComp / Raw /
      MotionComp, motion-compensated scan 1, target scan 1: a progress bar (~20 s), then a new
      MotionComp scan "Full Motion compensation of Raw scan 1: ..." (~500 MB) whose data match
      MotionComp scan 1. Cancel in the motion-compensated list goes back to the group dialog,
      Cancel in the target list back to the motion-compensated list; a list's close button cancels
      the command.
   8. Edit > Overlay > Copy overlay(s)...: 'Choose Scans' (current scan ticked), then 'Choose
      Overlays'; in another group, Edit > Analysis > New Analysis, then Paste Overlay: a scan list
      when the scan counts differ, the overlays named "<name> (from <group>)" and resampled.
   **His questions** (answers change one default or add an option each; docs/differences.md
   has the details):
   - glmPlot's HDR line colours: MATLAB draws each EV's line in the next EV's colour (the black
     baseline takes the first SeriesIndex), while its markers and bars use the EV's own colour
     -- confirmed by his MATLAB run (section F). Kept as MATLAB's (a visible quirk; the legend
     shows both colours). The wave-2 reviewer recommends `consistent_colors=True` as the default
     (line = markers = bars).
   - glmPlot's ROI time series averages every ROI voxel that has an estimate, as MATLAB, not only
     the r2-clipped voxels the column's bars use (the button says "n=6/7"): change?
   - glmPlot's ROI standard error: add MATLAB's commented-out "option 4" (a GLM of the ROI's mean
     time series -- exact under any spatial correlation; option 3 is right only for independent
     voxels)?
   - getMaxRoiHrf's Max Hrf is now in glmPlot's units (the model's peak), so it sits 0.7-3.3%
     above the peak of glmPlot's curve, whose samples each hold one TR of the model and fall off
     the peak (2.2% at TR 1.5 s): acceptable, or match the drawn curve's peak?
   - Saving: a script that computes scans of one analysis with `matlab=True` and others with the
     default merges them under the newer statistics record; refuse that merge too, as a different
     function now is?
   - A `mrpytools check-session` check for scans MATLAB's Apply MotionComp Transforms made from
     within-scan motion compensations (they carry another scan's sform -- misplaced by 5.4 mm in
     the test; the port gives the motion-compensated scan's)?
2. The example data. Done 2026-11-27: the Averages corAnal is MATLAB's again (restored from Box),
   as the MATLAB check scripts that load it expect. Still open, on the work Mac:
   - **Do not delete** `~/dataLocal/freesurfer/CBPatient4_7T/surfRelax/
     CBPatient4_7T_left_WM_Flat_106_27_84_Rad75.off` (an earlier note here called it a stray):
     tests/test_flatmesh.py and test_makeflat.py compare mrPyTools with it as MATLAB's patch, but
     it was rewritten on 2026-11-24 23:54, after those tests were committed, and its
     `#parent_surface` line names /tmp/fx/out_cb75 -- a sandbox path: an agent's mrFlatMesh run
     wrote over MATLAB's file (before the data guard existed). Restore MATLAB's from the NFS
     master copy, on the Mac: `set FS = /System/Volumes/Data/misc/data58/merriamep/data/freesurfer`,
     `ls -l $FS/CBPatient4_7T/surfRelax/*106_27_84*`, then `rsync -a
     $FS/CBPatient4_7T/surfRelax/CBPatient4_7T_left_WM_Flat_106_27_84_Rad75.off
     ~/dataLocal/freesurfer/CBPatient4_7T/surfRelax/` and run tests/test_flatmesh.py and
     tests/test_makeflat.py. If the NFS copy does not exist, the patch was never MATLAB's: then
     "the 20 MATLAB-made patches" (docs/differences.md, the validation record) are 19, and the two
     tests need another reference.
   - A 0-byte `~/dataLocal/freesurfer/s0017b/s0017b/surfRelax/x0017b_left_WM_Flat_68_91_124_
     Rad205.off` (2026-11-22, in a doubled s0017b/s0017b folder: an agent's path mistake; no test
     uses it) can be deleted with that folder.
3. **The GUI check (sessions 8 and 9).** The GUI tests pass on the work Mac: all 97 of
   tests/test_gui.py on 2026-11-28 (the 25 of session 9 -- the scene renderer under the main
   window's 3-D views, real mouse events on its canvases, the plugin panel, the registry-built File
   menus -- included), and the whole suite but the section-E test fixed since (the expected
   counts now: item 1). If a 3-D view stays blank all the same -- a surface, the multi-axis
   3-D panel, a viewer, the 3D Viewer, an import preview; vispy logs an OpenGL error -- start the
   window with `env MRPY_SCENE_MESH=vispy python -m mrpytools.gui ~/data/s001720171026
   --read-only`: every mesh is then drawn with vispy's own MeshVisual (the same pictures, slower
   recolours: ~24 MB uploaded per overlay change on a hemisphere instead of ~2 MB); tell Claude
   (gui/sceneview.py, "the safety valve"). Notes from the session-8 run: vispy's
   QMouseEvent.pos() deprecation warnings are filtered in pyproject.toml; 33 warnings in
   tests/test_nifti.py + test_combine.py against 13 in the sandbox, not looked at yet.
   **Still to do: the check by hand** -- open the window and try each item yourself; the tests
   cannot judge whether a plot looks right or a dialog makes sense. Window for viewing: `python -m
   mrpytools.gui ~/data/s001720171026 --read-only` (it opens on the left flat, group Averages, ROI
   lV1); for the items that save, a copy of the real folder (on the work Mac
   `cp -Rc ~/dataLocal/s001720171026 ~/dataLocal/s0017_copy` -- not of the ~/data symlink, which
   cp would copy as a link), then `python -m mrpytools.gui ~/dataLocal/s0017_copy`. The surface
   and flat bases name the NFS surfRelax folder (their coordMap.path): at work they read the
   surfaces from there; elsewhere a viewer asks for the folder: ~/dataLocal/freesurfer/s0017b/
   surfRelax. An error opens a dialog whose
   Details hold the traceback (also in ~/Library/Logs/mrpytools/mrpytools.log).
   Session 8, viewing only:
   1. Plots > Mean Time Series > Current ROI, Current Scan: window "Mean timeseries, group
      Averages". Plots > Mean Fourier Amp > Current ROI, Current Scan: title with Signal / Noise /
      SNR, a red circle at the stimulus frequency.
   2. Plots > Calculate Distance > Calculate Distance (segments): click 2-3 points on the flat,
      double-click the last: a dialog with the distances in mm (Esc cancels).
   3. Plots > Display EPI Images: a dialog and an image window; step slice and frame, tick
      displayAllSlices (a montage), Animate over frames (press again to stop).
   4. Plots > Flat Viewer: a 3-D window (the folded surface, the patch marked) and a dialog; drag to
      rotate. Then Base popup 0017b_left_WM and Plots > Surface Viewer.
   5. Plots > 3D Viewer: lV1 and the voxels of the co overlay inside its clip, in 3-D, with a
      dialog; try Alpha 0.5, roiDisplay Opaque, then rotate (the base slices and ROI lines stay).
   6. Plots > Interrogate Overlay, interrogator searchForVoxel (the field at the bottom right), click
      the image: "Look for voxel"; OK jumps to the volume base and marks the voxel with a dot.
   7. Overlays > Combine/Transform Overlays: coherenceToP with additionalArgs empty, OK: a warning
      and the dialog back with 150.6 filled in; OK, pick co: overlay coherenceToP(co,150.6).
   8. File > Base anatomy > Import surface, 0017b_left_WM.off from the surfRelax folder: the dialog
      beside a 3-D preview that follows its choices; Cancel. Same for Import flat.
   9. Edit > Select Plugins: Default and GLM_v2 built in, mlrAnatomy a ticked checkbox (ported in
      session 9), his other MATLAB plugins "not ported"; Cancel.
   In the copy (these save):
   10. Plots > Spike detection, include 1, OK: a progress bar, then a "Spike Detector" figure (four
       panels, a colour bar) and a small dialog; the arrow keys step through the spikes.
   11. Edit > Scan > Copy scan(s)..., Paste Scan (a scan is added), Delete Scan.
   12. File > Export > Overlay to /tmp/co.nii, then File > Import > Overlay of it (a new overlay);
       File > Export > Export Images (writes <session>/Images, shows the montage).
   13. Base 0017b_left_WM, interrogator makeFlat, click the cortex, flattenMethod conformal: a
       progress bar, then a new flat base. Its patch file is written into the base's surfRelax
       folder -- at work the NFS master copy, elsewhere the local copy the tests use: delete the
       new `*_conformal.off` afterwards (or skip this item).
   Optional: Motion Correction Matrices on the 7T session's MotionComp group (three panels);
   Import FreeSurfer subject... (~/dataLocal/freesurfer/CBPatient4_7T); the session guard (the copy
   open in MATLAB and in mrPyTools: New Group in MATLAB, then New Group in mrPyTools -> a question
   naming MATLAB's group; Cancel -> a status-bar warning; Cmd-Q -> the quit question).
   Session 9 (his ~/.mrDefaults.mat selects mlrAnatomy, so the window loads it at start), viewing
   only:
   14. A column right of the image, about a quarter of the window: the Multiple base display panel
       in its top half (etched border, no title): popup 0017b_left_WM, MultiDisplay off, Contours
       ticked, the Alpha slider at the right with 1 in the box, Overlay none, Overlay Alpha; no
       plane rows; nothing clipped. Resize: the column keeps a quarter and narrows to ~200 px
       before the window stops shrinking. With Plots > Interrogate Overlay on, moving over the
       image does not widen the window.
   15. View menu: a separator after Remove All Overlays, then Multiple base display (checked):
       unchecking it hides the column and the image widens; check it again.
   16. Base 0017b_right_WM; in the panel choose 0017b_left_WM and tick MultiDisplay: the left
       hemisphere is drawn too. Drag its Alpha slider and release: translucent on release, the box
       shows the value; with the slider focused the arrow keys step by 0.1, a click in the trough
       by 0.25; typing 2 puts the old value back. Overlay red, then its Overlay Alpha. The colour
       bar is the current surface's.
   17. The surface: hovering fills the readout without lag; dragging turns it and on release
       Rotate/Tilt follow; a drag that ends near its start turns too (no click, no snap back at the
       next slider move); the Rotate/Tilt sliders turn it without a redraw; changing an overlay's
       Max recolours at once; with Interrogate Overlay on the surface does not turn and a click
       runs the interrogator. Tilts beyond 90 now show the brain as MATLAB does.
   18. ROIs on the surface look like MATLAB's: a translucent patch on the faces inside the ROI (no
       halo around it). ROI > Add > Polygon on the surface: clicks add white dots and paths drawn on
       top; a drag turns without adding a vertex; a double click adds one; Esc clears.
   19. The tseries volume: the left hemisphere's contours on the slice (pink WM, blue GM; the
       panel's Contours box, with 0017b_left_WM chosen, shows and hides them). Multi: the
       contours on the 2-D panels; readout and clicks in all three panels. 3D: the panel turns
       with the mouse; a multiDisplayed surface is drawn with the slices.
   20. File > Base anatomy: Load, Load from volume directory, Use current scan (grey), --, Export
       surface (grey), --, Import flat, Import surface, Import FreeSurfer subject..., --, Make plane,
       --, Save, Save As.... File > ROI: Load, Load from volume directory (grey), --, Import (grey),
       Import Freesurfer Label, --, Save selected ROI(s), Save Many, Save All.
   21. Make plane (one volume base, the tseries: no dialog): a new current base
       tseries-180216-092303Plane. Choose it in the panel: the Rotate around and Center rows (X,
       0.0). Click Y: only Y selected, "0" in the box. A click in the rotate slider's trough: 15.0;
       pressing on the thumb without dragging changes nothing; typing 30 + Return turns the plane;
       Center 10 shifts it; choosing another base hides the rows.
   22. File > ROI > Import Freesurfer Label, ~/dataLocal/freesurfer/s0017b/label/lh.V1_exvivo.label,
       then the left GM surface of s0017b's surfRelax folder: a new ROI lh.V1_exvivo on the left
       hemisphere (9,786 voxels; it is not saved unless you save ROIs).
   23. Start ROI > Add > Rectangle, then click MultiDisplay: the tool ends (as for any command).
   24. Optional: `env MRPY_SCENE_MESH=vispy python -m mrpytools.gui ~/data/s001720171026
       --read-only` looks the same (slower recolours).
   In the copy (these save): 25. Uncheck View > Multiple base display, quit, reopen the copy: the
   panel comes back hidden, the item unchecked. 26. File > Import > Group, choose a session,
   Cancel: the panel and its View item are still there.
4. **His existing data**: `mrpytools check-session <session>` on sessions with flats imported
   through MATLAB's File > Import flat (affected bases: `mrpytools fix-base-origin
   Anatomy/<flat>.img`, then load `<flat>_originFixed`) and on sessions where MATLAB's Delete Scan
   was used (auxParams shift: reported, not fixed automatically).
5. Optional, his call: tell the mrTools maintainers about the MATLAB errors in docs/differences.md
   (FreeSurfer surface offset, makeFlat's start point, the statistics audit, and now Delete Scan's
   auxParams, coherenceToP, the Import flat menu offset, importTSeries' frame periods).

### MATLAB-side validation (MATLAB R2025b, mrTools on the path, mrLoadRet not running)

README.md has each procedure and each suite's test file (tests/_reference.py lists them: phase0's
is tests/test_session_reference.py, the others tests/test_<suite>_reference.py); the end of every
pytest run lists what is missing. After each script: `python tools/reference_manifest.py --update
<suite>`, then that suite's tests with `--require-reference -rs` (per suite: on the whole suite
it fails while phase0/4/5/motion are missing), and commit the manifest. A reference file made
again on one computer must be copied to the others (or they show it as differing from the
manifest).

- First: `addpath ~/proj/mrPyTools/validation; m = referenceMeta('test', {'x'})` -- mrToolsCommit
  should be 40 hex characters (empty: git is not on MATLAB's PATH).
- **Done 2026-11-29 on the work Mac** (R2025b Update 7, mrTools 987169c094): glmv2_check and
  glmv2plots_check, recorded in the manifest. glmv2: everything agrees -- glmAnalysis end to end
  (30 tests: the 12 box configurations, the ROI runs, and since then the same runs forced into
  three slice blocks and three ROI batches), the core functions, the dialogs' params (3 tests,
  after two test-side fixes: MATLAB's ROI state per case, Recompute's stored stimDuration default)
  and glmPlot (13 tests) once the port followed what section F recorded: the bars' x limits are
  MATLAB's automatic ones (tick-aligned, they depend on the column's width: a one-constant model
  of MATLAB's tick spacing, fitted at section F's window size); plotStims widens the y limits
  one side after the other (the top by 24%); R2025b reads markers back as 'square'/'diamond';
  the HDR line colours are shifted as modelled (each EV's line in the next EV's colour, its
  markers in its own); getEstimates of an ROI with no voxel in the clip does not error (the
  column keeps the voxel's title); `legendString(h>0)` (glmPlot.m:560) does not error but picks
  no EV on graphics handles, so MATLAB's time-series legend and checkboxes have no EV (`matlab=
  True` reproduces it; Show Design's identical line, getGlmEVParamsGUI.m:388, presumably the
  same: the port names the EVs, docs/differences.md). glmv2plots: the numbers agree; the
  failures were the test (loadScan's command-window lines in MATLAB's text), the recording
  (R2025b's Visible is an OnOffSwitchState object, which the MAT reader cannot decode: the script
  now saves char(...)) and one port bug -- mlab.num2str padded a column for a minus sign that
  MATLAB's int2str does not ('-24 -121  -77'; it also renamed eventRelatedGlm's contrast
  overlays: 'c 1 -1' now, as MATLAB, was 'c 1  -1').
- glmv2plots_check made again on 2026-11-29 (09:59, recorded): the Visible fix works; its
  section N (num2str of 33 probes) showed the two num2str rules above, fixed.
- **To run**, with mrLoadRet not running, after `addpath(genpath('~/proj/mrTools'));
  addpath(genpath('~/proj/mgl')); addpath ~/proj/mrPyTools/validation`:
  `glmv2tools_check('~/data/s001720171026')` -- it made no file in either run of 2026-11-29:
  paste what it prints (mrTools' mrErrorDlg, which stops in the debugger when the verbose
  preference is 'No', now raises an error the script records instead) -- and, optionally,
  `glmv2plots_check('~/data/s001720171026',
  '~/dataLocal/CB_data/CBPatient4_7T_20240228_scan3/CBPatient4_20240228_scan3')` once more
  (section N gained 15 probes: large whole numbers in arrays, non-integer arrays with Inf); then
  `python tools/reference_manifest.py --update glmv2tools glmv2plots` and `python -m pytest
  tests/test_glmv2plots_reference.py tests/test_glmv2tools_reference.py tests/test_mlab.py
  --require-reference -rs`.
- Done 2026-11-28 on the work Mac (R2025b Update 7, mrTools 987169c094): anatomy_check (the
  mlrAnatomy port; `anatomy_check('~/data/s001720171026',
  '~/dataLocal/freesurfer/s0017b/surfRelax')`), recorded in the manifest. All 56 contour sets
  agree bit for bit (numpy's solve gives MATLAB's mldivide here; the tests would still compare the
  geometry within 1e-9 and the chaining on MATLAB's own points if a platform differed); section E
  showed that a uicontrol writes a number given as its String with '%g', not num2str's text as
  the panel model assumed, and that num2str keeps at most 16 significant digits: both fixed, all
  11 tests pass.
- Done 2026-11-27 on the work Mac (R2025b Update 7, mrTools 987169c094): plots_check, spikes_check,
  combine_check, export_check, render3d_check, recorded in the manifest. The first comparison
  failed in 5 tests, none a port error in the numbers: a multi-line title MATLAB returns as a
  cell of lines; imwrite's Orientation tag and SHORT StripByteCounts (io/tiff.py now writes
  imwrite's file byte for byte); MATLAB's montage resizing to the screen since R2018b (kept at
  full resolution here, documented); betainc refusing NaN (reproduced). All 8 present suites now
  compare and pass with --require-reference.
- Missing: phase0 and motion (made and compared in earlier sessions, on another computer; the
  files are not on the work Mac -- if a computer has them, `--update phase0 motion`); phase4 and
  phase5 (never run). phase0 first needs `mrpytools roundtrip ~/data/s001720171026
  /tmp/s0017_pycopy` in the venv; phase4 runs twice (README.md).
- Optionally re-run phase1, phase2 and glm so the manifest records the mrTools commit.
- Load files written by mrPyTools in mrLoadRet (never checked for analyses): corAnal.mat,
  erAnal.mat, glmAnal.mat, GLM_v2's glmAnalStats/<name>.mat (with glmPlot on it) and a Recompute's
  deconvAnal, Combine/Transform overlays (they carry params.mrpytoolsStatistics), a
  saved surface base, makeFlat flats (`_conformal` / `_distance`), the exported NIfTIs, a plane
  base (Make plane) saved with File > Base anatomy > Save, and mrLastView.mat's viewSettings.panels
  (MATLAB's mrOpenWindow should hide a panel mrPyTools saved hidden).

### Development candidates (roughly in the order they'd pay off)

1. GLM_v2's later steps (his "core first" decision; each a dialog option that now warns "not
   ported yet"): correlated-noise correction (covCorrection: GLS with the noise model the
   effective degrees of freedom already build), spatial smoothing, saturation (nonLinearity)
   correction, bootstrap tests and intervals, TFCE, hrfFslFlobs (needs FSL's basis files);
   permutation tests error in MATLAB itself (computeRandP undefined). Also: the statistics record
   per scan (scanParams) rather than per analysis, so that a merge keeps each scan's; the
   remaining plain lists that MATLAB asks with selectInList (grep select_from_list); moving the
   ROI menu's other items (Combine, Restrict, Undo, Remove, Find Current ROI) into the /ROI
   registry section (notes/05's rule); Cancel and background running for the motion compensation
   commands (Apply MotionComp Transforms' temporary-file pattern).
2. pRF as a plugin. His MATLAB has pRF, pRFNext and pRFv2: ask which. Agree the validation rule
   for non-deterministic fits first (notes/07).
3. FreeSurfer's mris_flatten as a fourth flattening method (one registration in
   flatmesh/methods.py; FreeSurfer is installed on the work Mac).
4. The remaining placeholders ("not ported" above).
5. Clean-ups the session-8 and session-9 agents suggested: one helper for the overlay colour-range
   rules (render/overlay.py and plot/render3d.py duplicate them); roi/draw.py's _flat_mask_space vs
   render/basespace.py; select_scans out of plot/plots.py; brighten into mlab; the other num2str
   copies (analysis/stimvol.py, reconcile._num2str) onto mlab.num2str; core/paramsinfo.py ignores
   'enable=0' and gui/paramsdialog.py a checkbox's 'editable'; a `close_if_last` option for
   delete_view; `mrpytools check-session` could report scans whose frame period differs from their
   file's header (what MATLAB's importTSeries left behind); Export for Analysis writes MAT v7
   where MATLAB writes v7.3 (an HDF5 writer needs h5py, a compiled package: his decision); the 20
   warnings the work Mac shows in tests/test_nifti.py + test_combine.py beyond the sandbox's 13
   (numpy 2.5 / macOS libm; not looked at: `python -m pytest tests/test_nifti.py
   tests/test_combine.py -q -W ignore::UserWarning` lists them).
   From session 9: the main window's own sliders (Scan, Slice, Gamma, Rotate, Tilt, Min/Max,
   Alpha) still jump to a click in the trough on macOS where MATLAB steps -- the panel's
   PanelSliderStyle (gui/paneldock.py) could serve them, his call; a multiDisplay surface's overlay
   is recomputed at every slice step of the multi-axis view (~22 ms: an overlay memo keyed on the
   clamped slice would make a step ~37 ms); with the panel shown at the default 1180 px width
   long Base/Magnet readouts are cut until the window is widened (a wider default?); ROI patches
   for type-3 (mlrLife) surfaces, as MATLAB, none.
6. notes/07 open points: view_get's overhead and the clip min/max computed twice; renderer stages
   before any GPU work; an import-direction (layering) test; colormaps in the registry; an
   overlay-level Merge guard; viewGet's reads of GUI widget state (gui_state) moved onto the view.
7. Phase 7 polish (PLAN.md §4).

## How we work (validated in sessions 7 to 10)

- **Fable sub-agents implement, independent Fable reviews check, the main session integrates.**
  The user asked for Claude Fable (the Agent tool's `model: "fable"`) wherever possible; if that
  model is not offered, use the strongest available and say so. Session 8's loop: two implementation agents per wave on disjoint files (general-purpose,
  `model: "fable"`; 35-65 min, 500-800k tokens each), then a read-only review per step (`Plan`
  type, `model: "fable"`, given the MATLAB files; 15-30 min), then fixer agents per file area.
  Every review found real problems (10-23 findings each, including data-safety bugs and two
  statistics errors); reviewers sometimes misdiagnose, so fixers verify each finding first.
  Session 9 ran the same loop with a Qt-free wave, then the GUI wave, reviews running in parallel
  with the next implementation (read-only, told which methods another agent is editing), and a
  checkpoint commit after each step that passed the whole suite. For a GUI review, give the
  reviewer the files as they were before (git show into a scratch folder: agents cannot run git)
  and the diff.
  Session 10 (GLM_v2): wave 1 Qt-free (4 implementers, 4 reviews, 4 fixers), wave 2 the driver,
  glmPlot and the figure/GUI pieces (3, 3, 3). Decisions a review raises that change what a
  scientist reads go to the user with a recommendation (AskUserQuestion; he answered the four
  statistics questions at once); smaller ones the main session decides and records here as
  "open to his veto". Fixers sometimes go beyond the brief (session 10: one ported GLM_v2's
  Copy/Paste Overlay, another moved a legend): their reports say so, and the main session checks
  that part against MATLAB before committing.
- **Briefs** state the goal, the files the agent owns and those it must not touch -- for shared
  files, the region ("append at the end of tests/test_gui.py", "insert before the Guard section of
  docs/differences.md") --, the MATLAB sources, what is already validated, the rules and the report
  wanted. Agents report the edits they need in files they don't own (a Suite line in
  tests/_reference.py, README rows, test expectations that change when a placeholder is enabled);
  the main session applies them, runs the whole suite and commits per wave with a sectioned
  message.
- **Rules every sub-agent brief needs**: no git at all (any git command can leave a
  `.git/index.lock` that only allow_cowork_file_delete can remove); never touch the NFS path;
  commands are cut off at ~180 s, so tests file by file; **each agent runs the test script with its
  own TMPDIR** (the script deletes every pytest temp dir under $TMPDIR before and after a run);
  **never write into the example data, also not from ad-hoc scripts** (cor_anal, save_analysis,
  the drivers and makeFlat save by default); ~3.9 GB RAM shared by all agents; Python 3.10.
- **Validate against MATLAB's own output first**: a stored analysis or file in an example session
  is a complete reference. Otherwise a check script that calls mrTools' own functions and saves
  `validation/reference_<suite>.mat` with `save(f,'ref','-v7')` and `ref.meta =
  referenceMeta(mfilename, {args})`, never one that runs an analysis driver (which would write into
  the session); register the suite in tests/_reference.py and README.md.
- **The GUI cannot run in the sandbox.** GUI work ends with the user's `python -m pytest -m gui
  tests/test_gui.py -rs` plus a click-through list. The GUI test fixture fails a test whose
  callbacks raised. What can run here since session 9: vispy rendering (tools/sandbox_gl, "Claude
  sandbox notes") -- a scene renderer change can be checked pixel for pixel and upload for upload
  -- and the logic of Qt code through a fake PySide6; neither proves real Qt behaviour (events,
  focus, styles, layouts), so GUI tests still have to run on the Mac.
- **"Done" includes the GUI entry point**: say how a feature is reached in the window, or that it
  is API-only.
- Every deviation from MATLAB goes into docs/differences.md.
- The package uses numpy only (its own MAT-file layer, griddata, sparse solvers, Dijkstra, special
  functions): scipy is a compiled package the sandbox cannot get. Tests use scipy for a few
  cross-checks when installed. Ask the user before adding a compiled dependency.

## Decisions agreed with the user (don't re-ask)

- Python + PySide6 desktop app; vispy for 2-D slices and surfaces (no PyVista).
- Read **and write** mrTools session directories so MATLAB keeps working on them.
- Scope is set session by session; GLM_v2's core is ported (session 10); pRF is the next big
  candidate.
- GUI = mrLoadRet **as modified by GLM_v2**: same controls and rows, Qt layouts, native macOS
  look; **coordinate readout always visible** (clicks run the interrogator only when Interrogate
  Overlay is on). Shortcuts: mrLoadRet's Ctrl+key as Cmd+key, except Cmd-Q = Quit (Contiguous
  Voxels = Cmd-Option-Q) and Cmd-W = Close Window (Subtract Polygon = Cmd-Shift-W).
- Scripting API: `view_get(v,'curScan')` with MATLAB names and 1-based numbers, snake_case aliases.
- **MATLAB bug policy**: keep visible quirks; fix crashes and data errors. The test is "does it
  change a number a scientist reads off a plot or an overlay?" The user reads the MATLAB source
  critically and will challenge a reproduced "quirk". For data errors with real consequences:
  **fix by default, keep a switch that reproduces MATLAB, and provide a tool for existing data**
  (`fix_freesurfer_offset` + `mrpytools fix-surface-offset`; `fix_start_point`; Delete Scan's
  auxParams + `mrpytools check-session`; `fix_menu_import` + `mrpytools fix-base-origin`).
- What the user sees should match his MATLAB as it runs (flats use matlabPyrTools' blur.m, which
  his path picks; by this rule the 3D Viewer uses MATLAB's colour scaling by default --
  `colors='main window'` gives the main window's -- a main-session call, open to his veto).
- Interactive plot windows extend FigureSpec, driven by modeless params dialogs, all logic
  Qt-free -- not bespoke Qt windows (2026-11-25); 3-D windows follow the same idea (the scene spec).
- makeFlat's distortion readout: a checkbox, off by default (2026-11-25).
- FreeSurfer binaries are not required (mri_convert is done in Python). An optional feature may
  call FreeSurfer when it is installed (the mris_flatten idea).
- The architecture (notes/07, notes/05): MATLAB-behaviour helpers in `mlab`; anything the core asks
  of the user through `mlr.ui`; an analysis, interrogator or menu command is one registration in
  `plugins/`; analyses run as prepare/compute/install with compute in the background; tests run
  with stored arrays read-only (strict mode).
- The mlrAnatomy port (2026-11-28, his answers): the fascicle controls are not ported (only
  PluginAlt/mlrLife makes fascicle bases); File > ROI > Import Freesurfer Label runs mrUtilities'
  mlrImportFreesurferLabel (MATLAB's plugin item only prints 'Not yet implemented'); **one 3-D
  renderer**: the main window's 3-D views draw scenes (gui/mainscene.py) with gui/sceneview.py,
  as the viewers and the 3D Viewer do; the panel is docked on the right of the main window as
  MATLAB's, toggled by its View menu item, built on a Qt-free model of mlrAdjustGUI's panels
  (core/panels.py).
- Main-session calls of session 9 under the bug policy, open to his veto (docs/differences.md):
  the current base's colour bar where MATLAB leaves the last multiDisplay base's
  (`matlab_colorbar=True`); refreshMLRDisplay.m:1073's GM contours only with WM contours kept
  (`gm_requires_wm=False`); ROIs on surfaces drawn as MATLAB's patches (no halo); the multi-axis
  3-D panel's true proportions and pixel-centred slice textures (invisible on his data); MATLAB's
  slider trough semantics for the panel's sliders (not yet the main window's); the Base anatomy
  imports, Make plane and Import Freesurfer Label disabled while an analysis computes, like every
  registry command.
- The GLM_v2 port (2026-11-28, his answers): **"core first"** -- glmAnalysis with its dialogs,
  every design option, hrfDoubleGamma / hrfBoxcar / hrfDeconvolution, OLS, contrasts with T and F
  tests, FDR/FWE, the overlays, glmPlot, Recompute; later: covCorrection/GLS, spatial smoothing,
  nonLinearity correction, bootstrap, TFCE, hrfFslFlobs. **Both Analysis menu items**: "GLM
  Analysis" (eventRelatedGlm) and "GLM analysis (v2)" (MATLAB with GLM_v2 relabels glmMenuItem, so
  eventRelatedGlm has no item there: a documented deviation). **All the other GLM_v2 parts now**:
  the eight interrogators, ROI > Transform, Apply MotionComp Transforms, mrSliceExport (session 8's
  Export Images).
- GLM_v2 statistics (2026-11-28, his answers; all "fix by default, `matlab=True` reproduces
  MATLAB"): effective degrees of freedom from the per-run preprocessing (Satterthwaite) for the T
  and F tests of a concatenation; roiBaseOverlayPlot's modified t-test (Clifford-Richardson-Hemon
  / Dutilleul) in every scatter panel; getMaxRoiHrf's amplitudes in glmPlot's units; the
  'Multiple-stage Step-up' overlay as adjusted p.
- Main-session calls of session 10, open to his veto (docs/differences.md): stimCell2Mat's events
  no longer spill into the next run; expandROI's sphere and disc include distance r (`<=`, as the
  cube fix and strel); GLM_v2's Recompute takes over erAnal and eventRelatedGlm analyses (GLM_v2's
  own behaviour: "GUI = mrLoadRet as modified by GLM_v2"); Recompute keeps the statistics an
  analysis records; saveAnalysis' Merge refuses another function's analysis
  (`fix_function_mismatch=False`); glmPlot keeps MATLAB's shifted HDR line colours
  (`consistent_colors=True` -- his question, Open items 1), draws no legends when the clicked voxel
  has no estimate (as MATLAB), combines an old analysis' HRF components with 'Or' (the statistics
  dialog's default) and titles an ROI's time series with the number of voxels it averages; Show
  Design's legends in panels of their own beside / below the axes, as MATLAB's; Copy/Paste Overlay
  as GLM_v2's (scans chosen, resampled into another group's scan space); Cancel in Apply MotionComp
  Transforms' and computeImageSNR's lists goes back as MATLAB's, the close button cancels.
- Import name `mrpytools`; repo github.com/elimerriam/mrPyTools (`~/proj/mrPyTools`).

## Facts about the user's setup

- MATLAB **R2025b**; tcsh; NIH vision lab. Prefers concise answers with exact commands to run.
  Wants design-level judgment too, not only the next port.
- Home `/Users/merriamep`. On the work Mac: FreeSurfer installed; mrPyTools' venv
  `~/proj/mrPyTools/.venv` (miniforge's Python 3.13; numpy 2.5.5, PySide6 6.12, pyqtgraph 0.14.0,
  vispy 0.17, pytest-qt 4.5). The GUI writes its log to `~/Library/Logs/mrpytools/mrpytools.log`.
- Data on the work Mac (local copies; the originals of the FreeSurfer subjects are on the NFS
  mount; the example session's master copy is in Box): `~/data/s001720171026` is a symlink to
  `~/dataLocal/s001720171026`
  (retinotopy, corAnal, two MATLAB-made flat bases; Raw and MotionComp junk 8 frames);
  `~/dataLocal/CB_data/CBPatient4_7T_20240228_scan3/CBPatient4_20240228_scan3` (7T event-related,
  carries MATLAB's erAnal, has a MotionComp group); `~/dataLocal/freesurfer/s0017b` (1 mm; its
  anatomy header stores pixdim(6:8) = 0) and `CBPatient4_7T` (0.7 mm): FreeSurfer subjects with
  MATLAB-made surfRelax folders and flat patches. `~/dataLocal/freesurfer/s0108cm/surfRelax` is a
  symlink into Box: leave it alone.
- `~/.mrDefaults.mat` is shared with MATLAB: it sets e.g. magnet 'GE Discovery MR750', coil 'Nova
  Medical 32-channel', pulseSequence 'epi', selectedROIColor 'black' (the tests use MATLAB's
  defaults instead), selectedPlugins = Default, GLM_v2, mlrAnatomy, pRF, pRFNext, gru, pRFv2 (so
  the GUI loads mrPyTools' mlrAnatomy at start: the panel shows; the others are MATLAB-only).
  core/prefs.py save_prefs re-reads the file and replaces only the named preferences; Select
  Plugins never drops MATLAB plugin names.
- On the Mac the vispy canvas did not deliver hover moves; the readout uses Qt hover events.
- The MATLAB sources in ~/proj (porting and validation): mrTools (github.com/justingardner/mrTools;
  the references were made with commit 987169c094), mgl (glm_check), matlabPyrTools (its blur.m
  is first on his MATLAB path: flats) and jgMatlab (getcolor/getsymbol).

## Running the tests

On the Mac (tcsh):

```
cd ~/proj/mrPyTools
source .venv/bin/activate.csh
rehash
python -m pytest -rs                           # everything, GUI tests included
python -m pytest -m gui tests/test_gui.py -rs  # GUI tests only
python -m pytest tests/test_plots_reference.py --require-reference -rs   # one MATLAB suite, strictly
```

(`--require-reference` fails a missing or unrecorded reference: use it per suite, since phase0,
phase4, phase5 and motion are missing everywhere.) Expected on the work Mac now, derived from the
sandbox's run of 2026-11-29: about 2353 passed (2234, the 5 scipy cross-checks, the 114 GUI
tests), 32 skipped -- the four missing suites' 22 tests, glmv2tools' 7 (until its MATLAB script
has run: Open items, "MATLAB-side validation") and the 3 roisConfidenceInterval comparisons
MATLAB itself fails (its figures, its deconvolution path).

The tests find the data in the places above by default. Elsewhere set `MRPY_TEST_SESSION`,
`MRPY_TEST_ER_SESSION`, `MRPY_TEST_SURFRELAX` (.../s0017b/surfRelax) and `MRPY_TEST_FREESURFER`
(.../CBPatient4_7T); `MRPY_TEST_ER_FULL=1` checks every slice of the 7T event-related analysis.
tests/conftest.py sets `MRPY_STRICT_ARRAYS`, `MRPY_MRDEFAULTS` and `MRPY_LOG_FILE` itself, prints
the MATLAB reference status at the end, and fails the run if a test changed anything in the
example session, the 7T session or the two FreeSurfer subjects (s0017b, CBPatient4_7T) --
`MRPY_CHECK_DATA=0` turns that off. If test_gui.py reports only
"1 skipped", the venv is not active.

In the Claude sandbox (Ubuntu VM, Python 3.10, no pytest, no PyPI): `bash <mnt>/mrPyTools/
tools/sandbox_tests.sh setup` once per VM boot (it copies pytest from the Mac's venv, and tomli/
exceptiongroup from the same venv or ~/proj/mrtools-python's, into /tmp/pp-<uid>), then `... a-d`,
`... e-f`, `... g1`, `... g2`, `... g3`, `... g4`, `... h-m`, `... n-p`, `... q-r`, `... s-s`, `...
t-z` as eleven separate commands (20-110 s each; any letter range works, g1-g4 are file lists in
the script; give parallel runs their own TMPDIR), or `... tests/test_x.py -k name -x` (the script
already passes -q). Expected on 2026-11-29: 256 + 315 + 89 + 76 + 170 + 127 + 355 + 165 + 255 +
247 + 179 = 2234 passed, 38 skipped (32 for the missing MATLAB reference suites and checks --
phase0, phase4, phase5, motion, glmv2tools, glmv2plots' three roisConfidenceInterval comparisons MATLAB fails --, 5
scipy cross-checks, test_gui.py). A part cut off by the ~180 s limit (exit 124, no summary line):
split its letter range. pytest's short summary shows only the first line of an assertion message:
re-run a failing test with `-x`.

## Setting up another machine (e.g. home)

Switching computers -- leaving one: the session commits its work and HANDOFF.md, the user pushes
(the sandbox cannot), and the git-ignored files below that this computer has but the other lacks
are copied (validation/reference_*.mat and validation/out/). Arriving: `git pull`; after a change
to pyproject.toml, `pip install -e '.[test,gui]'` in the venv; then `python
tools/reference_manifest.py` says which reference files are here and whether they are the
recorded ones.

1. Code: `git clone https://github.com/elimerriam/mrPyTools.git ~/proj/mrPyTools` (or `git pull`).
2. Python env: Python 3.10 or newer (the work Mac's venv is miniforge's 3.13; Apple's
   /usr/bin/python3 is 3.9, too old). In tcsh (in bash: `source .venv/bin/activate`, no rehash):
   ```
   cd ~/proj/mrPyTools
   python3 -m venv .venv
   source .venv/bin/activate.csh
   pip install -e '.[test,gui]'
   rehash
   python -m pytest              # data/MATLAB tests skip until steps 3-5
   ```
3. Example session (3.7 GB, not in git; master copy in Box), into ~/dataLocal with the same
   ~/data symlink as on the work Mac (the tests and the MATLAB commands use ~/data/s001720171026):
   ```
   mkdir -p ~/dataLocal ~/data
   rsync -a --exclude MotionComp ~/Library/CloudStorage/Box-Box/data/otopy/s001720171026/ ~/dataLocal/s001720171026/
   ln -s ~/dataLocal/s001720171026 ~/data/s001720171026
   ```
   Open the GUI with `python -m mrpytools.gui ~/data/s001720171026 --read-only` (without
   --read-only, quitting saves mrLastView.mat, and the tests rely on the original file). The 7T
   session (13 GB) goes to `~/dataLocal/CB_data/CBPatient4_7T_20240228_scan3/
   CBPatient4_20240228_scan3` (ask the user where its master copy is).
4. FreeSurfer subjects, local copies of what the tests and imports need (from the NFS mount, on
   the Mac, never from the sandbox -- away from work, copy the work Mac's
   ~/dataLocal/freesurfer/s0017b and CBPatient4_7T instead; s0108cm is a Box link, leave it):
   ```
   mkdir -p ~/dataLocal/freesurfer/s0017b ~/dataLocal/freesurfer/CBPatient4_7T/mri
   set FS = /System/Volumes/Data/misc/data58/merriamep/data/freesurfer
   rsync -a $FS/s0017b/surfRelax $FS/s0017b/surf $FS/s0017b/mri ~/dataLocal/freesurfer/s0017b/
   rsync -a $FS/CBPatient4_7T/surf $FS/CBPatient4_7T/surfRelax ~/dataLocal/freesurfer/CBPatient4_7T/
   rsync -a $FS/CBPatient4_7T/mri/T1.mgz ~/dataLocal/freesurfer/CBPatient4_7T/mri/
   ```
5. MATLAB reference files (git-ignored, about 160 MB): the work Mac has eleven,
   `validation/reference_{phase1,phase2,glm,plots,spikes,combine,export,render3d,anatomy,glmv2,
   glmv2plots}.mat` (glmv2tools once its script has run), and
   `validation/out/mrinit/` (48 kB, written by phase1_check, needed by test_phase1_reference's
   mrInit test). Copy them into ~/proj/mrPyTools/validation/ (validation/reference_manifest.json
   records the files' SHA-256, so `python tools/reference_manifest.py` confirms the copies), or
   make them again with the check scripts ("MATLAB-side validation", README.md), then `--update`
   and commit the manifest -- and copy them back to the work Mac. Without the files their tests
   skip, and the end of every pytest run says which.
6. MATLAB sources in ~/proj: `git clone https://github.com/justingardner/mrTools.git ~/proj/mrTools`
   (the references were made with commit 987169c094: `git -C ~/proj/mrTools checkout 987169c094`
   to reproduce them), and mgl, matlabPyrTools and jgMatlab as on the work Mac (copy them).

## Claude sandbox notes (for the assistant)

- The NFS warning in "Start here" is not theoretical: connecting
  `/System/Volumes/Data/misc/data58/merriamep/data/freesurfer` and listing it wedged the VM's
  virtiofs share ("the VM's host file share is not responding"); only a restart cleared it, and
  until then only the host-side file tools worked. Box folders cannot be mounted in the shell
  either: use local copies.
- Every shell command is cut off at ~180 s (whatever timeout_ms says); `/tmp` does not survive a
  VM restart (re-run `tools/sandbox_tests.sh setup`). pytest's tmp is `$TMPDIR` (`/sessions/<id>/
  tmp`), not /tmp; one full run leaves ~1.5 GB and the disk has ~3 GB free, and a full disk shows
  up as hundreds of OSErrors that look like code bugs (the script cleans up).
- ~3.9 GB RAM: never hold a whole 4-D time series as double. Don't use `ulimit -v` when a script
  memory-maps a large NIfTI (mmap needs the file's size in address space).
- No PyPI or GitHub from the sandbox; web_fetch is blocked for every host, web_search works.
- **vispy can draw in the sandbox** (session 9): tools/sandbox_gl/fakegl.py imports vispy from the
  repository's .venv (the Mac venv's pure-Python parts run on the sandbox's Python), gives vispy's
  'osmesa' backend an OpenGL context made with GLX pbuffers on Xvfb (Mesa's llvmpipe, OpenGL 4.5)
  and puts a fake PySide6 in place -- enough to import gui/sceneview.py and gui/multiview.py and
  draw scenes offscreen: `canvas.render()` gives the pixels, tools/sandbox_gl/rec.py records what
  reaches the GPU. `timeout 170 xvfb-run -a python3 -I tools/sandbox_gl/example_render.py` is the
  smoke test. It checks rendering and a drawer's logic, not Qt (widgets, events, focus, styles):
  those run only on the Mac. Agents in session 9 also built throwaway fake-PySide6 harnesses for
  the panel's logic (/tmp; not kept).
- Tests must not assume a path stored in a session is missing (a surface's coordMap.path exists
  on the Mac but not in the sandbox) or depend on which preferences file is present.
- `copy.copy` on a MatStruct shares the field dict (it uses __slots__): use `.copy(deep=False)`.
- numpy differs: the work Mac has 2.5.5, the sandbox 2.2.6. Under 2.5, `float()`/`int()` of a
  one-element array with ndim > 0 raises TypeError (2.2 only warns: pyproject.toml and the
  sandbox's pytest.ini turn that warning into an error, so the sandbox catches it -- use
  `.item()` or index first), and `np.fix`, `np.typename` and `np.char.chararray` are deprecated
  (use `np.trunc`). `np.where(mask, <Python int>, <array>)` with an int that does not fit the
  array's type wraps silently in 2.2 and raises OverflowError in 2.5: assign into a typed array.
  Check the Mac venv's numpy source (readable under `.venv/lib/python3.13/site-packages/numpy`)
  when in doubt.
- The Mac's libm rounds differently from the sandbox's: accuracy tests need bounds that hold
  across platforms (derived from the documented error model, e.g. specfun's 2*eps times the
  prefactor's terms), not the error measured here -- tcdf at 158 degrees of freedom measured
  1.6e-14 here and moves by up to 1.3e-13 when lgamma is off by one ulp.
- To see which tests failed in the user's last Mac run without asking him: the repository's
  `.pytest_cache/v/cache/lastfailed` (pytest's cache, written by his runs; the sandbox runs with
  the cache disabled, so it stays his).
- The VM (and its /tmp) can outlive a session, and the next session runs as another user who can
  neither read nor delete the previous one's /tmp files: tools/sandbox_tests.sh uses /tmp/pp-<uid>.
- Parallel agents share the sandbox: give each its own TMPDIR for the test script, and tell them
  never to call a saving function (cor_anal, save_analysis, drivers, makeFlat) on the real session.
- ~/proj/mrtools-python is an older, separate Python reimplementation (not ours); ~/proj/CLAUDE.md
  describes that one, and its conventions do NOT apply here.
- MATLAB validation scripts: mrErrorDlg stops in the debugger (keyboard), not catchable by
  try/catch; mrLoadRet's CloseRequestFcn is mrQuit (disconnect it in scripts); MATLAB's
  exist('X','file') searches the path.

## Validation record

| what | against | agreement |
|---|---|---|
| Phase 0/1 (I/O, viewGet/viewSet, mrInit) | phase0/1_check.m | every probe equal |
| Phase 2 renderer | phase2_check.m, 14 renders | 0 pixels beyond tolerance |
| motion compensation estimators and preprocessing | motion_check.m | ~1e-13 |
| corAnal | the session's stored corAnal.mat | co 2.3e-10, amp 1.1e-13, ph 3.3e-12 |
| event-related deconvolution | the 7T session's stored erAnal.mat | r2 bit-identical; ehdr within one float32 ulp |
| GLM (canonical HRF) | glm_check.m | hrf 4.7e-16, design 9.4e-16, ehdr 2.8e-14, r2 1.7e-14 (contrast SEs differ by the documented dof fix) |
| .off surface import | the session's stored 0017b_left_WM.mat | coordMap within 1e-6 |
| FreeSurfer import | CBPatient4_7T's MATLAB-made surfRelax | .off and curvature vertex for vertex; volume data, qform, sform identical |
| importFlatOFF | the session's two stored flat bases (made by makeFlat) | files byte-identical; coordinates within 8.6e-14 voxel (MATLAB's File > Import flat menu path is one voxel off for s0017b: fixed on purpose, docs/differences.md) |
| mrFlatMesh / makeFlat | the 20 MATLAB-made patches | vertex sets and triangles identical; 19 files byte-identical (but for the parent path line) |
| Mean Time Series, Mean Fourier Amp, Motion Correction Matrices, Calculate Distance | plots_check.m (2026-11-27) | 5 tests, values within 1e-10 relative; titles identical |
| spike detection, Display EPI Images | spikes_check.m | the same spikes (773, 524, 75, 40 in four cases); z within 1.7e-13; the figure and the composed EPI images |
| Combine/Transform Overlays | combine_check.m | 13 tests: the 14 functions, 107 MATLAB expressions (and 4 with two outputs), the distributions, combineTransformOverlays itself |
| File > Import / Export | export_check.m | 11 tests: exported overlay, ROI and per-slice images identical (0 values differ); imwrite's TIFF byte for byte; Export for Analysis; importOverlay |
| 3D Viewer (renderIn3D) | render3d_check.m | 9 tests: the cubes, edges and faces, colours and alphas, base slices and surfaces |
| Flat / Surface Viewer | the stored bases | coordinates equal the bases' coordMaps |
| mlrAnatomy: Make plane, surface contours, getBaseSurface, the label import, uicontrol defaults (session 9) | anatomy_check.m (2026-11-28); before it, literal transcriptions of the MATLAB code inside the tests and the real surfRelax files (lh.V1_exvivo.label: 9,786 voxels, as an independent computation) | 11 tests: plane vertices and resliced data, the installed plane base, the label ROIs' voxels in MATLAB's order, all 56 contour sets bit for bit, the multiDisplay surface's vertices, the controls' defaults; a number as a uicontrol's String and num2str's 16-digit cap fixed after the first run |
| SurfaceMesh, the scene renderer's mesh (session 9) | vispy's own MeshVisual, both drawn on Mesa in the sandbox (tools/sandbox_gl) | 0 of 307,200 pixels differ on 0017b_left_WM |
| GLM_v2: the core, dialogs' params, glmAnalysis, glmPlot, the interrogators, ROI > Transform, Apply MotionComp Transforms (session 10) | glmv2_check and glmv2plots_check (2026-11-29: glmAnalysis end to end in 12 configurations, ROI runs, three-block and three-batch runs, the dialogs' params, glmPlot's figures and controls; the interrogators' texts and figures); before them literal transcriptions of the MATLAB code inside the tests, the 7T session's stored erAnal and MATLAB's own motion compensation of it; glmv2tools_check **not yet run** | Apply MotionComp Transforms: the transforms MATLAB stored beside each MotionComp scan, applied to its Raw scan, give that scan -- 1 of 377.4 million values differs, by one float32 step (a halfway case) |
| GLM_v2 statistics fixes (session 10) | null simulations: tools/glmv2_null_simulation.py (the 7T design through concatTSeries' preprocessing, 200,000 voxels), tools/roibaseoverlay_null_simulation.py (4000 runs per condition) | effective df: every T and F test 4.9-5.1% at p < .05 (MATLAB's n-p-1: 5.2-8.8%); roiBaseOverlayPlot's modified t-test 3.0-5.2% (MATLAB's p: 52-89% for smooth images) |

## Archive: notes from sessions 1–9

Kept for reference. Their open items have been merged into "Open items" above; where these notes
say something is "not done" or "to run", check that list first. Two things here are no longer how
the code works: the analysis drivers described below (cor_anal, event_related,
event_related_glm) are now thin wrappers over prepare/compute/install stages registered in
plugins/builtin.py (d9467a1): model a new analysis on those and on notes/05, not on these notes.
And not every interrogator returns a FigureSpec any more: makeFlat and searchForVoxel act. Since
session 8, FigureSpec lives in plot/figure.py (re-exported by plot/interrogators.py).

### Session 9 (2026-11-27 to 28)

The user chose to port the mlrAnatomy plugin (mrTools/mrLoadRet/Plugin/mlrAnatomy/
mlrAnatomyPlugin.m) and answered four questions ("Decisions agreed with the user"). Commits
3db8121..af13d22 and this HANDOFF; 8 Fable implementation and fix agents, 4 independent Fable
reviews (every one found real problems: 10, 12, 9 and 7 findings, all fixed). The GUI part,
written without Qt and its rendering checked on Mesa in the sandbox, passed all its tests on the
work Mac (2026-11-28); the check by hand is still to do (Open items, 2).

- **The display core the panel drives** (Qt-free; parts of refreshMLRDisplay mrPyTools had not
  drawn): surfaces drawn together with the current base (multiDisplay -- in a surface's 3-D view
  and in a volume's multi-axis 3-D panel) with baseAlpha; MATLAB's ROI patches on surfaces (alpha
  0.4 on the faces inside the ROI -- the old 0.6/0.4 colour blend tinted a halo around them); the
  surfaces' contours on volume slices (computeIntersection line by line, MATLAB's chaining) on the
  single-axis image and the multi-axis 2-D panels; getBaseSurface. render/surfcontours.py,
  render/multibase.py, render/display.py (out.altBases, out.alpha, out.colorbarCmap/Range,
  surfaceContours). core/memo.py evicts the least recently used entry now, and render/base.py keeps
  four bases keyed on getBaseSlice's clamped slice (a multiDisplay surface is no longer recomputed
  at every slice step: 85 -> 60 ms).
- **The main window's 3-D views on the scene renderer** (decided with the user: one 3-D renderer):
  gui/mainscene.py builds the scenes without Qt; gui/sceneview.py (SceneDrawer, bound to a vispy
  ViewBox; SurfaceMesh, separate position/colour/index buffers -- an overlay change uploads only
  colours, a camera move nothing; ROI patches share the surface's vertex buffer; hover picking with
  cached face boxes, 0.23 ms) draws them in the main window, the multi-axis 3-D panel, the viewers
  and the 3D Viewer; gui/scenewindow.py is a thin window around it. What he will see differently:
  the camera follows setMLRViewAngle at every tilt (the old window showed tilts outside (-90, 90)
  wrongly, e.g. 330 from below); the view does not turn while Interrogate Overlay is on (MATLAB
  turns rotate3d off); the surface ROI tool and the interrogator act on a click (press and release
  in place), since a drag turns the view; hover and clicks work in all three multi-axis 2-D panels
  (only the coronal one responded: vb.rect is in the panel's own coordinates). A safety valve if
  SurfaceMesh fails on a machine: MRPY_SCENE_MESH=vispy (Open items, 2).
- **The plugin**: core/panels.py (a Qt-free model of mlrAdjustGUI's panels and controls: MATLAB's
  uicontrol property names, callbacks, listeners for the window; kept in mrLastView.mat as
  MATLAB's viewSettings.panels); plugins/mlrAnatomy.py (the Multiple base display panel and its
  callbacks; Make plane -- calcPlaneCoords, interp3; the fascicle controls not ported);
  roi/fslabel.py (mrUtilities' mlrImportFreesurferLabel, mlrGetSurfaceNames and
  mlrMakeROIFromSurfaceVertices behind File > ROI > Import Freesurfer Label, whose MATLAB callback
  only prints 'Not yet implemented'); plugins/registry.py: REGISTRY_MENUS gains '/File/Base
  anatomy' and '/File/ROI', and register_view_install (MATLAB's <Name>Plugin('install',v), run by
  mr_open_window before mrLastView.mat is restored); the 'baseChange' callbacks after mlrGuiSet
  basePopup.
- **The panel in the window**: gui/paneldock.py and gui/panellayout.py (Qt-free): a column right
  of the image (0.25 of the window; it narrows to 200 px before the window grows), the controls at
  MATLAB's normalized places, MATLAB's slider semantics (a click in the trough moves by
  SliderStep(2), grabbing the thumb changes nothing: a QProxyStyle, since macOS jumps to the
  click), View > Multiple base display; File > Base anatomy and File > ROI built from the registry
  around the window's own items.
- **MATLAB data errors and crashes, decided** (docs/differences.md, the two 2026-11-28
  sections): MATLAB leaves the last multiDisplay base's colour bar on screen -- another base's
  numbers with a setRangeToMax overlay: fixed on purpose (the current base's bar;
  `refresh_display(v, matlab_colorbar=True)` reproduces MATLAB); refreshMLRDisplay.m:1073 draws
  the GM contours only when there are WM contours: kept as a visible quirk (`gm_requires_wm=False`
  draws them); a singular sform (viewGet base2base, ROI coordinates) now warns and gives Inf as
  MATLAB's inv does instead of crashing the redraw; mlrImportFreesurferLabel's and
  mlrMakeROIFromSurfaceVertices' crashes (a one-vertex label, voxels outside the anatomy, the
  rightSurfaceNAmes typo, ...). The suspected dims([2 1 3]) error in
  mlrMakeROIFromSurfaceVertices is none: importSurfaceOFF stores coordMap.dims = hdr.dim([3 2 4]).
- **Validation**: validation/anatomy_check.m, suite 'anatomy' (Make plane at six placements, the
  contours in every orientation and at rotations of 90/180/270, getBaseSurface, two label imports,
  and section E: what MATLAB's uicontrols show for a number given as String and their default
  Values -- two assumptions of the panel model). He ran it on 2026-11-28 (R2025b Update 7, mrTools
  987169c094): everything agrees -- all 56 contour sets bit for bit -- except what section E was
  written to catch: a uicontrol shows a number given as its String with '%g' (1/3 '0.333333'),
  not num2str's text as the model assumed, and num2str keeps at most 16 significant digits
  (num2str(1e15/3) '333333333333333.3'; mlab.num2str gave 19). Both fixed the same day.
- **On the work Mac (2026-11-28)**: the 97 GUI tests -- the 25 new ones included -- and the whole
  suite passed but for that one section-E test (his pytest cache: lastfailed).
  Meanwhile the ports were checked against literal transcriptions of the MATLAB code inside the
  tests and against the real surfRelax files.
- **Infrastructure**: tools/sandbox_gl/ draws vispy scenes for real in the sandbox (a review built
  it: vispy from the Mac's .venv, OpenGL from Mesa on Xvfb, a fake PySide6; "Claude sandbox
  notes"); SurfaceMesh draws the real hemisphere pixel for pixel as vispy's MeshVisual. MATLAB
  helpers moved to their places (mlab.num2str / sprintf_i, core/colormaps.color_names,
  core/mlrutil.str2num / mr_str2num -- other text than numbers evaluated by combine/mexpr).
  tools/sandbox_tests.sh: five parts.

### Session 8 (2026-11-25 to 27)

The user chose "smaller ports + infra" plus every item of the Plots menu. Commits 1ba31ff..f6d1cd7
and this HANDOFF; 13 Fable implementation and fix agents, 8 independent Fable reviews. On
2026-11-27 the user ran everything on the work Mac: the GUI tests (72 pass), the full suite (two
failures from numpy 2.5 and the Mac's libm, fixed), and the five new MATLAB check scripts (five
test-side failures, fixed; all eight reference suites present now compare and pass).

- **Plots menu, complete**: Mean Time Series, Mean Fourier Amp, Motion Correction Matrices,
  Display EPI Images, Spike detection (computed in the background; spikeinfo saved into
  mrSession.mat as MATLAB does), Flat Viewer / Surface Viewer, 3D Viewer (GLM_v2's renderIn3D),
  Calculate Distance.
- **Smaller ports**: the searchForVoxel interrogator (with continuous mode); Edit > Select Plugins;
  Edit > Scan (Add / Copy / Paste / Delete Scan, Link / Unlink Stimfile); File > Import (Group,
  Time Series, Overlay) and Export (for Analysis, Overlay, ROI, Images); Overlays >
  Combine/Transform Overlays (the 14 functions, an evaluator for the MATLAB expressions these
  fields take, numpy special functions in specfun.py).
- **Architecture** (decided with the user): the menus that hold view-level commands are built from
  the registry (Analysis, Plots, Overlays, File > Import / Export, Edit > Scan, Edit's Select
  Plugins), so a port is one registration; interactive plot windows extend FigureSpec (image
  panels, colorbars, cursors, click / key / move handlers, `mlr.ui.show_figure`) driven by
  modeless params dialogs; 3-D windows are a Qt-free scene spec (plot/scene3d.py,
  `mlr.ui.show_scene`) drawn by one vispy window (gui/scenewindow.py). notes/05: "A menu command
  is one registration", "A plot is a FigureSpec", "A 3-D view is a scene".
- **Infrastructure**: every pytest run ends with the status of each MATLAB reference suite
  (compared / missing / differs from validation/reference_manifest.json; tools/reference_manifest.py
  updates it; the check scripts now store ref.meta: MATLAB version, mrTools commit);
  `--require-reference`. A guard against a second writer of mrSession.mat (stamp and content
  digest, Overwrite / Cancel, a quit question after a declined save, mrLastView.mat fitted to the
  session file). The data guard in tests/conftest.py. makeFlat's measureDistortion checkbox.
- **MATLAB data errors found and fixed** (each with a switch that reproduces MATLAB; all in
  docs/differences.md). The ones a scientist would care about most:
  - Delete Scan leaves auxParams(scan) in place, so every later scan takes its predecessor's
    stimfile, dicomInfo and spikeinfo -- saved, and read back the same way by MATLAB.
    `mrpytools check-session <dir>` reports affected groups.
  - coherenceToP uses the wrong distribution (28% of white-noise voxels below p = 0.05). The
    corrected p = (1-C^2)^((n-3)/2) needs corAnal's *effective* n under Highpass detrending (150.6
    for 160 frames / 10 cycles; 5.01% below 0.05 in 10 million simulated voxels); the dialog
    proposes it. Also PtoZ, rmHotellingT2, spatialSmooth, clusterComMax.
  - MATLAB's File > Import flat (importFlatOFF via mrFlatViewer) places the surfaces one voxel off
    for anatomies whose header stores pixdim(6:8) = 0 (s0017b); makeFlat's placement is the right
    one (sharpest white/grey boundary). `mrpytools check-session` lists such bases; `mrpytools
    fix-base-origin Anatomy/<flat>.img` writes a corrected copy.
  - importTSeries never saved its frame-period correction (a TR in ms stayed in mrSession.mat);
    importGroupScans linked a same-named but different stimfile and copied the current scan's
    auxParams to every imported scan; mlrExportROI on a flat wrote zeros; plotMeanFourierAmp used
    the first scan's frame count for every scan; the spike detector showed the wrong frame with
    junk frames; renderIn3D dropped ROI voxels by comparing scan coordinates with base dimensions.
- **The example corAnal**: `~/dataLocal/s001720171026/Averages/corAnal/corAnal.mat` was found
  replaced on 2026-11-25 14:38 by a corAnal mrPyTools computed -- the user had run Correlation
  Analysis in the window to try it (not a test, not an agent). He restored MATLAB's file from Box
  on 2026-11-27; the sandbox suite passes against it as it did against the recomputed one (the
  GUI tests read the analyses stored in mrLastView.mat). Kept as safety nets: the suite fails any
  run that changes the example data, and briefs forbid saving on the real session.

### Session 7 (2026-11-23 to 25)

- **Statistics**: glmContrastPlot's ROI standard error (81e589f); an audit of mrTools for
  statistics whose n doesn't match the data (f58b4ea): five MATLAB data errors fixed on purpose
  (corAnalPlot's ROI error bars ~4x too large on real data, averageTSeries counting NaN scans,
  timeSeriesStatsPlot including junk frames, getGlmContrast's degrees of freedom,
  setRangeToMaxAroundZero), plus mrInit's microsecond divisor and a port bug (gethdr ignored
  d.hrf). MATLAB's round where the port used Python's (4afd0ab: a 2.5-TR stimulus duration).
  Errors in code not yet ported (GLM_v2's glmPlot, coherenceToP, ...) are listed in
  docs/differences.md, section "Statistics audit of mrTools", for whoever ports it.
- **Design review and restructuring**: two independent reviews (Fable and Opus, same brief) in
  notes/07, then its five steps: b04babf (mlab), 3e3c074 (memo registry, strict arrays, shallow
  validators: installing the 7T erAnal went from 833 ms / 414 MB to 1 ms), fc095a2 (mlr.ui,
  logging, error dialogs with tracebacks), 7bf60e1 (plugins registry), d9467a1 (prepare/compute/
  install, background compute with Cancel; bit-identical, proven against the old drivers kept in
  tests/_legacy_drivers.py). The error dialogs exposed a bug the status bar had hidden: the
  multi-axis 3-D panel had never drawn (c5e51f3).
- **Surfaces**: the .off import and the direct FreeSurfer import, validated on real data
  (f342677). Found and fixed (b3f30b3): MATLAB's FreeSurfer chain puts surfaces (1/d - 1) voxels
  off the anatomy on each axis for voxel size d, 0.3 mm per axis at 0.7 mm (shown in the source,
  in MATLAB's own files, and in the image: validation/surface_offset_check.py). Menu items for the
  imports (ee0cb38).
- **Flats**: importFlatOFF (MATLAB's griddata and blur without scipy), mrFlatMesh and the makeFlat
  interrogator, run in the background (d011ff1); flats as dark as the user's MATLAB makes them
  (1514ed8); conformal and distance-preserving flattening and a distortion readout (953166b).
  Fixed on purpose: makeFlat centred patches one voxel per axis off the click for s0017b (the
  anatomy header's stored origin; `fix_start_point=False` reproduces MATLAB).
- **Handoff**: tools/sandbox_tests.sh; the corAnal acceptance test turned out to run and pass in
  the sandbox (Phase 6 validated).

### eventRelatedPlot and the GLM (sixth session, later)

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
  path exercised on real data. For the GUI: the GLM's scan dialog asks for a segment *range*
  (segmentBegin/segmentEnd, 1 and 13 for this task); set segmentEnd to 1 for an impulse design.
  The event-related variable for this session is `location_x_orientation` (hdrlen 25,
  applyFiltering on reproduces the stored analysis).
- Reviewed against the MATLAB source by an independent sub-agent; the real findings are fixed
  (the beta overlays were inheriting r2's `colormapType`; the GLM's scan dialog asked for
  `segmentNum` where MATLAB asks for `segmentBegin`/`segmentEnd`; the returned `d` was mutating
  the already-saved analysis; `downsample(s,1)` shortcut MATLAB's cumsum/diff round trip, which
  costs bit-exactness; `num2str` of a contrast row needs MATLAB's fixed-width padding because the
  result becomes an overlay name).

### Event related analysis (sixth session)

Validated end to end against the 7T orientation experiment (10 runs of 168 frames concatenated to
1680, 120x120x52, TR 1.5). Its `Concatenation/erAnal/erAnal.mat` is a complete reference
(stimvols, design matrix *and* per-voxel estimates), so no new MATLAB script was needed.

- `analysis/eventrelated.py`: `stimconv`, `make_scm`, `get_r2`, `load_scan`,
  `get_num_slices_at_a_time`, `gethdr`, the `event_related` driver and the dialogs
  `event_related_gui` / `event_related_scan_params` (eventRelatedGUI + getEventRelatedVarname).
- `analysis/stimvol.py`: `get_stimvol` plus the mgl functions it needs (`get_task_parameters`,
  `get_stimvol_from_varname`, `get_var_from_parameters`, `get_task_varnames`); handles `_x_`
  crosses, comma lists, `_all_`, `var=[...]` conditions, junk frames and run offsets.
- Agreement with MATLAB: stim volumes and condition names identical; design matrix (with the
  concatenation hipass filter) to 7e-16; r2 bit-identical over all 686,974 non-NaN voxels;
  ehdr/ehdrste within one ulp of float32 (3e-8). 80 s and 2 GB for the whole volume.
- Review fixes: checkEventRelatedParams was missing (recomputing from a saved analysis' params
  would have crashed); num2str precision for non-integers >= 100 (conditions are matched across
  runs by name); several IndexErrors where MATLAB limps on.

### Display performance (fifth session)

`validation/perf_check.py <session> --gui` times refreshMLRDisplay per stage (run it before and
after any change here). Measuring first was essential: the first two things assumed slow (overlay
resampling, GPU upload) were 2% and ~0% of the time. Fixed by removing repeated work, with the
render pipeline left bit-exact: vectorised `_ismember_loc`; memoised cortical-depth coords,
surface vertices, corAnalInterp's amp*exp(i*phase) field, mrImRotate's sample grid,
`get_roi_base_coords` and `compute_base`; surface rotate/tilt are camera-only; surface repaints
no longer re-upload the mesh. refreshMLRDisplay with warm caches: flat 845->94 ms, surface
542->96 ms, volume 361->15 ms; win.refresh() of a surface ~656->168 ms; rotate 37 ms.

### Average / Concatenate / Time Series Statistics / Motion Compensation (fourth session)

Qt-free cores with tests (synthetic multi-scan sessions via tests/_session_factory.py):
`analysis/average.py`, `concat.py`, `tsstats.py` (+ interrogator `timeSeriesStatsPlot`),
`analysis/registration.py` (warpAffine3, estMotion3/Iter3/Interp3, warpAffineInterp3,
estFilIntGrad, robustMest, sqrtm), `analysis/motioncomp.py` (motionComp, within scan, between
scans, sliceTimeCorrect, params + dialog), `io/tseries.py` (`save_new_tseries`, `append_tseries`).
Validated 2026-11-21 (estimators and preprocessing match MATLAB to ~1e-13): run `motion_check` in
MATLAB, then `pytest tests/test_motion_reference.py -s`. Not ported: cubic/spline warps,
projectOutMeanVector, crop-region picking with the mouse.

### corAnal, dialogs and menus (third session)

- `analysis/coranal.py`: `cor_anal` (dialog -> reconcile -> compute slice by slice -> merge with
  the old analysis -> install analysis + co/amp/ph overlays -> save `<group>/corAnal/corAnal.mat`),
  `gui/coranaldialog.py` (per-scan table). `test_recompute_reproduces_the_stored_coranal`
  recomputes each Retinotopy scan with the stored parameters (needs `Retinotopy/TSeries`).
- `core/paramsinfo.py` (parser for mrTools paramsInfo lists) + `gui/paramsdialog.py`;
  `edit/`: `overlay.py` (Edit Overlay), `objects.py` (Edit Base/Analysis/Group/Session, New
  Analysis/Group, copy/paste, remove many/all), `info.py`, `prefs.py` (mrEditPrefs),
  `filesave.py` (save analysis incl. Merge/Rename/Overwrite, overlay, base; load overlays).

### Multi-axis display (third session)

- `gui/multiaxis.py` (Qt-free, tests/test_multiaxis.py): 2-D panels are `rot90(img, 1)` (screen
  right = image row, up = column) with aspect from the in-plane voxel sizes; mouse -> base voxel
  exactly as mlrGetMouseCoords (axis 1: y=row, z=col; axis 2: x=row, z=col; axis 3: x=row,
  y=col); 3-D planes as 4x4 matrices into the world frame X=-vox2*dim2 (XDir reverse),
  Y=vox1*dim1, Z=vox3*dim3 (made invertible in c5e51f3); `view_angles` = setMLRViewAngle.
- `gui/multiview.py` (vispy 2x2 grid / 3-D only) embedded in `ImageView` through a stacked
  layout. Not done: surfaces with multiDisplay in the 3-D panel, surface/slice contours.

### Interrogators (2026-11-20 evening)

- `analysis/signalproc.py` (removeBaseline, percentTSeries, computeCoranal), `io/tseries.py`
  (loadTSeries, loadROITSeries), `core/roi_coords.py` (getROICoordinates), viewGet `concatInfo`,
  `plot/interrogators.py`: interrogators return a `FigureSpec` (panels, traces, titles, ticks)
  instead of drawing; `run_interrogator` = mrInterrogator's mouseDownHandler (finds the visible
  ROIs under the click). `gui/graphwindow.py` draws a FigureSpec with pyqtgraph.
- Note: corAnalPlot's MATLAB error bars were first described here as "the across-voxel std of the
  percent series"; they are the std of the raw intensities over the ROI's grand mean, which made
  them ~4x too large on real data (fixed on purpose in f58b4ea).

### The 2026-11-20 session

- Phase 1 finished: `io/mlrimage.py` + `io/anat.py` (loadAnat; the 4-D mean is computed slice by
  slice to bound memory), `core/lastview.py` (mrOpenWindow restore, mlrLoadLastView, mrSaveView),
  `core/mrinit.py` (mrInit function form, makeEmptyMLRDir, mrReadme, fixFramePeriods),
  `validation/phase1_check.m` + shared step/probe files.
- Phase 2: `src/mrpytools/render/` (imgproc, base, overlay, display, rois) and
  `validation/phase2_check.m`. MATLAB behaviours measured with the script's "primitives": nearest
  ties round up; linear interpolation ignores zero-weight corners.
- Phase 3 planned with the user (notes/06, docs/gui_mockup.html) and milestone 3.1 built
  (`src/mrpytools/gui/`: logic.py without Qt, widgets.py, imageview.py, colorbar.py, dialogs.py,
  mainwindow.py, app.py).
